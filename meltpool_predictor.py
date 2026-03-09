import torch
from torch.utils.data import DataLoader, Subset
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

import tqdm
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
from pathlib import Path

from autoencoder import ConvAutoencoder
from torch_meltpool_datasets import (MeltpoolDataset, KMeansMeltpoolDataset,
                                     KMeansPrecomputedDataset,
                                     KMeansMultiShotMeltpoolDataset,
                                     KMeansStochasticShotMeltpoolDataset,
                                     KMeansRealQuantumSubsetDataset)
from utils import save_model, load_model

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PP_TO_USE_10 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use
PP_TO_USE_7 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'ED']  # Process parameters to use


class MeltpoolLSTM(nn.Module):
    """
    A LSTM network for predicting the next meltpool image
    Configurable to use either all classical inputs or a hybrid quantum-classical approach.
    """

    def __init__(self, num_parameters, latent_vec_dim, hidden_size=256, num_layers=2,
                 drop_prob=0.2, uncertainty_estimation=False, precomputed_data=False):
        """
        Args:
            num_parameters (int): The number of features in the input sequence (e.g.,
                                    5 machine parameters).
            latent_vec_dim (int): The dimension of the target 1D latent vector (e.g., 512).
            hidden_size (int): The number of features in the LSTM hidden state.
            num_layers (int): The number of stacked LSTM layers.
            drop_prob (float): Dropout probability for regularization.
            uncertainty_estimation (bool): If True, the model will also take the number of shots
                                            as an additional input feature for uncertainty estimation.
        """
        super(MeltpoolLSTM, self).__init__()

        self.num_parameters = num_parameters
        self.latent_dim = latent_vec_dim
        self.lstm_hidden_size = hidden_size
        self.lstm_num_layers = num_layers
        self.uncertainty_estimation = uncertainty_estimation
        self.precomputed_data = precomputed_data

        # The LSTM layer processes the input sequence.
        # batch_first=True means the input tensors will have shape (batch, seq, feature)
        lstm_input_size = self.num_parameters
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # This is crucial for easier data handling!
            dropout=drop_prob if num_layers > 1 else 0
            # Dropout is only applied between LSTM layers
        )

        # Don't need to initialize parameters randomly manually since nn.LSTM already initializes
        # them

        # A dropout layer for regularization before the final prediction
        self.dropout = nn.Dropout(drop_prob)

        # The final fully-connected layer that maps the LSTM's output
        # to the desired latent vector dimension.
        self.regressor_head = nn.Linear(hidden_size, self.latent_dim)
        self._init_head(self.regressor_head)

        if self.uncertainty_estimation or self.precomputed_data:
            # If estimating uncertainty, we will output both mean and variance, so we want to
            # have a different head for outputting the variance (or log variance) to ensure it can
            # learn a different mapping if needed.
            self.variance_head = nn.Linear(hidden_size, self.latent_dim)
            self._init_head(self.variance_head)

    @staticmethod
    def _init_head(head):
        """
        Initialize the weights of the regressor head using Xavier initialization.
        """
        nn.init.xavier_uniform_(head.weight)
        if head.bias is not None:
            nn.init.zeros_(head.bias)

    def forward(self, x):
        """
        The forward pass of the model.
        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, lookback_window,
                                num_parameters).

        Returns:
            torch.Tensor: The predicted latent vector of shape (batch_size, latent_dim).
        """
        # The LSTM returns:
        # 1. output: The sequence of hidden states for each time step.
        # 2. (h_n, c_n): The final hidden and cell states.
        # We only need the final hidden state to summarize the sequence.
        # h_n shape: (num_layers, batch_size, lstm_hidden_size)
        _, (h_n, c_n) = self.lstm(x)

        # We take the hidden state from the last layer.
        # h_n[-1] gives us a tensor of shape (batch_size, lstm_hidden_size)
        last_hidden_state = h_n[-1]

        # Apply dropout for regularization
        last_hidden_state = self.dropout(last_hidden_state)

        # Pass the summarized sequence information through the final regressor head
        predicted_latent_vector = self.regressor_head(last_hidden_state)

        if self.uncertainty_estimation or self.precomputed_data:
            predicted_variance = self.variance_head(last_hidden_state)
            # We can choose to output log variance for numerical stability, or variance directly.
            # Here we will output log variance to ensure the model can learn to output a wide range of variances.
            predicted_log_variance = predicted_variance
            # Clamp to prevent too large
            predicted_log_variance = torch.clamp(predicted_log_variance, min=-10, max=10)
            predicted_latent_vector = torch.cat((predicted_latent_vector, predicted_log_variance),
                                                dim=1)

        return predicted_latent_vector

class MeltpoolNN(nn.Module):
    """
    A simple NN model for predicting meltpool latent vectors from process parameters. Considers
    all inputs at once rather than sequentially (like an RNN).
    """

    def __init__(self, input_size, latent_vec_dim, num_layers=5, hidden_size=1024, drop_prob=0.2,
                 uncertainty_estimation=False):
        """
        Args:
            input_size (int): The number of features in the input nn input
            latent_vec_dim (int): The dimension of the target 1D latent vector (e.g., 512).
            hidden_size (int): The number of features in the hidden layers.
            num_layers (int): The number of hidden layers in the feed-forward network.
            drop_prob (float): Dropout probability for regularization.
            uncertainty_estimation (bool): If True, the model will also take the number of shots
                                            as an additional input feature for uncertainty estimation.
        """
        super(MeltpoolNN, self).__init__()
        self.latent_dim = latent_vec_dim

        if uncertainty_estimation:
            input_size += 1  # Add an extra feature for number of shots

        # Dynamically build a feed-forward predictor with `num_layers` hidden layers.
        layers = []
        for i in range(num_layers):
            if i == 0:
                # First layer takes input_size -> hidden_size
                layers.append(nn.Linear(input_size, hidden_size))
            else:
                # All other layers take hidden_size -> hidden_size
                layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            if drop_prob > 0:
                layers.append(nn.Dropout(drop_prob))

        # Final layer maps to the latent dimension
        output_dim = latent_vec_dim
        if uncertainty_estimation:
            output_dim *= 2  # If estimating uncertainty, output both mean and variance

        layers.append(nn.Linear(hidden_size, output_dim))

        self.predictor = nn.Sequential(*layers)

        # Initialize weights of the model
        self._init_weights()

    def _init_weights(self):
        """
        Initialize weights of the model using Xavier initialization for linear layers.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Expect input shape: (batch_size, input_size)
        return self.predictor(x)

def train_network(model, criterion, optimizer, train_loader, val_loader, num_epochs=10,
                  start_from_checkpoint=False,
                  checkpoint_path="checkpoints/lstm_checkpoint.pth",
                  best_model_path="models/lstm_best.pth",
                  log_dir="runs/lstm_experiment",
                  uncertainty=False,
                  fine_tune=False,
                  autoencoder=None,
                  precomputed_data=False,
                  save_every_steps=0,
                  interim_model_path=None,
                  early_stop_patience=0):
    """
    Args:
    model: the neural network model to train
    criterion: the loss function to optimize
    optimizer: the optimization algorithm to use for updating model weights
    train_loader: DataLoader for the training dataset
    val_loader: DataLoader for the validation dataset
    num_epochs: the number of epochs to train for
    start_from_checkpoint: if True, will attempt to load model and optimizer state from checkpoint_path
    checkpoint_path: the file path to save/load training checkpoints (model + optimizer state)
    best_model_path: the file path to save the best model based on validation loss
    log_dir: the directory to save TensorBoard logs for training visualization
    uncertainty: if True, the model is expected to output both mean and variance for uncertainty estimation
    fine_tune: fine tune model end to end with decoder, compute target images instead of
                        latent vectors
    autoencoder: the pre-trained autoencoder whose decoder will be used to compute the loss
                        in image space during fine-tuning
    precomputed_data: if data is using precomputed sampling data
    save_every_steps: if > 0, save interim model every N train batches
    interim_model_path: file path for interim model snapshots (overwritten each interval)
    early_stop_patience: if > 0, stop training when validation loss does not improve for
                            this many consecutive epochs
    """

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    start_epoch = 0
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    if fine_tune and autoencoder is None:
        raise ValueError("If fine_tune is True, a pre-trained autoencoder must be provided.")

    # Load from checkpoint if specified
    if start_from_checkpoint:
        try:
            # Load the checkpoint and restore model and optimizer states
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            history = checkpoint['history']

            # Make sure model/optimizer on correct device
            model.to(DEVICE)  # Ensure model is on the correct device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        if k != 'step':
                            state[k] = v.to(DEVICE)

            print(f"Resumed training from checkpoint at epoch {start_epoch}.")
        except Exception as e:
            print("\033[91mError loading checkpoint:", e)
            print("Starting training from scratch.\033[0m")

    if save_every_steps < 0:
        raise ValueError("save_every_steps must be >= 0.")
    if interim_model_path is None and save_every_steps > 0:
        interim_model_path = best_model_path.replace(".pth", "_interim.pth")

    global_step = 0
    no_improve_epochs = 0

    # Main Training Loop
    for epoch in range(start_epoch, num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")

        # Train Phase
        model.train()
        if fine_tune:
            autoencoder.train()
        train_loss = 0.0
        for batch in tqdm.tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{num_epochs}"):
            if not uncertainty:
                pp, target = batch
            else:
                if len(batch) == 3:
                    pp, target, shots = batch
                    # Append shots as an additional feature to the input
                    # pp is of shape (batch_size, seq_len, num_parameters), shots is of shape (batch_size,)
                    shots = shots.unsqueeze(1).unsqueeze(1).expand(-1, pp.size(1),
                                                                   -1)  # Shape: (batch_size, seq_len, 1)
                    shots = torch.from_numpy(shots.numpy())
                    shots = 1 / np.sqrt(shots)
                    # Make sure shots is same data type as pp
                    shots = shots.to(pp.dtype)
                    pp = torch.cat((pp, shots),
                                   dim=2)  # New shape: (batch_size, seq_len, num_parameters + 1)
                elif len(batch) == 2:
                    # Shot feature is already included by the dataset.
                    pp, target = batch
                else:
                    raise ValueError(
                        f"Unexpected uncertainty batch format with {len(batch)} items; expected 2 or 3."
                    )
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(pp)
            if fine_tune:
                if uncertainty or precomputed_data:
                    outputs = autoencoder.decode(outputs[:, :model.latent_dim])
                else:
                    outputs = autoencoder.decode(outputs)
            if uncertainty or precomputed_data:
                mean = outputs[:, :model.latent_dim]
                log_var = outputs[:, model.latent_dim:]
                var = torch.exp(log_var)
                loss = criterion(mean, target, var)
            else:
                loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            global_step += 1

            if save_every_steps > 0 and (global_step % save_every_steps == 0):
                save_model(model, interim_model_path)
                if fine_tune:
                    save_model(
                        autoencoder,
                        interim_model_path.replace(".pth", "_autoencoder.pth")
                    )
                print(f"Interim model snapshot saved at step {global_step}: {interim_model_path}")

        # Validation Phase
        model.eval()
        if fine_tune:
            autoencoder.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(val_loader, desc=f"Validation Epoch {epoch+1}/{num_epochs}"):
                if not uncertainty: 
                    pp, target = batch
                else:
                    if len(batch) == 3:
                        pp, target, shots = batch
                        # Append shots as an additional feature to the input
                        # pp is of shape (batch_size, seq_len, num_parameters), shots is of shape (batch_size,)
                        shots = shots.unsqueeze(1).unsqueeze(1).expand(-1, pp.size(1),
                                                                       -1)  # Shape: (batch_size, seq_len, 1)
                        pp = torch.cat((pp, shots),
                                       dim=2)  # New shape: (batch_size, seq_len, num_parameters + 1)
                    elif len(batch) == 2:
                        pp, target = batch
                    else:
                        raise ValueError(
                            f"Unexpected uncertainty batch format with {len(batch)} items; expected 2 or 3."
                        )
                pp = pp.to(DEVICE)
                target = target.to(DEVICE)
                outputs = model(pp)
                if fine_tune:
                    if uncertainty or precomputed_data:
                        outputs = autoencoder.decode(outputs[:, :model.latent_dim])
                    else:
                        outputs = autoencoder.decode(outputs)
                if uncertainty or precomputed_data:
                    mean = outputs[:, :model.latent_dim]
                    log_var = outputs[:, model.latent_dim:]
                    var = torch.exp(log_var)
                    loss = criterion(mean, target, var)
                else:
                    loss = criterion(outputs, target)
                val_loss += loss.item()

        # Logging
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        # Append to history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)

        # TensorBoard logging
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/validation', avg_val_loss, epoch)

        print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_val_loss:.4f}")

        # Save model if validation loss improved
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_epochs = 0
            save_model(model, best_model_path)
            if fine_tune:
                save_model(autoencoder, best_model_path.replace('.pth', '_autoencoder.pth'))
            print(f"Model saved with validation loss: {best_val_loss:.4f}")
        else:
            no_improve_epochs += 1

        # Save a checkpoint for resuming
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'history': history
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved at epoch {epoch+1}.")

        if early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
            print(
                f"Early stopping triggered after {no_improve_epochs} epochs without "
                f"validation improvement."
            )
            break

    print("\n--- Training Complete ---")
    writer.close()
    return model


def test_network(model, criterion, test_loader, uncertainty=False,
                 fine_tune=False, autoencoder=None, precomputed_data=False):
    if fine_tune and autoencoder is None:
        raise ValueError("If fine_tune is True, a pre-trained autoencoder must be provided.")

    model.eval()
    if fine_tune:
        autoencoder.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch in tqdm.tqdm(test_loader, desc="Testing"):
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)
            if fine_tune:
                if uncertainty or precomputed_data:
                    outputs = autoencoder.decode(outputs[:, :model.latent_dim])
                else:
                    outputs = autoencoder.decode(outputs)
            if uncertainty or precomputed_data:
                mean = outputs[:, :model.latent_dim]
                log_var = outputs[:, model.latent_dim:]
                var = torch.exp(log_var)
                loss = criterion(mean, target, var)
            else:
                loss = criterion(outputs, target)
            test_loss += loss.item()

    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}")
    return avg_test_loss

def display_reconstructed_meltpools(model, decoder, data_loader):
    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)

            # Decode the latent vectors back to images
            reconstructed_images = decoder.decode(outputs)
            target_images = decoder.decode(target)

            # Plot a few examples
            for i in range(min(5, pp.size(0))):
                plt.figure(figsize=(8, 4))
                plt.subplot(1, 2, 1)
                plt.title("Reconstructed Meltpool")
                plt.imshow(reconstructed_images[i].cpu().numpy().squeeze(), cmap='gray')
                plt.subplot(1, 2, 2)
                plt.title("Target Meltpool")
                plt.imshow(target_images[i].cpu().numpy().squeeze(), cmap='gray')
                plt.show()

                user_input = input("Press Enter to continue to the next example or 'q' to quit: ")
                if user_input.lower() == 'q':
                    return


def evaluate_uncertainty_results(model, autoencoder, dataloader):
    model.eval()
    autoencoder.eval()
    with torch.no_grad():
        for batch in dataloader:
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)

            mean = outputs[:, :model.latent_dim]
            log_var = outputs[:, model.latent_dim:]
            var = torch.exp(log_var)

            num_shots = pp[
                :, 0, -1]  # Assuming shots were appended as the last feature in the input
            num_shots = 1 / num_shots ** 2  # Convert shots to uncertainty scaling factor
            num_shots = num_shots.cpu().numpy().astype(int)

            # Decode the latent vectors back to images
            reconstructed_images = autoencoder.decode(mean)
            target_images = autoencoder.decode(target)

            # Plot a few examples
            for i in range(min(5, pp.size(0))):
                plt.figure(figsize=(6, 10))
                plt.subplot(3, 2, 1)
                plt.title(f"Target Meltpool")
                plt.imshow(target_images[5 * i].cpu().numpy().squeeze(), cmap='gray')

                for j in range(5):
                    plt.subplot(3, 2, 2 + j)
                    plt.title(f"Num Shots: {num_shots[5 * i + j]}, Var:"
                              f"{var[5 * i + j].mean().item():.4f}")
                    plt.imshow(reconstructed_images[5 * i + j].cpu().numpy().squeeze(), cmap='gray')
                plt.show()

                user_input = input("Press Enter to continue to the next example or 'q' to quit: ")
                if user_input.lower() == 'q':
                    return


def get_datasets(dataset_type, nn_type, kmeans=False, num_clusters=10000, num_blocks=1,
                 minibatch=False, uncertainty=False, fine_tune=False, prev_t=50,
                 precomputed=False, shot_values=None, multishot_ev_metadata_location=None,
                 multishot_ev_data_location=None, stochastic_resample=False,
                 stochastic_base_counts_location=None, stochastic_base_shots=4096,
                 stochastic_random_seed=42, real_qc_subset=False,
                 real_qc_encoded_clusters_location=None,
                 real_qc_precomputed_ev_data_location=None,
                 real_qc_precomputed_ev_metadata_location=None,
                 real_qc_num_selected_clusters=None,
                 real_qc_num_shots=4096,
                 real_qc_train_usable_indices_location=None,
                 real_qc_val_usable_indices_location=None,
                 real_qc_test_usable_indices_location=None,
                 real_qc_train_compact_cluster_map_location=None,
                 real_qc_val_compact_cluster_map_location=None,
                 real_qc_test_compact_cluster_map_location=None):
    MeltpoolDatasetClass = MeltpoolDataset

    if dataset_type == 'quantum':
        if nn_type == 'lstm':
            # Create datasets and dataloaders
            if kmeans:
                if real_qc_subset:
                    required = {
                        "real_qc_train_usable_indices_location": real_qc_train_usable_indices_location,
                        "real_qc_val_usable_indices_location": real_qc_val_usable_indices_location,
                        "real_qc_test_usable_indices_location": real_qc_test_usable_indices_location,
                        "real_qc_train_compact_cluster_map_location": real_qc_train_compact_cluster_map_location,
                        "real_qc_val_compact_cluster_map_location": real_qc_val_compact_cluster_map_location,
                        "real_qc_test_compact_cluster_map_location": real_qc_test_compact_cluster_map_location,
                    }
                    missing = [k for k, v in required.items() if v is None]
                    if missing:
                        raise ValueError(f"Missing required real-QC subset arguments: {missing}")
                    if (
                            real_qc_encoded_clusters_location is None
                            and real_qc_precomputed_ev_data_location is None
                            and real_qc_precomputed_ev_metadata_location is None
                    ):
                        raise ValueError(
                            "Real-QC subset requires one of: real_qc_encoded_clusters_location, "
                            "real_qc_precomputed_ev_data_location, or "
                            "real_qc_precomputed_ev_metadata_location."
                        )
                    if (
                            real_qc_precomputed_ev_metadata_location is None
                            and real_qc_num_selected_clusters is None
                    ):
                        raise ValueError(
                            "Real-QC subset requires real_qc_num_selected_clusters unless "
                            "real_qc_precomputed_ev_metadata_location is provided."
                        )

                    common_real_qc_kwargs = dict(
                        encoded_clusters_location=real_qc_encoded_clusters_location,
                        precomputed_cluster_ev_data_location=real_qc_precomputed_ev_data_location,
                        precomputed_cluster_ev_metadata_location=real_qc_precomputed_ev_metadata_location,
                        num_selected_clusters=(
                            int(real_qc_num_selected_clusters)
                            if real_qc_num_selected_clusters is not None else None
                        ),
                        num_qubits=11,
                        num_shots=int(real_qc_num_shots),
                        prev_time_steps=prev_t,
                        include_shot_feature=bool(uncertainty),
                        target_image=fine_tune,
                        meltpool_dir="../processed_images",
                    )
                    train_dataset = KMeansRealQuantumSubsetDataset(
                        usable_sample_indices_location=real_qc_train_usable_indices_location,
                        compact_cluster_map_location=real_qc_train_compact_cluster_map_location,
                        target_latent_vectors_location="process_parameters/train_latent_vectors.pt",
                        layer_img_num_file="./process_parameters/train_layer_img_map_subsetiso10.pkl",
                        **common_real_qc_kwargs,
                    )
                    val_dataset = KMeansRealQuantumSubsetDataset(
                        usable_sample_indices_location=real_qc_val_usable_indices_location,
                        compact_cluster_map_location=real_qc_val_compact_cluster_map_location,
                        target_latent_vectors_location="process_parameters/val_latent_vectors.pt",
                        layer_img_num_file="./process_parameters/val_layer_img_map_subsetiso10.pkl",
                        **common_real_qc_kwargs,
                    )
                    test_dataset = KMeansRealQuantumSubsetDataset(
                        usable_sample_indices_location=real_qc_test_usable_indices_location,
                        compact_cluster_map_location=real_qc_test_compact_cluster_map_location,
                        target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
                        layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
                        **common_real_qc_kwargs,
                    )
                elif uncertainty and shot_values:
                    if stochastic_resample:
                        base_counts_location = stochastic_base_counts_location or (
                            f"process_parameters/kmeans/encoded_{num_clusters}clusters"
                            f"{'_mb' if minibatch else ''}_iso10_{num_blocks}blocks_sampled_"
                            f"{int(stochastic_base_shots)}shots.mmap"
                        )
                        common_stochastic_kwargs = dict(
                            encoded_clusters_location=base_counts_location,
                            full_shots=int(stochastic_base_shots),
                            shot_values=shot_values,
                            target_image=fine_tune,
                            meltpool_dir="../processed_images",
                            prev_time_steps=prev_t,
                            num_qubits=11,
                            num_clusters=num_clusters,
                            random_seed=int(stochastic_random_seed),
                        )
                        train_dataset = KMeansStochasticShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/train_latent_vectors.pt",
                            index_location="process_parameters/train_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/train_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/train_layer_img_map_subsetiso10.pkl",
                            **common_stochastic_kwargs,
                        )
                        val_dataset = KMeansStochasticShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/val_latent_vectors.pt",
                            index_location="process_parameters/val_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/val_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/val_layer_img_map_subsetiso10.pkl",
                            **common_stochastic_kwargs,
                        )
                        test_dataset = KMeansStochasticShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
                            index_location="process_parameters/test_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/test_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
                            **common_stochastic_kwargs,
                        )
                    else:
                        if multishot_ev_metadata_location is None:
                            raise ValueError(
                                "Shot-cycling KMeans dataset requires precomputed EV cache metadata. "
                                "Provide --multishot-ev-metadata-location, or enable "
                                "--stochastic-shot-resample."
                            )

                        common_multishot_kwargs = dict(
                            shot_values=shot_values,
                            precomputed_cluster_ev_metadata_location=multishot_ev_metadata_location,
                            precomputed_cluster_ev_data_location=multishot_ev_data_location,
                            target_image=fine_tune,
                            meltpool_dir="../processed_images",
                            prev_time_steps=prev_t,
                            num_qubits=11,
                            num_clusters=num_clusters,
                        )
                        train_dataset = KMeansMultiShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/train_latent_vectors.pt",
                            index_location="process_parameters/train_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/train_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/train_layer_img_map_subsetiso10.pkl",
                            **common_multishot_kwargs,
                        )
                        val_dataset = KMeansMultiShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/val_latent_vectors.pt",
                            index_location="process_parameters/val_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/val_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/val_layer_img_map_subsetiso10.pkl",
                            **common_multishot_kwargs,
                        )
                        test_dataset = KMeansMultiShotMeltpoolDataset(
                            target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
                            index_location="process_parameters/test_data_index_map.pkl",
                            cluster_map_location=f"process_parameters/kmeans/test_{num_clusters}cluster_mapping.npy",
                            layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
                            **common_multishot_kwargs,
                        )
                else:
                    train_dataset = KMeansMeltpoolDataset(
                        encoded_clusters_location=f"process_parameters/kmeans/encoded"
                                                  f"_{num_clusters}clusters"
                                                  f"{'_mb' if minibatch else ''}_iso10_"
                                                  f"{num_blocks}blocks"
                                                  f"{'_sampled' if uncertainty else ''}."
                                                  f"{'mmap' if uncertainty else 'npy'}",
                        target_latent_vectors_location="process_parameters/train_latent_vectors.pt",
                        index_location="process_parameters/train_data_index_map.pkl",
                        cluster_map_location=f"process_parameters/kmeans/train_"
                                             f"{num_clusters}cluster_mapping.npy",
                        target_image=fine_tune,
                        layer_img_num_file="./process_parameters/train_layer_img_map_subsetiso10.pkl",
                        meltpool_dir="../processed_images",
                        prev_time_steps=prev_t,
                        sampled=uncertainty,
                        min_shots=1024,
                        max_shots=4096
                    )
                    val_dataset = KMeansMeltpoolDataset(
                        encoded_clusters_location=f"process_parameters/kmeans/encoded"
                                                  f"_{num_clusters}clusters"
                                                  f"{'_mb' if minibatch else ''}_iso10_"
                                                  f"{num_blocks}blocks"
                                                  f"{'_sampled' if uncertainty else ''}."
                                                  f"{'mmap' if uncertainty else 'npy'}",
                        target_latent_vectors_location="process_parameters/val_latent_vectors.pt",
                        index_location="process_parameters/val_data_index_map.pkl",
                        cluster_map_location=f"process_parameters/kmeans/val_"
                                             f"{num_clusters}cluster_mapping.npy",
                        target_image=fine_tune,
                        layer_img_num_file="./process_parameters/val_layer_img_map_subsetiso10.pkl",
                        meltpool_dir="../processed_images",
                        prev_time_steps=prev_t,
                        sampled=uncertainty,
                        min_shots=1024,
                        max_shots=4096
                    )
                    test_dataset = KMeansMeltpoolDataset(
                        encoded_clusters_location=f"process_parameters/kmeans/encoded"
                                                  f"_{num_clusters}clusters"
                                                  f"{'_mb' if minibatch else ''}_iso10_"
                                                  f"{num_blocks}blocks"
                                                  f"{'_sampled' if uncertainty else ''}."
                                                  f"{'mmap' if uncertainty else 'npy'}",
                        target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
                        index_location="process_parameters/test_data_index_map.pkl",
                        cluster_map_location=f"process_parameters/kmeans/test_"
                                             f"{num_clusters}cluster_mapping.npy",
                        target_image=fine_tune,
                        layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
                        meltpool_dir="../processed_images",
                        prev_time_steps=prev_t,
                        sampled=uncertainty,
                        min_shots=1024,
                        max_shots=4096
                    )
            elif precomputed:
                print("Using precomputed dataset from sampled shots for LSTM with quantum inputs.")
                train_dataset = KMeansPrecomputedDataset(
                    metadata_location="/mnt/data/meltpool/sampled_data"
                                      "/train_precomputed_sampled_50000clusters_5shots_256-4096_metadata.json",
                    target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                    expanded_index_location="/mnt/data/meltpool/sampled_data"
                                            "/train_precomputed_sampled_50000clusters_5shots_256-4096_expanded_index.mmap",
                    data_location="/mnt/data/meltpool/sampled_data"
                                  "/train_precomputed_sampled_50000clusters_5shots_256-4096_data"
                                  ".mmap"
                )
                val_dataset = KMeansPrecomputedDataset(
                    metadata_location="/mnt/data/meltpool/sampled_data"
                                      "/val_precomputed_sampled_50000clusters_5shots_256-4096_metadata.json",
                    target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                    expanded_index_location="/mnt/data/meltpool/sampled_data"
                                            "/val_precomputed_sampled_50000clusters_5shots_256-4096_expanded_index.mmap",
                    data_location="/mnt/data/meltpool/sampled_data"
                                  "/val_precomputed_sampled_50000clusters_5shots_256-4096_data"
                                  ".mmap"
                )
                test_dataset = KMeansPrecomputedDataset(
                    metadata_location="/mnt/data/meltpool/sampled_data"
                                      "/test_precomputed_sampled_50000clusters_5shots_256-4096_metadata.json",
                    target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
                    expanded_index_location="/mnt/data/meltpool/sampled_data"
                                            "/test_precomputed_sampled_50000clusters_5shots_256-4096_expanded_index.mmap",
                    data_location="/mnt/data/meltpool/sampled_data"
                                  "/test_precomputed_sampled_50000clusters_5shots_256-4096_data"
                                  ".mmap"
                )
            else:
                train_dataset = MeltpoolDatasetClass(
                    data_location="./process_parameters/train_data_quantum_subsetiso10.mmap",
                    target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                    index_location="./process_parameters/train_data_index_map_subsetiso10.pkl",
                    data_type='quantum',
                    merged=False,
                    target_image=fine_tune,
                    layer_img_num_file="./process_parameters/train_layer_img_map_subsetiso10.pkl",
                    meltpool_dir="../processed_images",
                    prev_time_steps=prev_t
                )
                val_dataset = MeltpoolDatasetClass(
                    data_location="./process_parameters/val_data_quantum_subsetiso10.mmap",
                    target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                    index_location="./process_parameters/val_data_index_map_subsetiso10.pkl",
                    data_type='quantum',
                    merged=False,
                    target_image=fine_tune,
                    layer_img_num_file="./process_parameters/val_layer_img_map_subsetiso10.pkl",
                    meltpool_dir="../processed_images",
                    prev_time_steps=prev_t
                )
                test_dataset = MeltpoolDatasetClass(
                    data_location="./process_parameters/test_data_quantum_subsetiso10.mmap",
                    target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
                    index_location="./process_parameters/test_data_index_map_subsetiso10.pkl",
                    data_type='quantum',
                    merged=False,
                    target_image=fine_tune,
                    layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
                    meltpool_dir="../processed_images",
                    prev_time_steps=prev_t
                )
        elif nn_type == 'nn':
            # Create datasets and dataloaders for the NN model
            # (This dataset has only one row per sample since NN doesn't use sequences)
            train_dataset = MeltpoolDatasetClass(
                data_location="./process_parameters/train_data_quantum_subset7_50.npy",
                target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                index_location="./process_parameters/train_data_index_map_subset7_50.pkl",
                data_type='quantum',
                merged=True,
                target_image=fine_tune,
                layer_img_num_file="./process_parameters/train_layer_img_map_subset7_50.pkl",
                meltpool_dir="../processed_images"
            )
            val_dataset = MeltpoolDatasetClass(
                data_location="./process_parameters/val_data_quantum_subset7_50.npy",
                target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                index_location="./process_parameters/val_data_index_map_subset7_50.pkl",
                data_type='quantum',
                merged=True,
                target_image=fine_tune,
                layer_img_num_file="./process_parameters/val_layer_img_map_subset7_50.pkl",
                meltpool_dir="../processed_images"
            )
            test_dataset = MeltpoolDatasetClass(
                data_location="./process_parameters/test_data_quantum_subset7_50.npy",
                target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
                index_location="./process_parameters/test_data_index_map_subset7_50.pkl",
                data_type='quantum',
                merged=True,
                target_image=fine_tune,
                layer_img_num_file="./process_parameters/test_layer_img_map_subset7_50.pkl",
                meltpool_dir="../processed_images"
            )
        else:
            raise ValueError("nn_type must be 'lstm' or 'nn'.")
    else:  # Classical
        train_dataset = MeltpoolDataset(
            data_location="./process_parameters/train_data.mmap",
            target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
            index_location="./process_parameters/train_data_index_map.pkl",
            data_type='classical',
            merged=True if nn_type == 'nn' else False,
            target_image=fine_tune,
            layer_img_num_file="./process_parameters/train_layer_img_map_classical.pkl",
            meltpool_dir="../processed_images",
            prev_time_steps=prev_t
        )
        val_dataset = MeltpoolDataset(
            data_location="./process_parameters/val_data.mmap",
            target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
            index_location="./process_parameters/val_data_index_map.pkl",
            data_type='classical',
            merged=True if nn_type == 'nn' else False,
            target_image=fine_tune,
            layer_img_num_file="./process_parameters/val_layer_img_map_classical.pkl",
            meltpool_dir="../processed_images",
            prev_time_steps=prev_t
        )
        test_dataset = MeltpoolDataset(
            data_location="./process_parameters/test_data.mmap",
            target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
            index_location="./process_parameters/test_data_index_map.pkl",
            data_type='classical',
            merged=True if nn_type == 'nn' else False,
            target_image=fine_tune,
            layer_img_num_file="./process_parameters/test_layer_img_map_classical.pkl",
            meltpool_dir="../processed_images",
            prev_time_steps=prev_t
        )

    return train_dataset, val_dataset, test_dataset


def get_model(nn_type, num_parameters, latent_dim, hidden_size, num_layers, drop_prob,
              uncertainty, fine_tune=False, model_name=None, precomputed_data=False):
    if nn_type == 'lstm':
        model = MeltpoolLSTM(
            num_parameters=num_parameters,
            latent_vec_dim=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            drop_prob=drop_prob,
            uncertainty_estimation=uncertainty,
            precomputed_data=precomputed_data
        ).to(DEVICE)
    elif nn_type == 'nn':
        model = MeltpoolNN(
            input_size=num_parameters,
            latent_vec_dim=latent_dim,
            num_layers=num_layers,
            hidden_size=hidden_size,
            drop_prob=drop_prob,
            uncertainty_estimation=uncertainty
        ).to(DEVICE)
    else:
        raise ValueError("nn_type must be 'lstm' or 'nn'.")

    # if fine tune, also create the autoencoder model
    if fine_tune:
        autoencoder = ConvAutoencoder(in_channels=1, latent_dim=latent_dim)
        load_model(autoencoder, "models/autoencoder_best_BCE512.pth")
        autoencoder.to(DEVICE)

        # load best existing model for predictor as well
        best_model_path = f"models/{model_name}_best.pth"
        load_model(model, best_model_path)
    else:
        autoencoder = None

    return model, autoencoder


def build_dataloader(dataset, batch_size, shuffle, num_workers=0, pin_memory=True,
                     prefetch_factor=2):
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory and torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**loader_kwargs)


def _resolve_subset_indices_from_metadata(subset_metadata_location):
    metadata_path = Path(subset_metadata_location).resolve()
    if not metadata_path.exists():
        raise FileNotFoundError(f"Subset metadata file not found: {metadata_path}")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    splits = metadata.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("Subset metadata must include a top-level 'splits' object.")

    resolved = {}
    metadata_dir = metadata_path.parent
    for split in ("train", "val", "test"):
        split_info = splits.get(split, {})
        rel_path = split_info.get("usable_sample_indices_path")
        if not rel_path:
            raise ValueError(
                f"Subset metadata is missing splits.{split}.usable_sample_indices_path."
            )
        resolved[split] = str((metadata_dir / rel_path).resolve())
    return resolved


def _load_subset_indices(indices_location, split_name):
    arr = np.load(indices_location)
    if arr.ndim != 1:
        raise ValueError(f"{split_name} subset indices must be 1D, got shape {arr.shape}.")
    arr = arr.astype(np.int64, copy=False)
    if arr.size > 0 and int(arr.min()) < 0:
        raise ValueError(f"{split_name} subset indices contain negative values.")
    return arr


def _apply_subset_indices(dataset, indices, split_name):
    dataset_len = len(dataset)
    if indices.size == 0:
        raise ValueError(f"{split_name} subset indices are empty.")
    if int(indices.max()) >= dataset_len:
        raise ValueError(
            f"{split_name} subset indices out of bounds: max index {int(indices.max())}, "
            f"dataset length {dataset_len}."
        )
    return Subset(dataset, indices.tolist())


if __name__ == "__main__":

    # Use argparse for choosing classical or quantum
    parser = argparse.ArgumentParser(description="Train and evaluate Meltpool LSTM model.")
    parser.add_argument('--dataset', type=str, required=True, choices=['classical', 'quantum'])
    parser.add_argument('--nn_type', type=str, required=True, choices=['lstm', 'nn'], help='Type of neural network to use: lstm or nn')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of LSTM/NN layers')
    parser.add_argument('--num_blocks', type=int, default=1, help='Number of blocks used from '
                                                                  'quantum encoding (only applicable for quantum datasets)')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training and evaluation')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for the optimizer')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension size for LSTM layers')
    parser.add_argument('--prev_time_steps', type=int, default=50,
                        help='Number of previous time steps to use as input for LSTM (only applicable for LSTM model)')
    parser.add_argument('--resume', action='store_true', help='If set, resume training from the last checkpoint')
    parser.add_argument('--kmeans', action='store_true', help='If set, use k-means clustered inputs instead of raw process parameters')
    parser.add_argument('--num_clusters', type=int, default=10000,
                        help='Number of clusters to use if --kmeans is set')
    parser.add_argument('--minibatch', action='store_true',
                        help='If set, use smaller batches for training to reduce memory usage (only applicable for LSTM model with quantum inputs)')
    parser.add_argument('--precomputed', action='store_true', help='If set, use precomputed '
                                                                   'k-means clustered datasets instead of computing shots on the fly ('
                                                                   'only applicable for LSTM model with quantum inputs)')
    parser.add_argument('--test_only', action='store_true', help='If set, only run the test phase using a pre-trained model')
    parser.add_argument('--show_decoded', action='store_true', help='If set, display reconstructed meltpool images after testing')
    parser.add_argument('--uncertainty', action='store_true',
                        help='If set, the model will also estimate uncertainty by taking number of shots as an additional input and outputting both mean and variance')
    parser.add_argument(
        '--shot-values',
        type=int,
        nargs='+',
        default=None,
        help='Shot values to cycle through each epoch for KMeans sampled training (e.g. --shot-values 256 512 1024).',
    )
    parser.add_argument(
        '--multishot-ev-metadata-location',
        type=str,
        default=None,
        help='Optional metadata JSON for precomputed multi-shot cluster expectation cache.',
    )
    parser.add_argument(
        '--multishot-ev-data-location',
        type=str,
        default=None,
        help='Optional memmap path for precomputed multi-shot cluster expectation cache.',
    )
    parser.add_argument(
        '--stochastic-shot-resample',
        action='store_true',
        help=(
            "Use stochastic shot resampling from a single high-shot counts file at runtime "
            "for shot-cycling KMeans datasets."
        ),
    )
    parser.add_argument(
        '--stochastic-base-shots',
        type=int,
        default=4096,
        help='Base shot count available in the sampled encoded cluster counts file.',
    )
    parser.add_argument(
        '--stochastic-base-counts-location',
        type=str,
        default=None,
        help='Optional explicit path to the base sampled encoded cluster counts memmap.',
    )
    parser.add_argument(
        '--stochastic-random-seed',
        type=int,
        default=42,
        help='Base random seed for per-worker stochastic resampling.',
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of DataLoader worker processes for async loading.',
    )
    parser.add_argument(
        '--prefetch-factor',
        type=int,
        default=2,
        help='Number of prefetched batches per worker when num_workers > 0.',
    )
    parser.add_argument(
        '--no-pin-memory',
        action='store_true',
        help='Disable pinned host memory in DataLoader.',
    )
    parser.add_argument(
        '--real-qc-subset',
        action='store_true',
        help='Use only fully covered samples from real-quantum encoded selected clusters.',
    )
    parser.add_argument('--real-qc-encoded-clusters-location', type=str,
                        default="./process_parameters/quantum_data/quantum_encoded_clusters.mmap")
    parser.add_argument('--real-qc-precomputed-ev-data-location', type=str,
                        default="./process_parameters/quantum_data/cluster_ev_cache.mmap")
    parser.add_argument('--real-qc-precomputed-ev-metadata-location', type=str,
                        default="./process_parameters/quantum_data/cluster_ev_cache_metadata.json")
    parser.add_argument('--real-qc-num-selected-clusters', type=int, default=None)
    parser.add_argument('--real-qc-num-shots', type=int, default=4096)
    parser.add_argument('--real-qc-train-usable-indices-location', type=str,
                        default="./process_parameters/quantum_data/usable_sample_indices_train.npy")
    parser.add_argument('--real-qc-val-usable-indices-location', type=str,
                        default="./process_parameters/quantum_data/usable_sample_indices_val.npy")
    parser.add_argument('--real-qc-test-usable-indices-location', type=str,
                        default="./process_parameters/quantum_data/usable_sample_indices_test.npy")
    parser.add_argument('--real-qc-train-compact-cluster-map-location', type=str,
                        default="./process_parameters/quantum_data/compact_cluster_map_train.mmap")
    parser.add_argument('--real-qc-val-compact-cluster-map-location', type=str,
                        default="./process_parameters/quantum_data/compact_cluster_map_val.mmap")
    parser.add_argument('--real-qc-test-compact-cluster-map-location', type=str,
                        default="./process_parameters/quantum_data/compact_cluster_map_test.mmap")
    parser.add_argument(
        "--subset-metadata-location",
        type=str,
        default=None,
        help=(
            "Optional real_qc_subset_metadata.json used to auto-resolve subset usable indices "
            "for train/val/test."
        ),
    )
    parser.add_argument("--subset-train-indices-location", type=str, default=None)
    parser.add_argument("--subset-val-indices-location", type=str, default=None)
    parser.add_argument("--subset-test-indices-location", type=str, default=None)
    parser.add_argument(
        '--save-every-steps',
        type=int,
        default=0,
        help='If > 0, save interim model every N training batches.',
    )
    parser.add_argument(
        '--interim-model-path',
        type=str,
        default=None,
        help='Path for interim model snapshots (overwritten each interval).',
    )
    parser.add_argument('--fine_tune', action='store_true',
                        help='If set, fine-tune the model end-to-end with the pre-trained decoder using image reconstruction loss instead of latent vector loss')
    args = parser.parse_args()
    if args.shot_values and not (args.dataset == 'quantum' and args.kmeans and args.uncertainty):
        print(
            "Warning: --shot-values is only used with quantum + --kmeans + --uncertainty. "
            "Current settings will ignore shot cycling."
        )
    if args.shot_values:
        if any(int(s) <= 0 for s in args.shot_values):
            raise ValueError("All --shot-values must be positive integers.")
        if len(set(args.shot_values)) != len(args.shot_values):
            raise ValueError("--shot-values must not contain duplicates.")
        if (args.multishot_ev_metadata_location is None) and (not args.stochastic_shot_resample):
            raise ValueError(
                "--shot-values requires either --multishot-ev-metadata-location "
                "or --stochastic-shot-resample."
            )
    if args.stochastic_shot_resample and args.multishot_ev_metadata_location is not None:
        print(
            "Warning: both --stochastic-shot-resample and --multishot-ev-metadata-location are set. "
            "Using stochastic resampling path."
        )
    if args.stochastic_base_shots <= 0:
        raise ValueError("--stochastic-base-shots must be > 0.")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be > 0.")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")
    if args.real_qc_subset:
        required = {
            "--real-qc-train-usable-indices-location": args.real_qc_train_usable_indices_location,
            "--real-qc-val-usable-indices-location": args.real_qc_val_usable_indices_location,
            "--real-qc-test-usable-indices-location": args.real_qc_test_usable_indices_location,
            "--real-qc-train-compact-cluster-map-location": args.real_qc_train_compact_cluster_map_location,
            "--real-qc-val-compact-cluster-map-location": args.real_qc_val_compact_cluster_map_location,
            "--real-qc-test-compact-cluster-map-location": args.real_qc_test_compact_cluster_map_location,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"--real-qc-subset requires arguments: {missing}")
        if (
                args.real_qc_encoded_clusters_location is None
                and args.real_qc_precomputed_ev_data_location is None
                and args.real_qc_precomputed_ev_metadata_location is None
        ):
            raise ValueError(
                "--real-qc-subset requires one of: --real-qc-encoded-clusters-location, "
                "--real-qc-precomputed-ev-data-location, or "
                "--real-qc-precomputed-ev-metadata-location."
            )
        if (
                args.real_qc_precomputed_ev_metadata_location is None
                and args.real_qc_num_selected_clusters is None
        ):
            raise ValueError(
                "--real-qc-subset requires --real-qc-num-selected-clusters unless "
                "--real-qc-precomputed-ev-metadata-location is provided."
            )
        if args.real_qc_num_shots <= 0:
            raise ValueError("--real-qc-num-shots must be > 0.")

    if args.subset_metadata_location is not None:
        resolved_subset = _resolve_subset_indices_from_metadata(args.subset_metadata_location)
        if args.subset_train_indices_location is None:
            args.subset_train_indices_location = resolved_subset["train"]
        if args.subset_val_indices_location is None:
            args.subset_val_indices_location = resolved_subset["val"]
        if args.subset_test_indices_location is None:
            args.subset_test_indices_location = resolved_subset["test"]

    subset_requested = any([
        args.subset_train_indices_location,
        args.subset_val_indices_location,
        args.subset_test_indices_location,
    ])
    if subset_requested:
        subset_required = {
            "--subset-train-indices-location": args.subset_train_indices_location,
            "--subset-val-indices-location": args.subset_val_indices_location,
            "--subset-test-indices-location": args.subset_test_indices_location,
        }
        subset_missing = [k for k, v in subset_required.items() if v is None]
        if subset_missing:
            raise ValueError(
                f"Subset filtering requires all split files: {subset_missing}"
            )
        supported_subset_mode = (
                (args.dataset == "classical")
                or (
                        args.dataset == "quantum"
                        and args.kmeans
                        and (not args.uncertainty)
                        and (not args.precomputed)
                        and (not args.real_qc_subset)
                        and (not args.stochastic_shot_resample)
                        and (not args.shot_values)
                )
        )
        if not supported_subset_mode:
            raise ValueError(
                "Subset filtering is currently supported only for classical training and "
                "quantum+kmeans estimator training (no uncertainty/shot-cycling/real-qc-subset)."
            )

    # Hyperparameters
    latent_dim = 512  # Dimension of the target latent vector
    hidden_size = args.hidden_dim
    num_layers = args.num_layers
    dropout_prob = 0.2
    batch_size = args.batch_size
    n_blocks = args.num_blocks
    n_epochs = args.num_epochs
    learning_rate = args.lr
    nn_type = args.nn_type
    resume_training = args.resume
    uncertainty = args.uncertainty
    fine_tune_network = args.fine_tune
    prev_time_steps = args.prev_time_steps

    # Set torch seed for reproducibility
    torch.manual_seed(42)

    if args.nn_type == 'nn':
        PP_TO_USE = PP_TO_USE_7
    elif args.nn_type == 'lstm':
        PP_TO_USE = PP_TO_USE_10
    else:
        raise ValueError("nn_type must be 'lstm' or 'nn'.")

    if args.dataset == 'quantum':
        if nn_type == 'lstm':
            print("Using quantum-encoded process parameters with LSTM.")
            n_parameters = int(3 * (len(PP_TO_USE) + 1))
        else:  # nn_type == 'nn':
            print("Using quantum-encoded process parameters with NN.")
            num_qubits =  int(np.ceil(len(PP_TO_USE) * 50 / 3) + 1)
            n_parameters = num_qubits * 3
    else:  # Classical
        print("Using classical process parameters.")
        if nn_type == 'lstm':
            n_parameters = len(PP_TO_USE)  # Number of process parameters used
        else:  # nn_type == 'nn':
            n_parameters = len(PP_TO_USE) * 50  # Flattened sequence length

    if args.kmeans:
        name = f"{nn_type}_{args.dataset}_kmeans_{args.num_clusters}_{num_layers}layers" \
               f"{hidden_size}_{learning_rate}"
    else:
        name = f"{nn_type}_{args.dataset}_{num_layers}layers{hidden_size}_{learning_rate}"

    if prev_time_steps != 50 and nn_type == 'lstm':
        name += f"_{prev_time_steps}timesteps"

    if args.dataset == 'quantum':
        name += f"_{n_blocks}blocks"

    if args.precomputed:
        name += "_precomputed_sampled"
        n_parameters += 1  # Account for shots feature in precomputed datasets
    elif uncertainty:
        name += "_sampled"
        n_parameters += 1  # Account for shots feature when not using precomputed datasets
        if args.shot_values:
            name += f"_shotcycle{len(args.shot_values)}"
            if args.stochastic_shot_resample:
                name += f"_stochastic{int(args.stochastic_base_shots)}base"
    if args.real_qc_subset or subset_requested:
        name += "_realqc_subset" if args.real_qc_subset else "_subset"

    # Initialize model, loss function, and optimizer
    model, autoencoder = get_model(nn_type, n_parameters, latent_dim, hidden_size,
                                   num_layers, dropout_prob, uncertainty,
                                   fine_tune=fine_tune_network,
                                   model_name=name, precomputed_data=args.precomputed)

    if fine_tune_network:
        name = f"{name}_ft"

    if uncertainty or args.precomputed:
        loss_function = nn.GaussianNLLLoss()
    elif fine_tune_network:
        loss_function = nn.BCELoss()
    else:
        loss_function = nn.MSELoss()
    best_model_path = f"models/{name}_best.pth"

    # Get train and validation datasets/dataloaders
    train_dataset, val_dataset, test_dataset = get_datasets(
        dataset_type=args.dataset,
        nn_type=nn_type,
        kmeans=args.kmeans,
        num_clusters=args.num_clusters,
        num_blocks=n_blocks,
        minibatch=args.minibatch,
        uncertainty=args.uncertainty,
        fine_tune=fine_tune_network,
        prev_t=prev_time_steps,
        precomputed=args.precomputed,
        shot_values=args.shot_values,
        multishot_ev_metadata_location=args.multishot_ev_metadata_location,
        multishot_ev_data_location=args.multishot_ev_data_location,
        stochastic_resample=args.stochastic_shot_resample,
        stochastic_base_counts_location=args.stochastic_base_counts_location,
        stochastic_base_shots=args.stochastic_base_shots,
        stochastic_random_seed=args.stochastic_random_seed,
        real_qc_subset=args.real_qc_subset,
        real_qc_encoded_clusters_location=args.real_qc_encoded_clusters_location,
        real_qc_precomputed_ev_data_location=args.real_qc_precomputed_ev_data_location,
        real_qc_precomputed_ev_metadata_location=args.real_qc_precomputed_ev_metadata_location,
        real_qc_num_selected_clusters=args.real_qc_num_selected_clusters,
        real_qc_num_shots=args.real_qc_num_shots,
        real_qc_train_usable_indices_location=args.real_qc_train_usable_indices_location,
        real_qc_val_usable_indices_location=args.real_qc_val_usable_indices_location,
        real_qc_test_usable_indices_location=args.real_qc_test_usable_indices_location,
        real_qc_train_compact_cluster_map_location=args.real_qc_train_compact_cluster_map_location,
        real_qc_val_compact_cluster_map_location=args.real_qc_val_compact_cluster_map_location,
        real_qc_test_compact_cluster_map_location=args.real_qc_test_compact_cluster_map_location,
    )

    if subset_requested:
        orig_train_len = len(train_dataset)
        orig_val_len = len(val_dataset)
        orig_test_len = len(test_dataset)

        train_subset_idx = _load_subset_indices(args.subset_train_indices_location, "train")
        val_subset_idx = _load_subset_indices(args.subset_val_indices_location, "val")
        test_subset_idx = _load_subset_indices(args.subset_test_indices_location, "test")

        train_dataset = _apply_subset_indices(train_dataset, train_subset_idx, "train")
        val_dataset = _apply_subset_indices(val_dataset, val_subset_idx, "val")
        test_dataset = _apply_subset_indices(test_dataset, test_subset_idx, "test")

        print("[SubsetFilter] Applied subset indices to all splits:")
        print(
            f"  train: {orig_train_len} -> {len(train_dataset)} "
            f"({args.subset_train_indices_location})"
        )
        print(
            f"  val:   {orig_val_len} -> {len(val_dataset)} "
            f"({args.subset_val_indices_location})"
        )
        print(
            f"  test:  {orig_test_len} -> {len(test_dataset)} "
            f"({args.subset_test_indices_location})"
        )

    # ------------------------- Training ------------------------ #
    if not args.test_only:
        train_loader = build_dataloader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory,
            prefetch_factor=args.prefetch_factor,
        )
        val_loader = build_dataloader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory,
            prefetch_factor=args.prefetch_factor,
        )

        # Train the model
        parameters_to_optimize = model.parameters()
        if fine_tune_network and autoencoder is not None:
            parameters_to_optimize = list(model.parameters()) + list(autoencoder.parameters())
        optimizer = torch.optim.Adam(parameters_to_optimize, lr=learning_rate)
        log_dir = f"runs/{name}"
        train_network(
            model=model,
            criterion=loss_function,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=n_epochs,
            start_from_checkpoint=resume_training,
            checkpoint_path=f"checkpoints/{nn_type}_checkpoint.pth",
            best_model_path=best_model_path,
            log_dir=log_dir,
            uncertainty=uncertainty,
            fine_tune=fine_tune_network,
            autoencoder=autoencoder,
            precomputed_data=args.precomputed,
            save_every_steps=args.save_every_steps,
            interim_model_path=args.interim_model_path,
        )

    # ------------------------ Testing ------------------------ #
    # Load the trained model for evaluation
    load_model(model, best_model_path)
    if fine_tune_network:
        load_model(autoencoder, best_model_path.replace('.pth', '_autoencoder.pth'))
    # Test the model
    test_loader = build_dataloader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        prefetch_factor=args.prefetch_factor,
    )
    test_network(model, loss_function, test_loader, uncertainty=uncertainty,
                 fine_tune=fine_tune_network, autoencoder=autoencoder,
                 precomputed_data=args.precomputed)

    if args.show_decoded:
        # Load the pre-trained decoder
        decoder_trained = ConvAutoencoder(latent_dim=latent_dim).to(DEVICE)
        load_model(decoder_trained, "models/autoencoder_best_BCE512.pth")
        evaluate_uncertainty_results(model, decoder_trained, test_loader)
