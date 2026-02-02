import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

import tqdm
import numpy as np
import pickle
import matplotlib.pyplot as plt
import argparse

from unet import ConvAutoencoder
from utils import *

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PP_TO_USE_10 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use
PP_TO_USE_7 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'ED']  # Process parameters to use

class MachineParameterDataset(Dataset):
    """
    Custom Dataset for loading machine parameter sequences and their target latent vectors.
    """
    def __init__(self, mmap_location: str, index_location: str,
                 target_latent_vectors_location: str, data_type: str = 'classical',
                 num_pps_to_use: int = 10, merged: bool = False):
        """
        Args:
            mmap_location (str): Path to the memory-mapped file containing the data.
            index_location (str): Path to the index file specifying sequences and targets.
        """
        if data_type not in ['classical', 'quantum']:
            raise ValueError("data_type must be either 'classical' or 'quantum'")
        self.num_pps_to_use = num_pps_to_use
        self.merged = merged

        self.data_type = data_type
        # Set data length based on data type
        if data_type == 'classical':
            self.data_length = len(PP_TO_USE_10)
        else:  # Quantum
            self.data_length = (len(PP_TO_USE_10) + 1) * 3  # 3 parameters/qubit from quantum encoding

        # Load the index_location with pickle
        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)

        # Load the process parameter memory map
        mmap_shape = (self.num_samples*50, self.data_length)  # Assuming each sequence has 50 time steps
        self.X = np.memmap(mmap_location, dtype=np.float32, mode="r", shape=mmap_shape)

        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

    def __len__(self):
        # Return the total number of samples
        return self.num_samples

    def __getitem__(self, idx):
        # Get the sequence indices and target index from the index map
        pp = self.X[idx*50:(idx+1)*50]  # Sequence of 50 time steps
        if self.data_type == 'classical':
            target = self.target_latent_vectors[idx]

            if self.num_pps_to_use == 7:
                # Select only the specified process parameters
                pp = pp[:, [PP_TO_USE_10.index(pp_name) for pp_name in PP_TO_USE_7]]
            if self.merged:
                # Flatten the sequence into a single row
                pp = pp.flatten()
        else:  # Quantum
            latent_idx = self.index_map[idx]
            target = self.target_latent_vectors[latent_idx]

        # Convert to torch tensors
        pp = torch.tensor(pp, dtype=torch.float32)
        return pp, target

class MergedMachineParameterDataset(Dataset):
    """
    Custom Dataset for loading machine parameter sequences and their target latent vectors.
    """
    def __init__(self, data_location: str, index_location: str, target_latent_vectors_location: str, num_parameters=1):
        """
        Args:
            data_location (str): Path to the npy file containing the data.
            index_location (str): Path to the index file that give map from idx -> target latent vector.
        """
        self.data_length = num_parameters

        # Load the index_location with pickle
        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)

        # Load the process parameter memory map
        self.X = np.load(data_location)

        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

    def __len__(self):
        # Return the total number of samples
        return self.num_samples

    def __getitem__(self, idx):
        # In this merged dataset, each sample is already a single row
        pp = self.X[idx]
        latent_idx = self.index_map[idx]
        target = self.target_latent_vectors[latent_idx]

        # Convert to torch tensors
        pp = torch.tensor(pp, dtype=torch.float32)
        return pp, target


class MeltpoolLSTM(nn.Module):
    """
    A LSTM network for predicting the next meltpool image
    Configurable to use either all classical inputs or a hybrid quantum-classical approach.
    """

    def __init__(self, num_parameters, latent_dim, lstm_hidden_size=256, lstm_num_layers=2, dropout_prob=0.2):
        """
        Args:
            num_parameters (int): The number of features in the input sequence (e.g., 5 machine parameters).
            latent_dim (int): The dimension of the target 1D latent vector (e.g., 512).
            lstm_hidden_size (int): The number of features in the LSTM hidden state.
            lstm_num_layers (int): The number of stacked LSTM layers.
            dropout_prob (float): Dropout probability for regularization.
        """
        super(MeltpoolLSTM, self).__init__()

        self.num_parameters = num_parameters
        self.latent_dim = latent_dim
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers

        # The LSTM layer processes the input sequence.
        # batch_first=True means the input tensors will have shape (batch, seq, feature)
        self.lstm = nn.LSTM(
            input_size=num_parameters,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,  # This is crucial for easier data handling!
            dropout=dropout_prob if lstm_num_layers > 1 else 0  # Dropout is only applied between LSTM layers
        )

        # Don't need to initialize parameters randomly manually since nn.LSTM already initializes them

        # A dropout layer for regularization before the final prediction
        self.dropout = nn.Dropout(dropout_prob)

        # The final fully-connected layer that maps the LSTM's output
        # to the desired latent vector dimension.
        self.regressor_head = nn.Linear(lstm_hidden_size, latent_dim)

    def forward(self, x):
        """
        The forward pass of the model.
        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, lookback_window, num_parameters).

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

        return predicted_latent_vector

class MeltpoolNN(nn.Module):
    """
    A simple NN model for predicting meltpool latent vectors from process parameters. Considers
    all inputs at once rather than sequentially (like a RNN).
    """

    def __init__(self, input_size, latent_dim, num_layers=5, hidden_size=1024, dropout_prob=0.2):
        super(MeltpoolNN, self).__init__()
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
            if dropout_prob > 0:
                layers.append(nn.Dropout(dropout_prob))

        # Final layer maps to the latent dimension
        layers.append(nn.Linear(hidden_size, latent_dim))

        self.predictor = nn.Sequential(*layers)

    def forward(self, x):
        # Expect input shape: (batch_size, input_size)
        return self.predictor(x)

def train_LSTM(model, criterion, optimizer, train_loader, val_loader, num_epochs=10,
                      start_from_checkpoint=False,
                      checkpoint_path="checkpoints/lstm_checkpoint.pth",
                      best_model_path="models/lstm_best.pth",
                      log_dir="runs/lstm_experiment"):

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    start_epoch = 0
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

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

    # Main Training Loop
    for epoch in range(start_epoch, num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")

        # Train Phase
        model.train()
        train_loss = 0.0
        for batch in tqdm.tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{num_epochs}"):
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(pp)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(val_loader, desc=f"Validation Epoch {epoch+1}/{num_epochs}"):
                pp, target = batch
                pp = pp.to(DEVICE)
                target = target.to(DEVICE)
                outputs = model(pp)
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
            save_model(model, best_model_path)
            print(f"Model saved with validation loss: {best_val_loss:.4f}")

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

    print("\n--- Training Complete ---")
    writer.close()
    return model

def test_LSTM(model, criterion, test_loader):
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch in tqdm.tqdm(test_loader, desc="Testing"):
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)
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

if __name__ == "__main__":

    # Use argparse for choosing classical or quantum
    parser = argparse.ArgumentParser(description="Train and evaluate Meltpool LSTM model.")
    parser.add_argument('--dataset', type=str, required=True, choices=['classical', 'quantum'])
    parser.add_argument('--nn_type', type=str, required=True, choices=['lstm', 'nn'], help='Type of neural network to use: lstm or nn')
    parser.add_argument('--num_pps', type=int, required=True, choices=[7, 10], help='Number of process parameters to use (7 or 10)')
    parser.add_argument('--name', type=str, default='lstm', help='Filename to save/load the trained model')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of LSTM/NN layers')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training and evaluation')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for the optimizer')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension size for LSTM layers')
    parser.add_argument('--resume', action='store_true', help='If set, resume training from the last checkpoint')
    parser.add_argument('--test_only', action='store_true', help='If set, only run the test phase using a pre-trained model')
    parser.add_argument('--show_decoded', action='store_true', help='If set, display reconstructed meltpool images after testing')
    args = parser.parse_args()

    # Hyperparameters
    latent_dim = 512  # Dimension of the target latent vector
    lstm_hidden_size = args.hidden_dim
    lstm_num_layers = args.num_layers
    dropout_prob = 0.2
    batch_size = args.batch_size
    num_epochs = args.num_epochs
    learning_rate = args.lr
    nn_type = args.nn_type
    num_pps = args.num_pps
    resume_training = args.resume

    if num_pps == 7:
        PP_TO_USE = PP_TO_USE_7
    elif num_pps == 10:
        PP_TO_USE = PP_TO_USE_10

    if args.dataset == 'quantum':
        if nn_type == 'lstm':
            print("Using quantum-encoded process parameters with LSTM.")
            num_parameters = int(3*(len(PP_TO_USE) + 1))
        elif nn_type == 'nn':
            print("Using quantum-encoded process parameters with NN.")
            num_qubits =  int(np.ceil(num_pps * 50 / 3) + 1)
            num_parameters = num_qubits * 3
    else:  # Classical
        print("Using classical process parameters.")
        if nn_type == 'lstm':
            num_parameters = len(PP_TO_USE)  # Number of process parameters used
        elif nn_type == 'nn':
            num_parameters = len(PP_TO_USE) * 50  # Flattened sequence length

    if not args.test_only:
        # Get train and validation datasets/dataloaders
        if args.dataset == 'quantum':

            if nn_type == 'lstm':
                # Create datasets and dataloaders
                train_dataset = MachineParameterDataset(
                    mmap_location="./process_parameters/train_data_quantum_subset_all.mmap",
                    index_location="./process_parameters/train_data_index_map_subset.pkl",
                    target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                    data_type='quantum'
                )
                val_dataset = MachineParameterDataset(
                    mmap_location="./process_parameters/val_data_quantum_subset.mmap",
                    index_location="./process_parameters/val_data_index_map_subset.pkl",
                    target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                    data_type='quantum'
                )
            elif nn_type == 'nn':
                # Create datasets and dataloaders for the NN model
                # (This dataset has only one row per sample since NN doesn't use sequences)
                train_dataset = MergedMachineParameterDataset(
                    data_location="./process_parameters/train_data_quantum_subset7_50.npy",
                    index_location="./process_parameters/train_data_index_map_subset.pkl",
                    target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                    num_parameters=num_parameters
                )
                val_dataset = MergedMachineParameterDataset(
                    data_location="./process_parameters/val_data_quantum_subset7_50.npy",
                    index_location="./process_parameters/val_data_index_map_subset.pkl",
                    target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                    num_parameters=num_parameters
                )
        else:  # Classical
            # Create datasets and dataloaders

            train_dataset = MachineParameterDataset(
                mmap_location="./process_parameters/train_data.mmap",
                index_location="./process_parameters/train_data_index_map.pkl",
                target_latent_vectors_location="./process_parameters/train_latent_vectors.pt",
                data_type='classical',
                num_pps_to_use=num_pps,
                merged=True if nn_type == 'nn' else False
            )
            val_dataset = MachineParameterDataset(
                mmap_location="./process_parameters/val_data.mmap",
                index_location="./process_parameters/val_data_index_map.pkl",
                target_latent_vectors_location="./process_parameters/val_latent_vectors.pt",
                data_type='classical',
                num_pps_to_use=num_pps,
                merged=True if nn_type == 'nn' else False
            )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model, loss function, and optimizer
    if nn_type == 'lstm':
        model = MeltpoolLSTM(
            num_parameters=num_parameters,
            latent_dim=latent_dim,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            dropout_prob=dropout_prob
        ).to(DEVICE)
    elif nn_type == 'nn':
        model = MeltpoolNN(
            input_size=num_parameters,
            latent_dim=latent_dim,
            num_layers=lstm_num_layers,
            hidden_size=lstm_hidden_size,
            dropout_prob=dropout_prob
        ).to(DEVICE)

    criterion = nn.MSELoss()
    best_model_path = f"models/{args.name}_best.pth"

    if not args.test_only:
        # Train the model
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        log_dir = f"runs/{args.name}"
        train_LSTM(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            start_from_checkpoint=resume_training,
            checkpoint_path=f"checkpoints/{nn_type}_checkpoint.pth",
            best_model_path=best_model_path,
            log_dir=log_dir
        )

    # Get test dataset/dataloaders
    if args.dataset == 'quantum':
        if nn_type == 'lstm':
            test_dataset = MachineParameterDataset(
                mmap_location="./process_parameters/test_data_quantum_subset.mmap",
                index_location="./process_parameters/test_data_index_map_subset.pkl",
                target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
                data_type='quantum'
            )
        elif nn_type == 'nn':
            test_dataset = MergedMachineParameterDataset(
                data_location="./process_parameters/test_data_quantum_subset7_50.npy",
                index_location="./process_parameters/test_data_index_map_subset.pkl",
                target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
                num_parameters=num_parameters
            )
    else:  # Classical
        test_dataset = MachineParameterDataset(
            mmap_location="./process_parameters/test_data.mmap",
            index_location="./process_parameters/test_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
            data_type='classical',
            num_pps_to_use=num_pps,
            merged=True if nn_type == 'nn' else False
        )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    # Load the trained model for evaluation
    load_model(model, best_model_path)
    # Test the model
    test_LSTM(model, criterion, test_loader)

    if args.show_decoded:
        # Load the pre-trained decoder
        decoder = ConvAutoencoder(latent_dim=latent_dim).to(DEVICE)
        load_model(decoder, "models/autoencoder_best_BCE512.pth")
        # Display reconstructed meltpool images
        display_reconstructed_meltpools(model, decoder, test_loader)
