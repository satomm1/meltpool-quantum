import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
from torchvision import transforms

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import argparse
import os

from predictor import MeltpoolPredictorQuantum, MeltpoolPredictorBaseline, MeltpoolDataset
from utils import save_model, load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NetworkTrainer:
    def __init__(self,
                 model: nn.Module,
                 dataset: MeltpoolDataset,
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 train_split: float = 0.8,
                 val_split: float = 0.1,
                 test_split: float = 0.1,
                 seed: int = 42,
                 mode: str = "full"):
        self.model = model
        self.dataset = dataset
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed
        self.mode = mode

        # Renormalize splits (in case they don't sum to 1)
        total = train_split + val_split + test_split
        self.train_split = train_split / total
        self.val_split = val_split / total
        self.test_split = test_split / total

        print("Using device:", DEVICE)

        # Define the optimizer and loss function
        if self.mode == "full":
            parameters_to_update = list(self.model.pp_model.parameters()) + list(self.model.model.parameters())
            self.optimizer = torch.optim.Adam(parameters_to_update, lr=self.learning_rate)
        elif self.mode == "image_only":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif self.mode == "baseline":
            parameters_to_update = ( list((self.model.pp_encoder.parameters())) +
                                    list(self.model.quantum_model.pp_model.parameters()) +
                                    list(self.model.quantum_model.model.parameters()))
            self.optimizer = torch.optim.Adam(parameters_to_update, lr=self.learning_rate)
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        self.criterion = nn.MSELoss()

        # Create the splits and data loaders
        n = len(self.dataset)
        indices = np.arange(n)

        rng = np.random.default_rng(self.seed)
        rng.shuffle(indices)

        train_indices = indices[:int(train_split * n)]
        val_indices = indices[int(train_split * n):int((train_split + val_split) * n)]
        test_indices = indices[int((train_split + val_split) * n):]

        assert len(train_indices) + len(val_indices) + len(test_indices) == n, "Splits do not sum to total dataset size"

        self.train_set = Subset(self.dataset, train_indices)
        self.val_set = Subset(self.dataset, val_indices)
        self.test_set = Subset(self.dataset, test_indices)

        # Seed PyTorch and provide a generator so DataLoader shuffle is reproducible
        torch.manual_seed(self.seed)
        dl_generator = torch.Generator(device='cpu')
        dl_generator.manual_seed(self.seed)

        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False)

        self.model.to(DEVICE)


    def train(self, num_epochs: int = 1, save_path: str = None, log_path: str = None):

        train_history = []
        val_history = []

        best_validation_loss = float('inf')
        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()

            ######## TRAIN ########
            self.model.train()
            train_loss = 0

            train_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]", unit=" batch", leave=False)

            for batch in train_bar:
                # Get the inputs and move to device
                pps, images, gt = batch
                pps = pps.to(DEVICE)
                images = images.to(DEVICE)
                gt = gt.to(DEVICE)

                # Zero the gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(pps, images)

                # Get the loss
                if self.mode == "full" or self.mode == "baseline":
                    loss = self.criterion(outputs, gt)
                elif self.mode == "image_only":
                    loss = self.criterion(outputs, images)
                else:
                    raise ValueError(f"Invalid mode: {self.mode}")

                # Backward pass and optimization
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * pps.size(0)
                train_bar.set_postfix(loss=loss.item())

            train_history.append(train_loss)

            epoch_train_end_time = time.time()

            ######## VALIDATION ########
            self.model.eval()
            val_loss = 0

            val_bar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{num_epochs} [Val]", unit=" batch", leave=False)

            with torch.no_grad():
                for batch in val_bar:
                    # Get the inputs and move to device
                    pps, images, gt = batch
                    pps = pps.to(DEVICE)
                    images = images.to(DEVICE)
                    gt = gt.to(DEVICE)

                    # Forward pass
                    outputs = self.model(pps, images)

                    # Get the loss
                    if self.mode == "full" or self.mode == "baseline":
                        loss = self.criterion(outputs, gt)
                    elif self.mode == "image_only":
                        loss = self.criterion(outputs, images)
                    else:
                        raise ValueError(f"Invalid mode: {self.mode}")

                    val_loss += loss.item() * pps.size(0)
                    val_bar.set_postfix(loss=loss.item())

            val_history.append(val_loss)

            epoch_val_end_time = time.time()
            train_time = epoch_train_end_time - epoch_start_time
            val_time = epoch_val_end_time - epoch_train_end_time

            # Log the results
            print(f"\r\nEpoch {epoch}/{num_epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
            print(f"Time - Train: {train_time:.2f}s, Val: {val_time:.2f}s\r\n")

            if log_path is not None:
                with open(log_path, "a") as log_file:
                    log_file.write(f"Epoch {epoch}/{num_epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}\n")
                    log_file.write(f"Time - Train: {train_time:.2f}s, Val: {val_time:.2f}s\n\n")

            # Save the model if a path is provided
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss

                if save_path is not None:
                    save_model(self.model, save_path)

            # Always save the latest model
            if save_path is not None:
                latest_save_path = save_path.replace(".pth", "_latest.pth")
                save_model(self.model, latest_save_path)

            # Pause briefly to ensure tqdm output is readable
            time.sleep(0.1)

        # Generate and save the training history plot
        self.generate_history_plot(train_history, val_history)

    def test(self, log_path: str = None):
        """
        Evaluate the model on the test set.

        Returns:
            float: Test loss
        """
        self.model.eval()

        test_loss = 0
        test_bar = tqdm(self.test_loader, desc="Testing", unit=" batch", leave=False)

        with torch.no_grad():
            for batch in test_bar:
                # Get the inputs and move to device
                pps, images, gt = batch
                pps = pps.to(DEVICE)
                images = images.to(DEVICE)
                gt = gt.to(DEVICE)

                # Forward pass
                outputs = self.model(pps, images)

                # Get the loss
                if self.mode == "full" or self.mode == "baseline":
                    loss = self.criterion(outputs, gt)
                elif self.mode == "image_only":
                    loss = self.criterion(outputs, images)
                else:
                    raise ValueError(f"Invalid mode: {self.mode}")

                test_loss += loss.item() * pps.size(0)
                test_bar.set_postfix(loss=loss.item())

        print(f"Test Loss: {test_loss:.6f}")

        if log_path is not None:
            with open(log_path, "a") as log_file:
                log_file.write(f"Test Loss: {test_loss:.6f}\n")

        return test_loss

    def generate_history_plot(self, train_history, val_history, save_path: str = "training_history.png"):
        epochs = np.arange(1, len(train_history) + 1)

        plt.figure(figsize=(10, 6))
        # ensure positive values for log scale
        eps = 1e-8
        train_vals = np.maximum(np.array(train_history, dtype=float), eps)
        val_vals = np.maximum(np.array(val_history, dtype=float), eps)
        plt.plot(epochs, train_vals, label='Training Loss')
        plt.plot(epochs, val_vals, label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.title('Training and Validation Loss History')
        plt.legend()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.savefig(save_path)
        plt.close()
        print(f"Training history plot saved to {save_path}")

if __name__ == "__main__":

    # Use argparse to set parameters as needed
    parser = argparse.ArgumentParser(description="Train Meltpool Predictor Network")
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--save_path', type=str, default='meltpool_predictor_trained.pth', help='Path to save the trained model')
    parser.add_argument('--load_path', type=str, default='meltpool_predictor_trained.pth', help='Path to load the pre-trained model')
    parser.add_argument('--model_type', type=str, default='quantum', choices=['quantum', 'baseline'], help='Type of model to use')
    args = parser.parse_args()

    LR = args.lr
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    SAVE_PATH = args.save_path
    LOAD_PATH = args.load_path
    MODEL_TYPE = args.model_type

    print("Training parameters:")
    print(f"Model Type: {MODEL_TYPE}")
    print(f"Learning Rate: {LR}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Model Load Path: {LOAD_PATH}")
    print(f"Model Save Path: {SAVE_PATH}")

    # Setup Logging
    log_dir = "./log"
    # Create log directory if it doesn't exist
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # Get counts of files in log directory
    log_file_count = len([name for name in os.listdir(log_dir) if os.path.isfile(os.path.join(log_dir, name))])
    log_file_path = os.path.join(log_dir, f"training_log_{log_file_count + 1}.txt")
    # Append to the log file
    with open(log_file_path, "a") as log_file:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        log_file.write(f"Training the {MODEL_TYPE} model\n")
        log_file.write(f"Timestamp: {timestamp}\n")
        log_file.write(f'Learning Rate: {LR}\n')
        log_file.write(f'Batch Size: {BATCH_SIZE}\n')
        log_file.write(f'Epochs: {EPOCHS}\n')
        log_file.write(f'Model Load Path: {LOAD_PATH}\n')
        log_file.write(f'Model Save Path: {SAVE_PATH}\n\n')

    meltpool_transforms = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    if MODEL_TYPE == 'baseline':
        pp_dir = "./process_parameters/classical_pp_inputs"
    elif MODEL_TYPE == 'quantum':
        pp_dir = "./process_parameters/encoded_pp_files"
    else:
        raise ValueError(f"Invalid MODEL_TYPE: {MODEL_TYPE}")

    # Create the Dataset
    meltpool_data = MeltpoolDataset(
        meltpool_dir="./meltpool_images",
        pp_dir=pp_dir,
        ground_truth_dir="./ground_truth",
        image_transform=meltpool_transforms
    )

    if MODEL_TYPE == 'baseline':
        net = MeltpoolPredictorBaseline(pp_input_dim=57, pp_quantum_dim=168, img_input_dim=(1, 128, 128), output_dim=1,
                                       pp_hidden_dims=[128,128,64,64],
                                       combined_hidden_dims=[2048,1024,512,256,128,64,32]
                                       ).to(DEVICE)
        mode = "baseline"
    elif MODEL_TYPE == 'quantum':
        net = MeltpoolPredictorQuantum(pp_input_dim=168, img_input_dim=(1, 128, 128), output_dim=1,
                                       pp_hidden_dims=[128,128,64,64],
                                       combined_hidden_dims=[2048,1024,512,256,128,64,32]
                                       ).to(DEVICE)
        mode = "full"
    load_model(net, LOAD_PATH)


    trainer = NetworkTrainer(
        model=net,
        dataset=meltpool_data,
        learning_rate=LR,
        batch_size=BATCH_SIZE,
        mode=mode
    )

    trainer.train(num_epochs=EPOCHS, save_path=SAVE_PATH, log_path=log_file_path)

    time.sleep(0.1)
    trainer.test(log_path=log_file_path)



