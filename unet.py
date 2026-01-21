import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

import matplotlib.pyplot as plt
import os

from predictor import MeltpoolDataset
from train import NetworkTrainer
from utils import save_model, load_model
from datasets import MeltpoolDataset2

import time
import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            DoubleConv(in_channels, out_channels),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Pad if needed (for odd-sized inputs)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 =  Up(128, 64)

        self.outc = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, pps, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        out = self.outc(x)
        return out

    def forward_encoder(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        return x4

    def initialize_weights_randomly(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        print("UNet weights initialized randomly.")


class ConvAutoencoder(nn.Module):
    def __init__(self, in_channels=1, latent_dim=512, image_input_size=128):
        super().__init__()

        encoded_size = image_input_size // 8  # After 3 conv layers with stride 2

        # Create the encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Flatten(),
            nn.Linear(256 * encoded_size * encoded_size, latent_dim)
        )

        # Create the decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * encoded_size * encoded_size),
            nn.ReLU(True),
            nn.Unflatten(1, (256, encoded_size, encoded_size)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def initialize_weights_randomly(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        print("ConvAutoencoder weights initialized randomly.")

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def encode(self, x):
        return self.encoder(x)

    def decode(self, latent):
        return self.decoder(latent)

def train_autoencoder(model, criterion, optimizer, train_loader, val_loader, num_epochs=10,
                      start_from_checkpoint=False,
                      checkpoint_path="checkpoints/autoencoder_checkpoint.pth",
                      best_model_path="models/autoencoder_best.pth",
                      log_dir="runs/autoencoder_experiment"):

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
        for data in tqdm.tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{num_epochs}"):
            optimizer.zero_grad()
            data = data.to(DEVICE)
            outputs = model(data)
            loss = criterion(outputs, data)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data in tqdm.tqdm(val_loader, desc=f"Validation Epoch {epoch+1}/{num_epochs}"):
                data = data.to(DEVICE)
                outputs = model(data)
                loss = criterion(outputs, data)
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

def test_autoencoder(model, criterion, test_loader, visualize=False):
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for data in tqdm.tqdm(test_loader, desc="Testing"):
            data = data.to(DEVICE)
            outputs = model(data)
            loss = criterion(outputs, data)
            test_loss += loss.item()

            if visualize:
                # Visualize a few examples
                num_examples = min(8, data.size(0))
                fig, axes = plt.subplots(2, num_examples, figsize=(12, 6))
                for i in range(num_examples):
                    axes[0, i].imshow(data[i].cpu().squeeze(), cmap='gray')
                    axes[0, i].set_title("Original")
                    axes[0, i].axis('off')

                    axes[1, i].imshow(outputs[i].cpu().squeeze(), cmap='gray')
                    axes[1, i].set_title("Reconstructed")
                    axes[1, i].axis('off')

                plt.show()

                # Plot difference between original and reconstructed
                fig, axes = plt.subplots(1, num_examples, figsize=(12, 3))
                for i in range(num_examples):
                    difference = (data[i] - outputs[i])
                    axes[i].imshow(difference.cpu().squeeze(), cmap='gray')
                    axes[i].set_title("Difference")
                    axes[i].axis('off')

                encodings = model.encode(data)
                # Plot the encodings for 2 of the examples
                fig, axes = plt.subplots(1, 2, figsize=(6, 6))
                for i in range(2):
                    axes[i].plot(encodings[i].cpu().numpy())
                    axes[i].set_title(f"Encoding {i+1}")
                plt.show()


    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}")
    return avg_test_loss

def save_split_indices(subset, split: str, save_path: str):
    """
    Save the indices of the dataset split to a file

    This is to make sure we use the same splits for training the autoencoder
    and the other downstream tasks.

    Args
        split: One of 'train', 'val', 'test'
        save_path: Path to save the indices
    """
    dataset = subset.dataset
    indices = subset.indices
    indices = sorted(indices)

    # Delete the file if it exists
    if os.path.exists(os.path.join(save_path, f"{split}_indices.txt")):
        os.remove(os.path.join(save_path, f"{split}_indices.txt"))

    for i in range(len(indices)):
        layer_num, idx = dataset.get_layer_from_index(indices[i])
        with open(os.path.join(save_path, f"{split}_indices.txt"), 'a') as f:
            f.write(f"{layer_num},{idx}\n")

def save_latent_vectors(model, subset, split: str, save_path: str):
    """
    Save the latent vectors of the dataset split to a file

    Args
        split: One of 'train', 'val', 'test'
        save_path: Path to save the latent vectors
    """
    dataset = subset.dataset
    indices = subset.indices
    indices = sorted(indices)

    # Delete the file if it exists
    if os.path.exists(os.path.join(save_path, f"{split}_latent_vectors.pt")):
        os.remove(os.path.join(save_path, f"{split}_latent_vectors.pt"))

    all_latent_vectors = []

    model.eval()
    with torch.no_grad():
        for i in tqdm.tqdm(range(len(indices)), desc=f"Encoding {split} set"):
            layer, img_num = dataset.get_layer_from_index(indices[i])
            if layer == 1 or layer == 5:
                # Skip layer 1 since no process parameters and layer 5 since no meltpool images
                continue

            image = dataset.__getitem__(indices[i])
            image = image.to(DEVICE).unsqueeze(0)  # Add batch dimension
            latent_vector = model.encode(image)
            all_latent_vectors.append(latent_vector.cpu())

    all_latent_vectors = torch.cat(all_latent_vectors, dim=0)
    torch.save(all_latent_vectors, os.path.join(save_path, f"{split}_latent_vectors.pt"))
    print(f"Saved latent vectors for {split} set to {os.path.join(save_path, f'{split}_latent_vectors.pt')}")

if __name__ == "__main__":
    # meltpool_transforms = transforms.Compose([
    #     transforms.Resize((128, 128)),
    #     transforms.ToTensor(),
    # ])
    #
    # # Create the Dataset
    # meltpool_data = MeltpoolDataset(
    #     meltpool_dir="./meltpool_images",
    #     pp_dir="./process_parameters/encoded_pp_files",
    #     ground_truth_dir="./ground_truth",
    #     image_transform=meltpool_transforms
    # )
    #
    # net = UNet(in_channels=1, num_classes=1).to(DEVICE)
    # net.initialize_weights_randomly()
    #
    # trainer = NetworkTrainer(
    #     model=net,
    #     dataset=meltpool_data,
    #     learning_rate=0.001,
    #     batch_size=16,
    #     mode="image_only"
    # )
    #
    # trainer.train(num_epochs=3, save_path="unet_trained.pth")
    #
    # time.sleep(0.1)
    # trainer.test()

    meltpool_transforms_ae = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    meltpool_data = MeltpoolDataset2(meltpool_dir="../processed_images", image_transform=meltpool_transforms_ae)

    model = ConvAutoencoder(in_channels=1, latent_dim=512)
    model.initialize_weights_randomly()
    model.to(DEVICE)

    learning_rate = 0.001
    batch_size = 32

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_size = int(0.8 * len(meltpool_data))
    val_size = int(0.1 * len(meltpool_data))
    test_size = len(meltpool_data) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        meltpool_data, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # For reproducibility
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    trained_model = train_autoencoder(
        model,
        criterion,
        optimizer,
        train_loader,
        val_loader,
        num_epochs=20
    )


    load_model(model, "models/autoencoder_best_BCE512.pth")
    test_autoencoder(model, criterion, test_loader, visualize=True)

    # Save the latent vectors
    save_latent_vectors(model, train_dataset, "train", "process_parameters")
    save_latent_vectors(model, val_dataset, "val", "process_parameters")
    save_latent_vectors(model, test_dataset, "test", "process_parameters")

