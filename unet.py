import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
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
    def __init__(self, in_channels=1, latent_dim=256, image_input_size=128):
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

def train_autoencoder(model, dataset, num_epochs=10, batch_size=32, learning_rate=0.001):

    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # For reproducibility
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):

        # First do train dataset
        model.train()
        train_loss = 0.0
        for data in tqdm.tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{num_epochs}"):
            optimizer.zero_grad()
            data = data.to(DEVICE)
            outputs = model(data)
            loss = criterion(outputs, data)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * data.size(0)

        avg_loss = train_loss / len(dataset)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

        # Second do validation dataset
        model.eval()
        val_loss = 0.0
        for data in tqdm.tqdm(val_loader, desc=f"Validation Epoch {epoch+1}/{num_epochs}"):
            data = data.to(DEVICE)
            with torch.no_grad():
                outputs = model(data)
                loss = criterion(outputs, data)
            val_loss += loss.item() * data.size(0)

        avg_val_loss = val_loss / len(val_dataset)
        print(f"Epoch [{epoch+1}/{num_epochs}], Validation Loss: {avg_val_loss:.4f}")

    # Finally do testing dataset
    model.eval()
    test_loss = 0.0
    for data in tqdm.tqdm(test_loader, desc="Testing"):
        data = data.to(DEVICE)
        with torch.no_grad():
            outputs = model(data)
            loss = criterion(outputs, data)
        test_loss += loss.item() * data.size(0)
    avg_test_loss = test_loss / len(test_dataset)
    print(f"Test Loss: {avg_test_loss:.4f}")

    return model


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

    model = ConvAutoencoder(in_channels=1, latent_dim=256).to(DEVICE)
    model.initialize_weights_randomly()

    trained_model = train_autoencoder(
        model,
        meltpool_data,
        num_epochs=5,
        batch_size=32,
        learning_rate=0.001
    )

    save_model(trained_model, "models/conv_autoencoder_trained.pth")


