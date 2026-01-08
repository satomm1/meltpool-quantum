import torch
from typing import List, Type
from typing import Optional, Callable, Union, Sequence, Tuple
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import pandas as pd

import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from utils import save_model, load_model

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MeltpoolDataset(Dataset):
    """
    Pytorch Dataset for meltpool data. Dataset consists of quantum encoded
    process parameters and corresponding melt pool images captured by a 
    coaxial camera.

    Args:
        meltpool_dir: Directory containing meltpool images (str)
        pp_dir: Directory containing process parameter CSV files (str)
    """

    def __init__(
        self,
        meltpool_dir: str,
        pp_dir: str,
        ground_truth_dir: Optional[str] = None,
        image_transform: Optional[Callable] = None,
    ):
        # Save the dataset directories
        self.meltpool_dir = meltpool_dir
        self.pp_dir = pp_dir
        self.ground_truth_dir = ground_truth_dir

        # Save transforms
        self.image_transform = image_transform

        # Initialize data storage
        self.X = dict()
        self.ground_truth = dict()
        self.num_data = dict()
        self.length = 0

        # Load all process parameter data into memory
        for file in os.listdir(pp_dir):
            if file.endswith('.csv'):
                layer_num = int(file.split('_')[6].split('.')[0][5:])  # assuming filename format 'normalized_T500_3D_Scan_Strategies_fused_layerxxxx.csv'

                if layer_num == 1 or layer_num == 5 or layer_num == 6:
                    # Skip layers 1 and 5 as per original code
                    continue

                pp_data = pd.read_csv(os.path.join(pp_dir, file))
                
                # Process pp_data as needed and store in self.X
                self.X[layer_num] = pp_data.values
                self.num_data[layer_num] = len(pp_data)
                self.length += len(pp_data)

        self.layer_nums = sorted(self.X.keys())

        # Load ground truth if provided
        if ground_truth_dir:
            for file in os.listdir(ground_truth_dir):
                if file.endswith('.csv'):
                    layer_num = int(file.split('_')[-1].split('.')[0][5:])
                    if layer_num == 1 or layer_num == 5 or layer_num == 6:
                        pass
                    else:
                        gt_data = pd.read_csv(os.path.join(ground_truth_dir, file))
                        self.ground_truth[layer_num] = gt_data.values

    def __len__(self) -> int:
        return self.length

    def get_layer_from_index(self, idx: int):
        cumulative = 0
        for layer_num in self.layer_nums:
            layer_size = self.num_data[layer_num]
            if idx < cumulative + layer_size:
                return layer_num, idx - cumulative
            cumulative += layer_size
        raise IndexError("Index out of range")

    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        layer_num, idx = self.get_layer_from_index(idx)

        # Get the process parameter data
        x = self.X[layer_num][idx]
        x = torch.tensor(x, dtype=torch.float32)

        # Get the meltpool image
        prior_img_idx = idx  # Image indexing starts from 1
        if prior_img_idx == 0:
            image = Image.new('L', (128, 128))  # black image for first index
        else:
            img_path = self.meltpool_dir + f"/layer{layer_num}/layer{layer_num}_{prior_img_idx}.png"
            image = Image.open(img_path)
        if self.image_transform:
            image = self.image_transform(image)

        try:
            if self.ground_truth_dir:
                gt = self.ground_truth[layer_num][idx]
                gt = torch.tensor(gt, dtype=torch.float32)
                return x, image, gt
        except IndexError:
            print(f"IndexError: layer {layer_num}, idx {idx}")

        return x, image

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

class MeltpoolPredictorBaseline(nn.Module):
    """
        A configurable neural network used for purely classical melt pool tasks
        We first need to encode the process parameters using a neural network, and
        then use the same neural network as in MeltpoolPredictorQuantum to combine the encoded
        process parameters with the meltpool image features.
        Args:
        - pp_input_dim: dimensionality of process parameter input features
        - img_input_dim: dimensionality of meltpool image input (channels, height, width
        - output_dim: dimensionality of network output (logits)
        - hidden_dims: list of hidden layer sizes
        - activation: nn.Module class for activation (e.g. nn.ReLU)
        - dropout: dropout probability between hidden layers
        - use_batchnorm: whether to use BatchNorm1d after hidden layers
        """
    def __init__(
        self,
        pp_input_dim: int,
        pp_quantum_dim: int,
        img_input_dim: (int, int, int),
        output_dim: int,
        pp_hidden_dims: List[int] = (128, 64),
        combined_hidden_dims: List[int] = (128, 64),
        activation: Type[nn.Module] = nn.ReLU,
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        self.quantum_model = MeltpoolPredictorQuantum(
            pp_input_dim=pp_quantum_dim,
            img_input_dim=img_input_dim,
            output_dim=output_dim,
            pp_hidden_dims=pp_hidden_dims,
            combined_hidden_dims=combined_hidden_dims,
            activation=activation,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )

        pp_hidden_dims = [512, 256, 256, pp_quantum_dim]

        pp_encoder_layers: List[nn.Module] = []
        in_dim = pp_input_dim
        for h in pp_hidden_dims:
            pp_encoder_layers.append(nn.Linear(in_dim, h))
            if use_batchnorm:
                pp_encoder_layers.append(nn.BatchNorm1d(h))
            pp_encoder_layers.append(activation())
            if dropout > 0.0:
                pp_encoder_layers.append(nn.Dropout(dropout))
            in_dim = h

        self.pp_encoder = nn.Sequential(*pp_encoder_layers)

    def forward(self, pps: torch.Tensor, imgs: torch.Tensor) -> torch.Tensor:
        """
        First encodes the process parameters using a neural network, then combines
        the encoded process parameters with the meltpool image features using the
        same neural network structure as in Quantum Encoded Meltpool Predictor.

        Args:
            pps: the process parameters tensor (batch_size x input_dim)
            imgs: the meltpool images tensor (batch_size x channels x height x width)

        Returns:
            the prediction tensor (batch_size x output_dim)
        """
        encoded_pps = self.pp_encoder(pps)  # Encode the process parameters
        return self.quantum_model(encoded_pps, imgs)  # Use the quantum model structure for prediction


class MeltpoolPredictorQuantum(nn.Module):
    """
    A configurable neural network.
    - pp_input_dim: dimensionality of process parameter input features
    - img_input_dim: dimensionality of meltpool image input (channels, height, width
    - output_dim: dimensionality of network output (logits)
    - hidden_dims: list of hidden layer sizes
    - activation: nn.Module class for activation (e.g. nn.ReLU)
    - dropout: dropout probability between hidden layers
    - use_batchnorm: whether to use BatchNorm1d after hidden layers
    """
    def __init__(
        self,
        pp_input_dim: int,
        img_input_dim: (int, int, int),
        output_dim: int,
        pp_hidden_dims: List[int] = (128, 64),
        combined_hidden_dims: List[int] = (128, 64),
        activation: Type[nn.Module] = nn.ReLU,
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        pp_layers: List[nn.Module] = []
        in_dim = pp_input_dim

        for h in pp_hidden_dims:
            pp_layers.append(nn.Linear(in_dim, h))
            if use_batchnorm:
                pp_layers.append(nn.BatchNorm1d(h))
            pp_layers.append(activation())
            if dropout > 0.0:
                pp_layers.append(nn.Dropout(dropout))
            in_dim = h

        # img_layers: List[nn.Module] = []
        # c, h, w = img_input_dim
        #
        # # Simple CNN for image feature extraction
        # img_layers.append(nn.Conv2d(c, 16, kernel_size=3, stride=1, padding=1))
        # img_layers.append(nn.ReLU())
        # img_layers.append(nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1))
        # img_layers.append(nn.ReLU())
        # img_layers.append(nn.MaxPool2d(2, 2))
        # img_layers.append(nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1))
        # img_layers.append(nn.ReLU())
        # img_layers.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1))
        # img_layers.append(nn.ReLU())
        # img_layers.append(nn.MaxPool2d(2, 2))
        # img_layers.append(nn.Flatten())
        #
        # img_feature_dim = 32 * (h // 4) * (w // 4)  # after two maxpool layers
        #
        # self.img_extractor = nn.Sequential(*img_layers)

        img_feature_dim=512*16*16  # assuming input image size is 128x128

        in_dim += img_feature_dim  # combine pp features and img features

        combined_layers: List[nn.Module] = []
        for h in combined_hidden_dims:
            combined_layers.append(nn.Linear(in_dim, h))
            if use_batchnorm:
                combined_layers.append(nn.BatchNorm1d(h))
            combined_layers.append(activation())
            if dropout > 0.0:
                combined_layers.append(nn.Dropout(dropout))
            in_dim = h
        combined_layers.append(nn.Linear(in_dim, output_dim))

        self.pp_model = nn.Sequential(*pp_layers)
        # self.img_model = nn.Sequential(*img_layers)

        self.img_model = UNet(in_channels=1, num_classes=1)
        load_model(self.img_model, "unet_trained.pth")
        for p in self.img_model.parameters():
            p.requires_grad = False
        self.img_model.eval()

        self.model = nn.Sequential(*combined_layers)


        self._init_weights()
        self.to(DEVICE)

    def forward(self, pps: torch.Tensor, imgs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the neural network

        Inputs:
            pps: the process parameters tensor (batch_size x input_dim)
            imgs: the meltpool images tensor (batch_size x channels x height x width)

        Returns raw logits (no activation like softmax).
        """
        pp_features = self.pp_model(pps)
        # img_features = self.img_extractor(imgs)
        img_features = self.img_model.forward_encoder(imgs)
        img_features = img_features.view(img_features.size(0), -1)  # flatten
        pps = torch.cat((pp_features, img_features), dim=1)
        return self.model(pps)

    def _init_weights(self):
        """
        Initialize linear layers with Xavier uniform and zero biases.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


if __name__ == "__main__":
    meltpool_transforms = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    # Test the Dataset
    meltpool_data = MeltpoolDataset(
        meltpool_dir="./meltpool_images",
        pp_dir="./process_parameters/encoded_pp_files",
        ground_truth_dir="./ground_truth",
        image_transform=meltpool_transforms
    )

    print("Length of dataset:", len(meltpool_data))

    dataloader = DataLoader(meltpool_data, batch_size=4, shuffle=True)

    for batch in dataloader:
        pps, images, gt = batch
        print("Process parameters batch shape:", pps.shape)
        print("Meltpool images batch shape:", images.shape)
        print("Ground truth batch shape:", gt.shape)
        break

    # import matplotlib.pyplot as plt
    # batch_size = pps.shape[0]
    # for i in range(batch_size):
    #     pp = pps[i]
    #     image = images[i]
    #     meltpool_area = gt[i].item() * 100
    #     # Now plot the meltpool
    #     image_as_np = image.permute(1, 2, 0).numpy()
    #     plt.imshow(image_as_np, cmap='gray')
    #     plt.title(f"Meltpool Area: {meltpool_area:.4f} %")
    #     plt.show()

    # Test the MeltpoolPredictorQuantum
    net = MeltpoolPredictorQuantum(pp_input_dim=168, img_input_dim=(1, 128, 128), output_dim=1, pp_hidden_dims=[64, 32]).to(DEVICE)
    load_model(net, "meltpool_predictor.pth")
    pps = pps.to(DEVICE)
    images = images.to(DEVICE)
    prediction = net(pps, images)
    print(prediction)

    # Save the model
    save_model(net, "meltpool_predictor.pth")

    ############## Test Classical Dataset/Predictor ##############

    # Test the Classical Input Dataset
    meltpool_data = MeltpoolDataset(
        meltpool_dir="./meltpool_images",
        pp_dir="./process_parameters/classical_pp_inputs",
        ground_truth_dir="./ground_truth",
        image_transform=meltpool_transforms
    )

    print("Length of dataset:", len(meltpool_data))

    dataloader = DataLoader(meltpool_data, batch_size=4, shuffle=True)

    for batch in dataloader:
        pps, images, gt = batch
        print("Process parameters batch shape:", pps.shape)
        print("Meltpool images batch shape:", images.shape)
        print("Ground truth batch shape:", gt.shape)
        break

    # Test the MeltpoolPredictorBaseline
    net = MeltpoolPredictorBaseline(pp_input_dim=57, pp_quantum_dim=168, img_input_dim=(1, 128, 128), output_dim=1, pp_hidden_dims=[64, 32]).to(DEVICE)
    load_model(net, "meltpool_predictor.pth")
    pps = pps.to(DEVICE)
    images = images.to(DEVICE)
    prediction = net(pps, images)
    print(prediction)

    # Save the model
    save_model(net, "meltpool_predictor.pth")