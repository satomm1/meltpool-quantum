import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision import transforms

from typing import List, Type

from datasets import MeltpoolDataset
from utils import *

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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