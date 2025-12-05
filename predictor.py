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
        img_path = self.meltpool_dir + f"/layer{layer_num}/layer{layer_num}_{idx+1}.png"
        image = Image.open(img_path)
        if self.image_transform:
            image = self.image_transform(image)

        if self.ground_truth_dir:
            gt = self.ground_truth[layer_num][idx]
            gt = torch.tensor(gt, dtype=torch.float32)
            return x, image, gt

        return x, image

class MeltpoolPredictor(nn.Module):
    """
    A configurable neural network.
    - input_dim: dimensionality of input features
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
        hidden_dims: List[int] = (128, 64),
        activation: Type[nn.Module] = nn.ReLU,
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        pp_layers: List[nn.Module] = []
        in_dim = pp_input_dim

        for h in hidden_dims:
            pp_layers.append(nn.Linear(in_dim, h))
            if use_batchnorm:
                pp_layers.append(nn.BatchNorm1d(h))
            pp_layers.append(activation())
            if dropout > 0.0:
                pp_layers.append(nn.Dropout(dropout))
            in_dim = h

        img_layers: List[nn.Module] = []
        c, h, w = img_input_dim

        # Simple CNN for image feature extraction
        img_layers.append(nn.Conv2d(c, 16, kernel_size=3, stride=1, padding=1))
        img_layers.append(nn.ReLU())
        img_layers.append(nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1))
        img_layers.append(nn.ReLU())
        img_layers.append(nn.MaxPool2d(2, 2))
        img_layers.append(nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1))
        img_layers.append(nn.ReLU())
        img_layers.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1))
        img_layers.append(nn.ReLU())
        img_layers.append(nn.MaxPool2d(2, 2))
        img_layers.append(nn.Flatten())

        img_feature_dim = 32 * (h // 4) * (w // 4)  # after two maxpool layers

        self.img_extractor = nn.Sequential(*img_layers)
        in_dim += img_feature_dim  # combine pp features and img features

        combined_layers: List[nn.Module] = []
        for h in hidden_dims:
            combined_layers.append(nn.Linear(in_dim, h))
            if use_batchnorm:
                combined_layers.append(nn.BatchNorm1d(h))
            combined_layers.append(activation())
            if dropout > 0.0:
                combined_layers.append(nn.Dropout(dropout))
            in_dim = h
        combined_layers.append(nn.Linear(in_dim, output_dim))

        self.pp_model = nn.Sequential(*pp_layers)
        self.img_model = nn.Sequential(*img_layers)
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
        img_features = self.img_extractor(imgs)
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

    def save(self, path: str, print_msg=False):
        torch.save(self.state_dict(), path)
        if print_msg:
            print(f"Model saved to {path}")

    def load(self, path: str, map_location=DEVICE):
        try:
            self.load_state_dict(torch.load(path, map_location=map_location))
        except Exception as e:
            print("\033[91mError loading model:", e)
            print("Model will be initialized randomly.\033[0m")
            return
        self.to(DEVICE)
        print(f"Model loaded from {path}")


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

    # Test the MeltpoolPredictors
    net = MeltpoolPredictor(pp_input_dim=168, img_input_dim=(1,128,128), output_dim=1, hidden_dims=[64, 32]).to(DEVICE)
    net.load("meltpool_predictor.pth", map_location=DEVICE)
    pps = pps.to(DEVICE)
    images = images.to(DEVICE)
    prediction = net(pps, images)
    print(prediction)

    # Save the model
    net.save("meltpool_predictor.pth")
