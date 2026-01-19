import torch
from typing import Optional, Callable, Union, Tuple
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import pandas as pd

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
                layer_num = int(file.split('_')[6].split('.')[0][
                                    5:])  # assuming filename format 'normalized_T500_3D_Scan_Strategies_fused_layerxxxx.csv'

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


class MeltpoolDataset2(Dataset):
    """
    Pytorch Dataset for meltpool data. Dataset consists of 100x100 meltpool images
    Args:
        meltpool_dir: Directory containing meltpool images (str)
    """
    def __init__(
            self,
            meltpool_dir: str,
            image_transform: Optional[Callable] = None,
    ):
        self.meltpool_dir = meltpool_dir

        if image_transform is not None:
            self.image_transform = image_transform
        else:
            self.image_transform =  transforms.Compose([
                                        transforms.ToTensor(),
                                    ])

        self.length = 0
        self.num_in_layer = dict()

        self.img_dirs = os.listdir(self.meltpool_dir)
        self.layer_nums = []
        for dir in self.img_dirs:
            dir_path = os.path.join(self.meltpool_dir, dir)
            self.length += len(os.listdir(dir_path))
            layer_num = int(dir.split('L')[1])
            self.layer_nums.append(layer_num)
            self.num_in_layer[layer_num] = len(os.listdir(dir_path))

        # sort layer nums
        self.layer_nums = sorted(self.layer_nums)

    def __len__(self) -> int:
        return self.length

    def get_layer_from_index(self, idx: int):
        cumulative = 0
        for layer_num in self.layer_nums:
            layer_size = self.num_in_layer[layer_num]
            if idx < cumulative + layer_size:
                return layer_num, idx - cumulative
            cumulative += layer_size
        raise IndexError("Index out of range")

    def __getitem__(self, idx: int) -> torch.Tensor:
        layer_num, idx = self.get_layer_from_index(idx)

        # Get path (idx starts from 0, images start from 1)
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{idx+1:05d}.png"
        image = Image.open(img_path)
        image = self.image_transform(image)

        return image

    def save_split_indices(self,  split: str, save_path: str):
        """
        Save the indices of the dataset split to a file
        Args
            split: One of 'train', 'val', 'test'
            save_path: Path to save the indices
        """
        for i in range(self.__len__()):
            layer_num, idx = self.get_layer_from_index(i)
            with open(os.path.join(save_path, f"{split}_indices.txt"), 'a') as f:
                f.write(f"{layer_num},{idx}\n")

if __name__ == "__main__":
    meltpool_transforms = transforms.Compose([
        transforms.ToTensor(),
    ])

    # Create the Dataset
    meltpool_data = MeltpoolDataset2(meltpool_dir="../processed_images", image_transform=meltpool_transforms)

    print(meltpool_data[5463])
