import torch
from typing import Optional, Callable
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os

class MeltpoolDataset(Dataset):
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
        for img_dir in self.img_dirs:
            dir_path = os.path.join(self.meltpool_dir, img_dir)
            self.length += len(os.listdir(dir_path))
            layer_num = int(img_dir.split('L')[1])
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


if __name__ == "__main__":
    meltpool_transforms = transforms.Compose([
        transforms.ToTensor(),
    ])

    # Create the Dataset
    meltpool_data = MeltpoolDataset(meltpool_dir="../processed_images",
                                    image_transform=meltpool_transforms)

    print(meltpool_data[5463])
