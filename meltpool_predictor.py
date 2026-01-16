import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision import transforms

from typing import List, Type

from datasets import MeltpoolDataset
from utils import *

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MeltpoolImagePredictor(nn.Module):
    """
    A Neural Network for predicting the next meltpool image
    Configurable to use either all classical inputs or a hybrid quantum-classical approach.
    """

    def __init__(self, input_size: int, use_quantum: bool = False):
        super().__init__()
        self.input_size = input_size
        self.use_quantum = use_quantum

