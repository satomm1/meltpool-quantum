import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import pandas as pd

PP_TO_USE_10 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use
PP_TO_USE_7 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'ED']  # Process parameters to use
dt = 0.00001  # Time step between each point in seconds, i.e., 10 microseconds

def save_model(model: nn.Module, path: str):
    torch.save(model.state_dict(), path)
    print(f"Model {model.__class__.__name__} saved to {path}")

def load_model(model: nn.Module, path: str):
    try:
        model.load_state_dict(torch.load(path))
    except Exception as e:
        print("\033[91mError loading model:", e)
        print("Model will be initialized randomly.\033[0m")
        return
    print(f"Model {model.__class__.__name__} loaded from {path}")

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

def compute_all_pp(data):
    """
    Compute all relevant process parameters and the triggered indices

    Args:
        data:  a pd dataframe containing the XYPT data

    Returns:
        data:  a pd dataframe containing the computed process parameters
        triggered_indices:  a list of indices where the laser is triggered
    """
    # Compute the position change
    data['dX'] = data['X'].diff().fillna(0)
    data['dY'] = data['Y'].diff().fillna(0)

    # Compute the velocity components and magnitude at each time step
    data['VX'] = data['dX'] / dt
    data['VY'] = data['dY'] / dt
    data['V'] = np.sqrt(data['VX'] ** 2 + data['VY'] ** 2)

    # Compute the acceleration at each time step
    data['AX'] = data['VX'].diff().fillna(0) / dt
    data['AX'] = data['AX'].clip(lower=-1E6, upper=1E6)  # Clip AX values to [-1E6, 1E6]
    data['AY'] = data['VY'].diff().fillna(0) / dt
    data['AY'] = data['AY'].clip(lower=-1E6, upper=1E6)  # Clip AY values to [-1E6, 1E6]
    data['A'] = np.sqrt(data['AX'] ** 2 + data['AY'] ** 2)
    data['A'] = data['A'].clip(upper=1.5E6)  # Clip A values to [0, 1.5E6]

    # Compute the energy density at each time step (P/V)
    data['ED'] = data['P'] / data['V'].replace(0, np.nan)  # Avoid division by zero
    data['ED'] = data['ED'].fillna(0)  # Replace NaN values with 0
    # Clip ED values to [0, 0.65]
    data['ED'] = data['ED'].clip(upper=0.65)

    # Get the index of the triggered row for this image number
    triggered_indices = data.index[data['T'] > 0].tolist()

    return data, triggered_indices

def get_number_of_qubits(num_pps: int, is_isotropic: bool):
    if is_isotropic:
        print("Using isotropic encoding.")
        num_qubits = num_pps + 1
    else:
        print("Using anisotropic encoding.")
        num_qubits = np.ceil(num_pps / 3) + 1
    print("Number of qubits:", num_qubits)

    return int(num_qubits)

def compute_expectation_value(counts, observable):
    """
    Compute the expectation value of a given observable from measurement counts.

    Args:
        counts: Measurement results as a dictionary
        observable: SparsePauliOp representing the observable
    Returns:
        float: Expectation value of the observable (0 to 1)
    """
    total_shots = sum(counts.values())
    expectation_value = 0.0

    for bitstring, count in counts.items():
        # Convert bitstring to +1/-1 eigenvalue
        eigenvalue = 1
        for qubit_index, pauli in enumerate(observable.paulis[0].to_label()):
            if pauli != 'I':  # Only consider non-identity Paulis
                if bitstring[qubit_index] == '1':
                    eigenvalue *= -1  # Flip sign for '1' measurement
        expectation_value += eigenvalue * (count / total_shots)

    return expectation_value
