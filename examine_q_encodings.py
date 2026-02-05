import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

from utils import compute_all_pp

PP_TO_USE = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use

def plot_encoding(encoding, index):
    """
    Plot the quantum encoding for a given sample index.

    Args:
        encoding: The full set of quantum encodings (2D numpy array)
        index: The index of the sample to plot (int)
    """
    # Plot the encoding
    num_qubits = encoding.shape[1] // 3
    fig, axs = plt.subplots(3, 1, figsize=(10, 8))
    axs[0].bar(range(num_qubits), encoding[index, :num_qubits])
    axs[0].set_title(f"Qubit Z expectations for sample {index}")
    axs[0].set_xlabel("Qubit Index")
    axs[0].set_ylabel("<Z>")
    axs[1].bar(range(num_qubits), encoding[index, num_qubits:2*num_qubits])
    axs[1].set_title(f"Qubit X expectations for sample {index}")
    axs[1].set_xlabel("Qubit Index")
    axs[1].set_ylabel("<X>")
    axs[2].bar(range(num_qubits), encoding[index, 2*num_qubits:3*num_qubits])
    axs[2].set_title(f"Qubit Y expectations for sample {index}")
    axs[2].set_xlabel("Qubit Index")
    axs[2].set_ylabel("<Y>")
    plt.tight_layout()
    plt.show()

def examine_unencoded_data(val_file, val_size, mean_values, std_values):
    prev_layer_num = -1
    with open(val_file, 'r') as f:
        for num_lines_processed, line in enumerate(f):
            layer_num, image_num = map(int, line.strip().split(','))

            if layer_num == 1 or layer_num == 5:
                continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

            if layer_num != prev_layer_num:
                prev_layer_num = layer_num
                print(f"Processing val set - Layer {layer_num}")

                file_path = os.path.join("process_parameters/XYPT_commands",
                                         f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                data, triggered_indexes = compute_all_pp(data)

            idx = triggered_indexes[image_num]

            # Quantumly encode this data row and the previous 49 rows for a total of 50 rows
            row_data = data.iloc[max(0, idx - 49):idx + 1]
            row_data = row_data[PP_TO_USE]

            for param in PP_TO_USE:
                mean = mean_values[param]
                std = std_values[param]
                row_data[param] = 2 * np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

            print(row_data)
            return


if __name__ == "__main__":
    num_pps = len(PP_TO_USE)  # Total number of process parameters to encode
    num_qubits = num_pps + 1

    val_file = "./process_parameters/val_indices_subset.txt"
    val_size = sum(1 for line in open(val_file))

    # Load the validation encodings
    q_encodings = np.memmap("process_parameters/val_data_quantum_subset.mmap",
                            dtype=np.float32, mode='r',
                            shape=(val_size, num_qubits*3))

    with open('process_parameters/pp_mean_std_values.pkl', 'rb') as f:
        pp_mean_std = pd.read_pickle(f)
    mean_vals = pp_mean_std['mean_values']
    std_vals = pp_mean_std['std_values']

    # Plot some example encodings
    # for i in range(5):
    #     index = np.random.randint(0, val_size - 1)
    #     plot_encoding(q_encodings, index)

    examine_unencoded_data(val_file, val_size, mean_vals, std_vals)