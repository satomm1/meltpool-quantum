import numpy as np
import pandas as pd
import tqdm

import os
import pickle
import argparse

from utils import PP_TO_USE_10, compute_all_pp
import matplotlib.pyplot as plt


class ProcessClassicalPPs:
    """
    This class takes the process parameters from the raw XYPT data and computes their normalized
    values and stores them in a memmap for later use.

    Normalization is done by setting then mean to 0 and setting standard deviation to 1. Then,
    we apply a tanh function to the normalized data and scale by 2*pi to get values between -2*pi and 2*pi.
    """

    def __init__(self,
                 data_processed_directory="./process_parameters/",
                 xypt_directory="./process_parameters/XYPT_commands/"):
        self.data_processed_directory = data_processed_directory
        if not os.path.exists(self.data_processed_directory):
            os.makedirs(self.data_processed_directory)

        self.xypt_directory = xypt_directory
        self.xypt_files = [f for f in os.listdir(self.xypt_directory) if f.endswith('.csv')]
        self.num_xypt_files = len(self.xypt_files)

        self.train_file = "./process_parameters/train_indices.txt"
        self.val_file = "./process_parameters/val_indices.txt"
        self.test_file = "./process_parameters/test_indices.txt"

        # Size of dataset = number of rows in the files
        self.train_size = sum(1 for _ in open(self.train_file))
        self.val_size = sum(1 for _ in open(self.val_file))
        self.test_size = sum(1 for _ in open(self.test_file))

        print(f"Preparing to create memmaps for train/val/test sets with sizes:")
        user_input = input("Are you sure you want to overwrite existing memmaps? (y/n): ")
        if user_input.lower() != 'y':
            print("Operation cancelled by user.")
            exit(0)
        print("Creating memmaps...")
        self.train_array = self._create_memmap("train", self.train_size * 50)
        self.val_array = self._create_memmap("val", self.val_size * 50)
        self.test_array = self._create_memmap("test", self.test_size * 50)

        self.mean_values = None
        self.std_values = None
        self._load_mean_std_values()

    def _create_memmap(self, dataset, length):
        if dataset == "train":
            filename = os.path.join(self.data_processed_directory, "train_data_normalized.mmap")
        elif dataset == "val":
            filename = os.path.join(self.data_processed_directory, "val_data_normalized.mmap")
        elif dataset == "test":
            filename = os.path.join(self.data_processed_directory, "test_data_normalized.mmap")
        else:
            raise ValueError("Invalid dataset type. Must be 'train', 'val', or 'test'.")

        return np.memmap(filename,
                         dtype='float32',
                         mode='w+',
                         shape=(length, len(PP_TO_USE_10))
                         )

    def _load_mean_std_values(self):
        """
        Loads the mean and std dev for each process parameter across all training files
        If file doesn't exist, computes mean/std and saves for future.

        (Requires the processing from process_pp_files2.py to have already been completed)

        Returns:
            None
        """
        if not os.path.exists(
                os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl')):
            self._compute_mean_std(self.train_size)
        else:
            # Load existing mean and std dev values
            with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'),
                      'rb') as f:
                mean_std_data = pickle.load(f)
                self.mean_values = mean_std_data['mean_values']
                self.std_values = mean_std_data['std_values']

    def _compute_mean_std(self, train_size):
        """
        Compute the mean and standard deviation for each process parameter across all training files.
        Saves results as a pickle file for later use.
        """
        self.mean_values = {param: 0.0 for param in PP_TO_USE_10}
        self.std_values = {param: 0.0 for param in PP_TO_USE_10}

        # We use the results from the already processed classical process parameter files
        mmap_shape = (train_size * 50, len(PP_TO_USE_10))
        mmap_location = os.path.join(self.data_processed_directory, 'train_data.mmap')
        x = np.memmap(mmap_location, dtype=np.float32, mode="r", shape=mmap_shape)

        # Also need to unnormalize the data
        with open(os.path.join(self.data_processed_directory, 'pp_min_max_values.pkl'), 'rb') as f:
            pp_min_max = pd.read_pickle(f)
        max_vals = pp_min_max['max_values']
        min_vals = pp_min_max['min_values']

        # Compute mean and std dev of unnormalized data
        for i, param in enumerate(PP_TO_USE_10):
            unnormalized_data = x[:, i] * (max_vals[param] - min_vals[param]) + min_vals[param]
            self.mean_values[param] = np.mean(unnormalized_data)
            self.std_values[param] = np.std(unnormalized_data)

        # Save the mean and std dev values to a file for later use (pickle)
        with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'), 'wb') as f:
            pickle.dump({'mean_values': self.mean_values, 'std_values': self.std_values}, f)

    def compute_and_store_pps(self, set_to_encode=None):
        status_file = os.path.join(self.data_processed_directory,
                                   f'encoding_status_classical.pkl')
        if os.path.exists(status_file):
            with open(status_file, 'rb') as f:
                status_data = pickle.load(f)
        else:
            status_data = {
                'train_lines_processed': 0,
                'val_lines_processed': 0,
                'test_lines_processed': 0,
                'train_current_index': 0,
                'val_current_index': 0,
                'test_current_index': 0
            }
            # save the initial status data to disk
            with open(status_file, 'wb') as f:
                pickle.dump(status_data, f)

        if set_to_encode is None:
            set_to_encode = ['train', 'val', 'test']

        for dataset in set_to_encode:
            if dataset not in ['train', 'val', 'test']:
                raise ValueError("Invalid dataset type. Must be 'train', 'val', or 'test'.")
            self._process_set(dataset, status_data[f'{dataset}_lines_processed'],
                              status_data[f'{dataset}_current_index'], status_data, status_file)

        print("Processing Complete!")
        print("\n\nFind the processed data in: ", self.data_processed_directory)

    def _process_set(self, dataset, num_already_processed, current_index, status_data, status_file):
        if dataset not in ['train', 'val', 'test']:
            raise ValueError("Invalid dataset specified. Choose from 'train', 'val', or 'test'.")
        file_to_process, size_to_process = self._get_file_and_size(dataset)

        prev_layer_num = None
        data = None
        triggered_indexes = None
        with open(file_to_process, 'r') as f:
            for num_lines_processed, line in enumerate(
                    tqdm.tqdm(f, total=size_to_process, desc=f"Processing {dataset} set",
                              unit="line"),
                    start=1):

                if num_lines_processed <= num_already_processed:
                    continue  # Skip already processed lines

                layer_num, image_num = map(int, line.strip().split(','))
                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"\r\nProcessing {dataset} set - Layer {layer_num}")

                    file_path = os.path.join(self.xypt_directory,
                                             f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                    data, triggered_indexes = compute_all_pp(data)

                idx = triggered_indexes[image_num]
                row_data = self._extract_row_data(data, idx)

                self._insert_into_array(dataset, current_index, row_data.shape[0], row_data)
                current_index += row_data.shape[0]

                if num_lines_processed % 100 == 0:  # Save status every 100 lines
                    status_data[f'{dataset}_lines_processed'] = num_lines_processed
                    status_data[f'{dataset}_current_index'] = current_index
                    self._save_status_and_array(dataset, status_data, status_file)

        # Final save of status after processing the entire set
        status_data[f'{dataset}_lines_processed'] = size_to_process
        status_data[f'{dataset}_current_index'] = current_index
        self._save_status_and_array(dataset, status_data, status_file)

    def _get_file_and_size(self, dataset: str) -> tuple:
        """

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset to get file and size for (str)

        Returns:
            file_to_process: the file containing the indices for this dataset (str)
            set_size: the number of lines in this dataset file (int)
        """
        if dataset == 'train':
            file_to_process = self.train_file
            set_size = self.train_size
        elif dataset == 'val':
            file_to_process = self.val_file
            set_size = self.val_size
        else:  # test
            file_to_process = self.test_file
            set_size = self.test_size
        return file_to_process, set_size

    def _extract_row_data(self, data, idx):
        """
        Extract the row data from the data structure at the given index.

        Args:
            data: data structure containing the data (pd df)
            idx: Index of the row to extract (int)
        Returns:
            Extracted row data (np.ndarray)
        """
        # Quantumly encode this data row and the previous 49 rows for a total of 50 rows
        row_data = data.iloc[max(0, idx - 49):idx + 1]
        row_data = row_data[PP_TO_USE_10]

        # Normalize the data so can be used for quantum rotations
        for param in PP_TO_USE_10:
            mean = self.mean_values[param]
            std = self.std_values[param]
            row_data[param] = 2 * np.pi * np.tanh(
                (row_data[param] - mean) / std / 3)  # 3-sigma normalization

        # Change to numpy array for easier indexing later
        row_data = row_data.values
        return row_data

    def _insert_into_array(self, dataset, current_index, num_rows, row_data):
        """
        Insert the given row data into the specified array at the current index.

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset to insert into (str)
            current_index: The current index in the array where the data should be inserted (int)
            num_rows: The number of rows of data to insert (int)
            row_data: The row data to insert (np.ndarray)
        """
        if dataset == 'train':
            array = self.train_array
        elif dataset == 'val':
            array = self.val_array
        else:  # test
            array = self.test_array
        array[current_index:current_index + row_data.shape[0], :] = row_data

    def _save_status_and_array(self, dataset, status_data, status_file):
        """
        Save the current processing status and the current state of the array/memmap to disk.

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset's status and array to save (str)
            status_data: dictionary containing the current processing status to save (dict)
            status_file: file name where the status_data will be saved (str)
        """
        # Get updated version of status_file in case other sets are being processed concurrently
        with open(status_file, 'rb') as f:
            existing_status_data = pickle.load(f)
        # Only update the other set's data, not the current set's data
        other_sets = {'train', 'val', 'test'}.difference([dataset])
        for other_set in other_sets:
            status_data[f'{other_set}_lines_processed'] = existing_status_data.get(
                f'{other_set}_lines_processed', 0)
            status_data[f'{other_set}_current_index'] = existing_status_data.get(
                f'{other_set}_current_index', 0)

        # Write the updated status_data back to disk
        with open(status_file, 'wb') as status_f:
            pickle.dump(status_data, status_f)

        # Save the current state of the array/memmap as well
        if dataset == 'train':
            self.train_array.flush()
        elif dataset == 'val':
            self.val_array.flush()
        else:  # test
            self.test_array.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute and store classical process parameters in memmaps.")
    parser.add_argument('--set', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--xypt_eil', action='store_true',
                        help='Whether to use xypt directory on eil machine (default: False)')
    args = parser.parse_args()

    if args.xypt_eil:
        xypt_directory = "../85196AB9232E7202E053245706813DFA2044/Build Command Data/XYPT Commands/"
    else:
        xypt_directory = "./process_parameters/XYPT_commands/"

    processor = ProcessClassicalPPs(xypt_directory=xypt_directory)
    processor.compute_and_store_pps(set_to_encode=args.set)
