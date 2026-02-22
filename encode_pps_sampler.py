import numpy as np
import pandas as pd
import tqdm

import os
import pickle
import argparse

from encoder import SimulatorSamplerProcessParameterEncoder
from utils import get_number_of_qubits, PP_TO_USE_7, PP_TO_USE_10, compute_all_pp


class SamplerEncodePP:
    """
    This class is used to encode the process parameters into quantum circuits. Depending on the
    settings, desired encoding type, etc., handles the loading of the data, normalization,
    encoding, and saving of the encoded data for later use in the machine learning pipeline.

    This encoder is specifically for using the Sampler Primitive to encode the process parameters.
    The encoder saves the resulting counts of different measurement states, this allows the
    expectation value to be computed later on based on differing number of shots.
    """

    def __init__(self, num_pps, isotropic=True, merge=False, num_blocks=1, alpha=1.0, seed=42,
                 resume=True, subset_percent=0.2, add_more=False,
                 data_processed_directory="./process_parameters/",
                 xypt_directory="./process_parameters/XYPT_commands/",
                 num_shots=4096,
                 chunk_id=None, total_chunks=None):
        np.random.seed(seed)

        self.isotropic = isotropic
        self.merge = merge
        self.num_blocks = num_blocks
        self.resume = resume
        self.num_shots = num_shots

        # Parallelization parameters
        self.chunk_id = chunk_id  # Which chunk this machine is processing (0-indexed)
        self.total_chunks = total_chunks  # Total number of chunks to split data into
        self.is_parallel = (chunk_id is not None) and (total_chunks is not None)

        if self.is_parallel:
            if chunk_id >= total_chunks or chunk_id < 0:
                raise ValueError(f"chunk_id must be between 0 and {total_chunks - 1}")
            print(f"Running in PARALLEL mode: Processing chunk {chunk_id + 1}/{total_chunks}")

        # Get minimum datatype needed to store the counts based on number of shots:
        if self.num_shots <= 255:
            self.count_dtype = np.uint8
        elif self.num_shots <= 65535:
            self.count_dtype = np.uint16
        elif self.num_shots <= 4294967295:
            self.count_dtype = np.uint32
        else:
            raise ValueError("num_shots is too large to be stored in a uint32.")
        print(f"Using {self.count_dtype} to store counts for {self.num_shots} shots.")

        self.array_name = (f"subset{'iso' if isotropic else ''}{num_pps}"
                           f"{'_50' if merge else ''}_sampled")

        # Add chunk suffix if running in parallel mode
        if self.is_parallel:
            self.array_name += f"_chunk{chunk_id}of{total_chunks}"

        self.num_pps = num_pps
        if self.num_pps == 7:
            self.pps_to_use = PP_TO_USE_7
        elif self.num_pps == 10:
            self.pps_to_use = PP_TO_USE_10
        else:
            raise ValueError("num_pps must be either 7 or 10.")

        if self.merge:
            self.num_pps *= 50  # Since merging 50 rows of data into one

        self.data_processed_directory = data_processed_directory
        if not os.path.exists(self.data_processed_directory):
            os.makedirs(self.data_processed_directory)

        self.xypt_directory = xypt_directory
        self.xypt_files = [f for f in os.listdir(self.xypt_directory) if f.endswith('.csv')]
        self.num_xypt_files = len(self.xypt_files)

        self.num_qubits = get_number_of_qubits(self.num_pps, isotropic)
        print(f"Encodings for {self.array_name} uses {self.num_qubits} qubits.")

        if self.num_qubits > 20:
            raise ValueError("This is too many qubits! Trying to save > 2^20 counts per data "
                             "point is not feasible.")

        # Number of possible measurement outcomes (states)
        self.state_size = int(2 ** self.num_qubits)

        # Encoder that uses Sampler Primitive
        self.encoder = SimulatorSamplerProcessParameterEncoder(
            num_qubits=self.num_qubits,
            num_pps=self.num_pps,
            alpha=alpha,
            num_blocks=num_blocks,
            isotropic=isotropic,
            merge=merge,
            processed_data_directory=data_processed_directory
        )

        # The files specifying train/val/test splits
        # Each row contains: layer_number, image_number
        self.full_train_file = os.path.join(self.data_processed_directory, "train_indices.txt")
        self.full_val_file = os.path.join(self.data_processed_directory, "val_indices.txt")
        self.full_test_file = os.path.join(self.data_processed_directory, "test_indices.txt")

        # Subset files for training on a smaller dataset
        base_name = f"subset{'iso' if isotropic else ''}{num_pps}{'_50' if merge else ''}_sampled"
        self.train_file = os.path.join(self.data_processed_directory,
                                       f"train_indices_{base_name}.txt")
        self.val_file = os.path.join(self.data_processed_directory, f"val_indices_{base_name}.txt")
        self.test_file = os.path.join(self.data_processed_directory,
                                      f"test_indices_{base_name}.txt")

        if subset_percent > 1.0 or subset_percent <= 0.0:
            raise ValueError("subset_percent must be a float between 0 and 1.")

        # Only create subsets if not in parallel mode or if chunk_id == 0
        if not self.is_parallel or chunk_id == 0:
            self._get_subsets_of_data(percent=subset_percent, add_more=add_more)

        # Size of dataset = number of rows in the files
        self.train_size = sum(1 for _ in open(self.train_file))
        self.val_size = sum(1 for _ in open(self.val_file))
        self.test_size = sum(1 for _ in open(self.test_file))

        # Calculate chunk-specific sizes and offsets
        if self.is_parallel:
            self.train_chunk_start, self.train_chunk_end = self._get_chunk_range(self.train_size)
            self.val_chunk_start, self.val_chunk_end = self._get_chunk_range(self.val_size)
            self.test_chunk_start, self.test_chunk_end = self._get_chunk_range(self.test_size)

            self.train_chunk_size = self.train_chunk_end - self.train_chunk_start
            self.val_chunk_size = self.val_chunk_end - self.val_chunk_start
            self.test_chunk_size = self.test_chunk_end - self.test_chunk_start

            print(f"This chunk will process:")
            print(
                f"  Train: lines {self.train_chunk_start}-{self.train_chunk_end} ({self.train_chunk_size} lines)")
            print(
                f"  Val: lines {self.val_chunk_start}-{self.val_chunk_end} ({self.val_chunk_size} lines)")
            print(
                f"  Test: lines {self.test_chunk_start}-{self.test_chunk_end} ({self.test_chunk_size} lines)")

        if self.merge:
            dataset_multiple = 1  # Merge all data points into single encoding
        else:
            dataset_multiple = 50  # Each data point consists of 50 rows

        # Create or load the numpy arrays or memmaps where encoded data will be stored
        self.train_array = None
        self.val_array = None
        self.test_array = None
        self._create_load_datafiles(dataset_multiple)

        # Get mean/std values for the process parameters
        self.mean_values = None
        self.std_values = None
        self._load_mean_std_values()

    def _get_chunk_range(self, total_size):
        """
        Calculate the start and end indices for this chunk.

        Args:
            total_size: Total number of items to split

        Returns:
            (start_idx, end_idx) tuple for this chunk
        """
        chunk_size = total_size // self.total_chunks
        remainder = total_size % self.total_chunks

        # Distribute remainder across first chunks
        if self.chunk_id < remainder:
            start = self.chunk_id * (chunk_size + 1)
            end = start + chunk_size + 1
        else:
            start = self.chunk_id * chunk_size + remainder
            end = start + chunk_size

        return start, end

    def _get_subsets_of_data(self, percent=0.2, add_more=False):
        """
        Since time to encode will be long for this dataset, use a smaller subset for testing.

        Args:
            percent: Percentage of data to use for subset (float)
            add_more: If True, will add more data to existing subset files (bool)
        Returns:
            None
        """
        original_train_size = sum(1 for _ in open(self.full_train_file))
        original_val_size = sum(1 for _ in open(self.full_val_file))
        original_test_size = sum(1 for _ in open(self.full_test_file))

        subset_train_size = int(original_train_size * percent)
        subset_val_size = int(original_val_size * percent)
        subset_test_size = int(original_test_size * percent)

        if add_more:
            # Read existing subset files to determine how many lines are already present
            existing_train_size = sum(1 for _ in open(self.train_file))
            existing_val_size = sum(1 for _ in open(self.val_file))
            existing_test_size = sum(1 for _ in open(self.test_file))

            if subset_train_size < existing_train_size or subset_val_size < existing_val_size or subset_test_size < existing_test_size:
                raise ValueError("Subset size to add is smaller than existing subset size.")

            new_train_size = subset_train_size - existing_train_size
            new_val_size = subset_val_size - existing_val_size
            new_test_size = subset_test_size - existing_test_size

            # Generate additional lines for each subset that are not already present
            self._add_additional_lines(self.train_file, self.full_train_file, new_train_size)
            self._add_additional_lines(self.val_file, self.full_val_file, new_val_size)
            self._add_additional_lines(self.test_file, self.full_test_file, new_test_size)
        else:
            # For reproducibility
            np.random.seed(14651)

            # Create subset train file
            # Randomly select subset_train_size lines from full_train_file
            self._add_subset_lines(self.train_file, self.full_train_file, subset_train_size)
            self._add_subset_lines(self.val_file, self.full_val_file, subset_val_size)
            self._add_subset_lines(self.test_file, self.full_test_file, subset_test_size)

    @staticmethod
    def _add_subset_lines(subset_file, full_file, subset_size):
        with open(full_file, 'r') as f:
            lines = f.readlines()
        selected_lines = np.random.choice(lines, size=subset_size, replace=False)
        selected_lines = sorted(selected_lines, key=lambda x: (int(x.split(',')[0]), int(
            x.split(',')[1])))  # Sort the lines

        # Remove layer 1 lines since they don't have PP data and layer 5 lines since they don't have meltpool images, so not useful for our purposes
        selected_lines = [line for line in selected_lines if
                          not line.startswith('1,') and not line.startswith('5,')]

        with open(subset_file, 'w') as f:
            f.writelines(selected_lines)

    @staticmethod
    def _add_additional_lines(subset_file, full_file, additional_size):
        with open(full_file, 'r') as f:
            lines = f.readlines()
        already_selected = set()
        with open(subset_file, 'r') as f:
            for line in f:
                already_selected.add(line.strip())
        available_lines = [line for line in lines if line.strip() not in already_selected]
        # remove layer 1 lines as an option
        available_lines = [line for line in available_lines if not line.startswith('1,')]
        if additional_size > len(available_lines):
            additional_size = len(available_lines)  # Can't add more than available
        new_selected_lines = np.random.choice(available_lines, size=additional_size, replace=False)
        new_selected_lines = sorted(new_selected_lines, key=lambda x: (int(x.split(',')[0]), int(
            x.split(',')[1])))  # Sort the lines
        with open(subset_file, 'a') as f:
            f.writelines(new_selected_lines)

    def _create_load_datafiles(self, dataset_multiple):
        """
        Depending on the settings (merge, resume), creates or loads the appropriate numpy arrays or memmaps
        where the encoded data will be stored.

        Args:
            dataset_multiple: How many rows of data the final encoding should be
                                (e.g., 50 if not merging, 1 if merging)

        Returns:
            None
        """
        if self.merge:
            train_file = os.path.join(self.data_processed_directory,
                                      f'train_data_quantum_{self.array_name}.npy')
            val_file = os.path.join(self.data_processed_directory,
                                    f'val_data_quantum_{self.array_name}.npy')
            test_file = os.path.join(self.data_processed_directory,
                                     f'test_data_quantum_{self.array_name}.npy')
        else:
            train_file = os.path.join(self.data_processed_directory,
                                      f'train_data_quantum_{self.array_name}.mmap')
            val_file = os.path.join(self.data_processed_directory,
                                    f'val_data_quantum_{self.array_name}.mmap')
            test_file = os.path.join(self.data_processed_directory,
                                     f'test_data_quantum_{self.array_name}.mmap')

        # Determine sizes for arrays
        if self.is_parallel:
            train_size = self.train_chunk_size
            val_size = self.val_chunk_size
            test_size = self.test_chunk_size
        else:
            train_size = self.train_size
            val_size = self.val_size
            test_size = self.test_size

        if self.resume:
            if self.merge:
                # Can use npy file since smaller
                self.train_array = self._load_npy_array(train_file, train_size,
                                                        dataset_multiple)
                self.val_array = self._load_npy_array(val_file, val_size, dataset_multiple)
                self.test_array = self._load_npy_array(test_file, test_size, dataset_multiple)
            else:  # files are big so use memmaps
                mode = 'r+'  # Resume existing memmaps
                self.train_array = self._load_memmap(train_file, train_size, dataset_multiple,
                                                     mode)
                self.val_array = self._load_memmap(val_file, val_size, dataset_multiple, mode)
                self.test_array = self._load_memmap(test_file, test_size, dataset_multiple,
                                                    mode)
        else:  # Start from scratch
            # Ensure user wants to do this because the following will overwrite existing memmaps
            print(
                f"Preparing to create new arrays for train/val/test sets with name: {self.array_name}")
            user_input = input(
                "Are you sure you want to overwrite existing arrays/memmaps? (y/n): ")
            if user_input.lower() != 'y':
                print("Operation cancelled by user.")
                exit(0)
            print("Creating new arrays/memmaps...")

            if self.merge:  # Initialize zero arrays and save as npy files since smaller
                self.train_array = np.zeros((int(train_size * dataset_multiple),
                                             3, self.state_size),
                                            dtype=self.count_dtype)
                self.val_array = np.zeros((int(val_size * dataset_multiple),
                                           3, self.state_size),
                                          dtype=self.count_dtype)
                self.test_array = np.zeros((int(test_size * dataset_multiple),
                                            3, self.state_size),
                                           dtype=self.count_dtype)
                # Save the arrays to npy files
                np.save(train_file, self.train_array)
                np.save(val_file, self.val_array)
                np.save(test_file, self.test_array)
            else:  # File is big so use memmaps
                # Create memmaps for quantum train/val/test datasets
                self.train_array = np.memmap(filename=train_file,
                                             dtype=self.count_dtype,
                                             mode="w+",
                                             shape=(int(train_size * dataset_multiple),
                                                    3, self.state_size))
                self.val_array = np.memmap(filename=val_file,
                                           mode="w+",
                                           dtype=self.count_dtype,
                                           shape=(int(val_size * dataset_multiple),
                                                  3, self.state_size))
                self.test_array = np.memmap(filename=test_file,
                                            mode="w+",
                                            dtype=self.count_dtype,
                                            shape=(int(test_size * dataset_multiple),
                                                   3, self.state_size))

    def _load_npy_array(self, name, size, dataset_multiple):
        """
        Loads the specified numpy array from file.

        Args:
            name: File name of the array to load (str)
            size: The expected number of rows in the array (int)
            dataset_multiple: How many rows of data the final encoding should be (e.g., 50 if not merging,
                                1 if merging)

        Returns:
            The loaded numpy array, with additional rows added if needed to allow for the increased dataset
            size (np.ndarray)
        """
        num_rows = int(size * dataset_multiple)
        try:
            array = np.load(name)
            if array.shape[0] != num_rows:
                # We need to add more rows to allow for the increased dataset size
                additional_rows = np.zeros((num_rows - array.shape[0], 3, self.state_size),
                                           dtype=self.count_dtype)
                array = np.vstack((array, additional_rows))
        except FileNotFoundError:
            array = np.zeros((num_rows, 3, self.state_size), dtype=self.count_dtype)
            np.save(name, array)
        return array

    def _load_memmap(self, name, size, dataset_multiple, mode):
        """
        Loads the specified memmap from file.

        Args:
            name: File name of the memmap to load (str)
            size: The expected number of rows in the memmap (int)
            dataset_multiple: How many rows of data the final encoding should be (e.g., 50 if not merging,
                                1 if merging)
            mode: The mode to open the memmap in (e.g., 'r+' for read/write, 'w+' for create new) (str)

        Returns:
            The loaded memmap, with additional rows added if needed to allow for the increased dataset size (np.memmap)
        """
        try:
            mmap = np.memmap(
                filename=name,
                mode=mode,
                dtype=self.count_dtype,
                shape=(int(size * dataset_multiple), 3, self.state_size))
        except:
            raise FileNotFoundError("Memmap file not found. Cannot resume.")
        return mmap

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
            # Only compute if not in parallel mode or if chunk_id == 0
            if not self.is_parallel or self.chunk_id == 0:
                full_train_size = sum(1 for _ in open(self.full_train_file))
                self._compute_mean_std(full_train_size)
            else:
                raise FileNotFoundError(
                    "Mean/std file not found. Run with chunk_id=0 first to compute it.")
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
        self.mean_values = {param: 0.0 for param in self.pps_to_use}
        self.std_values = {param: 0.0 for param in self.pps_to_use}

        # We use the results from the already processed classical process parameter files
        mmap_shape = (train_size * 50, len(self.pps_to_use))
        mmap_location = os.path.join(self.data_processed_directory, 'train_data.mmap')
        x = np.memmap(mmap_location, dtype=np.float32, mode="r", shape=mmap_shape)

        # Also need to unnormalize the data
        with open(os.path.join(self.data_processed_directory, 'pp_min_max_values.pkl'), 'rb') as f:
            pp_min_max = pd.read_pickle(f)
        max_vals = pp_min_max['max_values']
        min_vals = pp_min_max['min_values']

        # Compute mean and std dev of unnormalized data
        for i, param in enumerate(self.pps_to_use):
            unnormalized_data = x[:, i] * (max_vals[param] - min_vals[param]) + min_vals[param]
            self.mean_values[param] = np.mean(unnormalized_data)
            self.std_values[param] = np.std(unnormalized_data)

        # Save the mean and std dev values to a file for later use (pickle)
        with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'), 'wb') as f:
            pickle.dump({'mean_values': self.mean_values, 'std_values': self.std_values}, f)

    def encode_pps(self, set_to_encode=None):
        """
        Encode the given process parameter values into the quantum circuit and run it to get expectation values.

        Returns:
            None
        """
        # Keep track of how far we have processed, that way if we need to resume we don't have
        # to start from scratch
        # First check if we have saved the status already
        status_file = os.path.join(self.data_processed_directory,
                                   f'encoding_status_{self.array_name}.pkl')
        if os.path.exists(status_file) and self.resume:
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
            with open(status_file, 'wb') as f:
                pickle.dump(status_data, f)

        if set_to_encode is None:
            set_to_encode = ['train', 'val', 'test']

        for dataset in set_to_encode:
            if dataset not in ['train', 'val', 'test']:
                raise ValueError(
                    "Invalid dataset specified. Choose from 'train', 'val', or 'test'.")
            self._process_set(dataset, status_data[f'{dataset}_lines_processed'],
                              status_data[f'{dataset}_current_index'], status_data, status_file)

        print("Processing complete.")
        print("\n\nFind the processed data in:", self.data_processed_directory)

    def _process_set(self, dataset: str, num_already_processed: int, current_index: int,
                     status_data: dict, status_file: str):
        """
        Process the specified dataset (train, val, or test) by encoding the process parameters
        into the quantum circuit and storing the results in the corresponding numpy array/memmap.

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset to process (str)
            num_already_processed: number of lines already processed in this set (int)
            current_index: the current index in the numpy array/memmap where results should be stored (int)
            status_data: dictionary to keep track of processing status, which will be updated and saved
                            periodically to allow for resuming (dict)
            status_file: file name where the status_data will be saved (str)

        Returns:
            None
        """
        if dataset not in ['train', 'val', 'test']:
            raise ValueError("Invalid dataset specified. Choose from 'train', 'val', or 'test'.")
        file_to_process, size_to_process = self._get_file_and_size(dataset)

        # Get chunk range if in parallel mode
        if self.is_parallel:
            if dataset == 'train':
                chunk_start, chunk_end = self.train_chunk_start, self.train_chunk_end
            elif dataset == 'val':
                chunk_start, chunk_end = self.val_chunk_start, self.val_chunk_end
            else:  # test
                chunk_start, chunk_end = self.test_chunk_start, self.test_chunk_end
        else:
            chunk_start, chunk_end = 0, size_to_process

        prev_layer_num = None
        data = None
        triggered_indexes = None

        with open(file_to_process, 'r') as f:
            all_lines = f.readlines()

        # Process only the lines for this chunk
        lines_to_process = all_lines[chunk_start:chunk_end]

        for line_idx, line in enumerate(
                tqdm.tqdm(lines_to_process,
                          desc=f"Processing {dataset} set (chunk {self.chunk_id + 1}/{self.total_chunks} if parallel)" if self.is_parallel else f"Processing {dataset} set",
                          unit="line")):

            # Adjust for already processed lines
            if line_idx < num_already_processed:
                continue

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

            # Encode each row in the quantum circuit and store the results in the memmap
            quantum_row_data = np.zeros((row_data.shape[0], 3, self.state_size),
                                        dtype=self.count_dtype)
            for i, row in enumerate(row_data):
                # Use a small lookback to find identical previous rows and reuse their quantum result
                max_lookback = 40
                found = False
                for offset in range(1, max_lookback + 1):
                    prev_idx = i - offset
                    if prev_idx < 0:
                        break
                    if np.array_equal(row, row_data[prev_idx]):
                        quantum_row_data[i] = quantum_row_data[prev_idx]
                        found = True
                        break
                if found:
                    continue

                pp_values = row.tolist()
                result = self.encoder.run_circuit(pp_values, shots=self.num_shots)
                x_counts = result[0]['x_counts']
                y_counts = result[0]['y_counts']
                z_counts = result[0]['z_counts']
                quantum_row_data = self._dict_to_array(quantum_row_data, i, x_counts,
                                                       y_counts, z_counts)
            self._insert_into_array(dataset, current_index, row_data.shape[0], quantum_row_data)
            current_index += row_data.shape[0]

            if (line_idx + 1) % 100 == 0:  # Save status every 100 lines
                status_data[f'{dataset}_lines_processed'] = line_idx + 1
                status_data[f'{dataset}_current_index'] = current_index
                self._save_status_and_array(dataset, status_data, status_file)

        # Final save of status after processing the entire set
        status_data[f'{dataset}_lines_processed'] = size_to_process
        status_data[f'{dataset}_current_index'] = current_index
        self._save_status_and_array(dataset, status_data, status_file)

    def _get_file_and_size(self, set: str) -> tuple:
        """

        Args:
            set: ['train', 'val', or 'test'] specifying which dataset to get file and size for (str)

        Returns:
            file_to_process: the file containing the indices for this dataset (str)
            set_size: the number of lines in this dataset file (int)
        """
        if set == 'train':
            file_to_process = self.train_file
            set_size = self.train_size if not self.is_parallel else self.train_chunk_size
        elif set == 'val':
            file_to_process = self.val_file
            set_size = self.val_size if not self.is_parallel else self.val_chunk_size
        else:  # test
            file_to_process = self.test_file
            set_size = self.test_size if not self.is_parallel else self.test_chunk_size
        return file_to_process, set_size

    def _insert_into_array(self, dataset, current_index, num_rows, row_data):
        if dataset == 'train':
            array = self.train_array
        elif dataset == 'val':
            array = self.val_array
        else:  # test
            array = self.test_array
        array[current_index:current_index + num_rows, :, :] = row_data

    def _dict_to_array(self, quantum_row_array, current_index, x_counts, y_counts, z_counts):
        """
        Insert the given row data into the specified array at the current index.

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset to insert into (str)
            current_index: The current index in the array where the data should be inserted (int)
            num_rows: The number of rows of data to insert (int)
            row_data: The row data to insert (np.ndarray)
        """
        for binary_key, count in x_counts.items():
            state_index = int(binary_key, 2)
            quantum_row_array[current_index][0][state_index] = count
        for binary_key, count in y_counts.items():
            state_index = int(binary_key, 2)
            quantum_row_array[current_index][1][state_index] = count
        for binary_key, count in z_counts.items():
            state_index = int(binary_key, 2)
            quantum_row_array[current_index][2][state_index] = count
        return quantum_row_array

    def _save_status_and_array(self, dataset, status_data, status_file):
        """
        Save the current processing status and the current state of the array/memmap to disk.

        Args:
            dataset: ['train', 'val', or 'test'] specifying which dataset's status and array to save (str)
            status_data: dictionary containing the current processing status to save (dict)
            status_file: file name where the status_data will be saved (str)
        """
        # In parallel mode, we don't need to worry about other sets being processed concurrently
        # since each chunk is independent
        if not self.is_parallel:
            # Get updated version of status_file in case other sets are being processed concurrently
            if os.path.exists(status_file):
                with open(status_file, 'rb') as f:
                    existing_status_data = pickle.load(f)
                # Only update the other set's data, not the current set's data
                other_sets = {'train', 'val', 'test'}.difference([dataset])
                for other_set in other_sets:
                    status_data[f'{other_set}_lines_processed'] = existing_status_data.get(
                        f'{other_set}_lines_processed', 0)
                    status_data[f'{other_set}_current_index'] = existing_status_data.get(
                        f'{other_set}_current_index', 0)

        with open(status_file, 'wb') as f:
            pickle.dump(status_data, f)

        # Save the current state of the array/memmap as well
        if self.merge:
            file_name = os.path.join(self.data_processed_directory,
                                     f'{dataset}_data_quantum_{self.array_name}.npy')
            if dataset == 'train':
                np.save(file_name, self.train_array)
            elif dataset == 'val':
                np.save(file_name, self.val_array)
            else:  # test
                np.save(file_name, self.test_array)
        else:  # For memmaps, we can just flush to save the current state to disk
            if dataset == 'train':
                self.train_array.flush()
            elif dataset == 'val':
                self.val_array.flush()
            else:  # test
                self.test_array.flush()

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
        row_data = row_data[self.pps_to_use]

        # Normalize the data so can be used for quantum rotations
        for param in self.pps_to_use:
            mean = self.mean_values[param]
            std = self.std_values[param]
            row_data[param] = 2 * np.pi * np.tanh(
                (row_data[param] - mean) / std / 3)  # 3-sigma normalization

        if self.merge:
            # Merge all 50 rows into a single encoding by flattening the data
            # We keep the same data next to each other (i.e. first all P values, then all dX values, etc.)
            row_data = row_data.values.flatten(order='F').reshape(1, -1)
        else:
            # Change to numpy array for easier indexing later
            row_data = row_data.values
        return row_data

    def create_subset_index_map(self):
        """
        Creates a map from the subset indices in the encoded files to the latent vector indices
        from the full dataset. Important so that we can match quantum encoded inputs to the
        latent vector (ground truth) outputs

        Returns:
            None
        """
        self._save_subset_index_map_for_set('train')
        self._save_subset_index_map_for_set('val', )
        self._save_subset_index_map_for_set('test')

    def _save_subset_index_map_for_set(self, dataset: str):
        """
        Get the index map for the desired data set
        Args:
            dataset: ['train', 'val', 'test']

        Returns:
            subset_map
        """
        map_list = []

        # Read the subset indices first
        if dataset == 'train':
            file = self.train_file
        elif dataset == 'val':
            file = self.val_file
        elif dataset == 'test':
            file = self.test_file
        else:
            raise ValueError("Set must be train/val/test.")

        with open(file, 'r') as f_subset:
            subset_lines = f_subset.readlines()

        # Get chunk range if in parallel mode
        if self.is_parallel:
            if dataset == 'train':
                chunk_start, chunk_end = self.train_chunk_start, self.train_chunk_end
            elif dataset == 'val':
                chunk_start, chunk_end = self.val_chunk_start, self.val_chunk_end
            else:  # test
                chunk_start, chunk_end = self.test_chunk_start, self.test_chunk_end
            subset_lines = subset_lines[chunk_start:chunk_end]

        full_map_file = os.path.join(self.data_processed_directory, f"{dataset}_data_index_map.pkl")
        with open(full_map_file, 'rb') as f_full:
            full_map = pickle.load(f_full)

        counts = 0
        prev_layer_num = 0
        for subset_line in subset_lines:
            subset_line = subset_line.strip()
            layer_num = int(subset_line.split(',')[0])
            img_num = int(subset_line.split(',')[1])
            if layer_num == 1 or layer_num == 5:
                continue  # Skip layer 1 and 5 since no PP data or meltpool images
            if layer_num < prev_layer_num:
                counts = 0  # Reset counts when we move to a new layer
            prev_layer_num = layer_num
            # Now check the full map for this layer_num and img_num
            # Each line of full map is a tuple (layer_num, img_num, full_index)
            while counts < len(full_map):
                full_entry = full_map[counts]
                if full_entry[0] == layer_num and full_entry[1] == img_num:
                    map_list.append(counts)
                    counts += 1
                    break
                counts += 1

        # Save the map of the subset (with chunk suffix if in parallel mode)
        subset_map_file = os.path.join(self.data_processed_directory,
                                       f"{dataset}_data_index_map_{self.array_name}.pkl")
        with open(subset_map_file, 'wb') as f:
            pickle.dump(map_list, f)
        print(f"{dataset} index map subset created.")


def merge_chunks(num_pps, isotropic=True, merge=False, total_chunks=None,
                 data_processed_directory="./process_parameters/"):
    """
    Merge the encoded chunks from different machines into a single file.

    Args:
        num_pps: Number of process parameters (7 or 10)
        isotropic: Whether isotropic encoding was used
        merge: Whether 50 rows were merged into one encoding
        total_chunks: Total number of chunks that were created
        data_processed_directory: Directory where processed data is stored

    Returns:
        None
    """
    if total_chunks is None:
        raise ValueError("Must specify total_chunks to merge")

    print(f"Merging {total_chunks} chunks...")

    # Determine count dtype based on typical num_shots (assuming 4096)
    count_dtype = np.uint16

    # Base name without chunk suffix
    base_array_name = f"subset{'iso' if isotropic else ''}{num_pps}{'_50' if merge else ''}_sampled"

    # Determine state size
    num_pps_actual = num_pps * 50 if merge else num_pps
    num_qubits = get_number_of_qubits(num_pps, isotropic)
    state_size = int(2 ** num_qubits)

    dataset_multiple = 1 if merge else 50

    for dataset in ['train', 'val', 'test']:
        print(f"\nMerging {dataset} set...")

        # Read the full subset file to get total size
        subset_file = os.path.join(data_processed_directory,
                                   f"{dataset}_indices_{base_array_name}.txt")
        total_size = sum(1 for _ in open(subset_file))

        # Create merged output file
        if merge:
            merged_file = os.path.join(data_processed_directory,
                                       f'{dataset}_data_quantum_{base_array_name}.npy')
            merged_array = np.zeros((int(total_size * dataset_multiple), 3, state_size),
                                    dtype=count_dtype)
        else:
            merged_file = os.path.join(data_processed_directory,
                                       f'{dataset}_data_quantum_{base_array_name}.mmap')
            merged_array = np.memmap(filename=merged_file,
                                     dtype=count_dtype,
                                     mode="w+",
                                     shape=(int(total_size * dataset_multiple), 3, state_size))

        # Merge all chunks
        current_offset = 0
        merged_index_map = []

        for chunk_id in range(total_chunks):
            chunk_array_name = f"{base_array_name}_chunk{chunk_id}of{total_chunks}"

            # Load chunk data
            if merge:
                chunk_file = os.path.join(data_processed_directory,
                                          f'{dataset}_data_quantum_{chunk_array_name}.npy')
                try:
                    chunk_data = np.load(chunk_file)
                except FileNotFoundError:
                    print(f"Warning: Chunk {chunk_id} file not found for {dataset} set. Skipping.")
                    continue
            else:
                chunk_file = os.path.join(data_processed_directory,
                                          f'{dataset}_data_quantum_{chunk_array_name}.mmap')
                try:
                    # Need to determine chunk size
                    chunk_size = total_size // total_chunks
                    remainder = total_size % total_chunks
                    if chunk_id < remainder:
                        this_chunk_size = chunk_size + 1
                    else:
                        this_chunk_size = chunk_size

                    chunk_data = np.memmap(filename=chunk_file,
                                           dtype=count_dtype,
                                           mode='r',
                                           shape=(int(this_chunk_size * dataset_multiple), 3,
                                                  state_size))
                except FileNotFoundError:
                    print(f"Warning: Chunk {chunk_id} file not found for {dataset} set. Skipping.")
                    continue

            # Copy chunk data into merged array
            chunk_length = chunk_data.shape[0]
            merged_array[current_offset:current_offset + chunk_length] = chunk_data
            current_offset += chunk_length

            # Merge index maps
            index_map_file = os.path.join(data_processed_directory,
                                          f"{dataset}_data_index_map_{chunk_array_name}.pkl")
            try:
                with open(index_map_file, 'rb') as f:
                    chunk_index_map = pickle.load(f)
                    merged_index_map.extend(chunk_index_map)
            except FileNotFoundError:
                print(f"Warning: Index map for chunk {chunk_id} not found for {dataset} set.")

            print(f"  Merged chunk {chunk_id + 1}/{total_chunks} ({chunk_length} rows)")

        # Save merged array
        if merge:
            np.save(merged_file, merged_array)
        else:
            merged_array.flush()

        # Save merged index map
        merged_index_map_file = os.path.join(data_processed_directory,
                                             f"{dataset}_data_index_map_{base_array_name}.pkl")
        with open(merged_index_map_file, 'wb') as f:
            pickle.dump(merged_index_map, f)

        print(f"  {dataset} set merged successfully: {current_offset} total rows")

    print("\nMerging complete!")


class SamplerEncoderVerifier:
    """
    Used to verify that the encodings from EncodePPs are correctly computed and saved into their corresponding
    files
    """

    def __init__(self, num_pps, isotropic=True, merge=False, num_blocks=1, alpha=1.0,
                 data_processed_directory="./process_parameters/",
                 xypt_directory="./process_parameters/XYPT_commands/",
                 num_shots=4096):
        self.isotropic = isotropic
        self.merge = merge
        self.num_blocks = num_blocks
        self.num_shots = num_shots

        if self.num_shots <= 255:
            self.count_dtype = np.uint8
        elif self.num_shots <= 65535:
            self.count_dtype = np.uint16
        elif self.num_shots <= 4294967295:
            self.count_dtype = np.uint32
        else:
            raise ValueError("num_shots is too large to be stored in a uint32.")

        self.array_name = (f"subset{'iso' if isotropic else ''}{num_pps}"
                           f"{'_50' if merge else ''}_sampled")

        self.data_processed_directory = data_processed_directory
        self.xypt_directory = xypt_directory

        self.num_pps = num_pps
        if self.num_pps == 7:
            self.pps_to_use = PP_TO_USE_7
        elif self.num_pps == 10:
            self.pps_to_use = PP_TO_USE_10
        else:
            raise ValueError("num_pps must be either 7 or 10.")

        if self.merge:
            self.num_pps *= 50  # Since merging 50 rows of data into one

        self.num_qubits = get_number_of_qubits(self.num_pps, isotropic)
        self.state_size = int(2 ** self.num_qubits)

        self.encoder = SimulatorSamplerProcessParameterEncoder(
            num_qubits=self.num_qubits,
            num_pps=self.num_pps,
            alpha=alpha,
            num_blocks=num_blocks,
            isotropic=isotropic,
            merge=merge,
            processed_data_directory=data_processed_directory
        )
        # Subset indices
        self.train_file = os.path.join(self.data_processed_directory, f"train_indices_"
                                                                      f"{self.array_name}.txt")
        self.val_file = os.path.join(self.data_processed_directory, f"val_indices_"
                                                                    f"{self.array_name}.txt")
        self.test_file = os.path.join(self.data_processed_directory, f"test_indices_"
                                                                     f"{self.array_name}.txt")
        # Size of dataset = number of rows in the files
        self.train_size = sum(1 for _ in open(self.train_file))
        self.val_size = sum(1 for _ in open(self.val_file))
        self.test_size = sum(1 for _ in open(self.test_file))

        self.train_array = None
        self.val_array = None
        self.test_array = None
        self._load_arrays()

        # Load mean/std values for the process parameters
        with open(os.path.join(data_processed_directory, 'pp_mean_std_values.pkl'), 'rb') as f:
            mean_std_data = pickle.load(f)
            self.mean_values = mean_std_data['mean_values']
            self.std_values = mean_std_data['std_values']

        # Count number of layer 1 entries so that we can subtract (assumes all layer 1
        # entries are at the beginning of the files)
        with open(self.train_file, 'r') as f:
            self.num_layer1_entries_train = sum(1 for line in f if line.startswith('1,'))
        with open(self.val_file, 'r') as f:
            self.num_layer1_entries_val = sum(1 for line in f if line.startswith('1,'))
        with open(self.test_file, 'r') as f:
            self.num_layer1_entries_test = sum(1 for line in f if line.startswith('1,'))

    def _load_arrays(self):
        if self.merge:
            train_file = os.path.join(self.data_processed_directory,
                                      f'train_data_quantum_{self.array_name}.npy')
            val_file = os.path.join(self.data_processed_directory,
                                    f'val_data_quantum_{self.array_name}.npy')
            test_file = os.path.join(self.data_processed_directory,
                                     f'test_data_quantum_{self.array_name}.npy')

            self.train_array = np.load(train_file)
            self.val_array = np.load(val_file)
            self.test_array = np.load(test_file)
        else:
            train_file = os.path.join(self.data_processed_directory,
                                      f'train_data_quantum_{self.array_name}.mmap')
            val_file = os.path.join(self.data_processed_directory,
                                    f'val_data_quantum_{self.array_name}.mmap')
            test_file = os.path.join(self.data_processed_directory,
                                     f'test_data_quantum_{self.array_name}.mmap')

            self.train_array = np.memmap(filename=train_file,
                                         mode='r',
                                         dtype=self.count_dtype,
                                         shape=(self.train_size * 50, 3, self.state_size))
            self.val_array = np.memmap(filename=val_file,
                                       mode='r',
                                       dtype=self.count_dtype,
                                       shape=(self.val_size * 50, 3, self.state_size))
            self.test_array = np.memmap(filename=test_file,
                                        mode='r',
                                        dtype=self.count_dtype,
                                        shape=(self.test_size * 50, 3, self.state_size))

    def verify_encoding(self, training_number: int, dataset: str) -> bool:
        """
        Verifies that the encoding for the given training number and set (train/val/test) is correct by
        re-encoding the original process parameter values and comparing to the stored encoding.

        Args:
            training_number: The training number to verify (int)
            dataset: The dataset to verify on ['train', 'val', or 'test'] (str)
        Returns:
            True if the encoding is correct, False otherwise (bool)
        """
        # Extract the layer num and image number
        try:
            if dataset == 'train':
                with open(self.train_file, 'r') as f:
                    lines = f.readlines()
                    line = lines[training_number].strip()
            elif dataset == 'val':
                with open(self.val_file, 'r') as f:
                    lines = f.readlines()
                    line = lines[training_number].strip()
            else:  # test
                with open(self.test_file, 'r') as f:
                    lines = f.readlines()
                    line = lines[training_number].strip()
        except IndexError:
            print(f"Training Number {training_number} is out of bounds for {dataset} set.")
            return False
        layer_num, image_num = map(int, line.split(','))
        if layer_num == 1 or layer_num == 5:
            raise ValueError("Layer 1 and 5 do not have process parameter data.")

        # Load the process parameter data for this layer
        pp_file = os.path.join(self.xypt_directory,
                               f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
        data = pd.read_csv(pp_file, names=['X', 'Y', 'P', 'T'])
        data, triggered_indexes = compute_all_pp(data)
        idx = triggered_indexes[image_num]

        row_data = data.iloc[max(0, idx - 49):idx + 1]
        row_data = row_data[self.pps_to_use]

        # Normalize the data
        for param in self.pps_to_use:
            mean = self.mean_values[param]
            std = self.std_values[param]
            row_data[param] = 2 * np.pi * np.tanh(
                (row_data[param] - mean) / std / 3)  # 3-sigma normalization

        # Change to numpy array for easier indexing later
        row_data = row_data.values

        if self.merge:
            # Merge all 50 rows into a single encoding by flattening the data
            row_data = row_data.flatten(order='F').reshape(1, -1)
            result = self.encoder.run_circuit(row_data[0].tolist(), shots=self.num_shots)
        else:
            # Just encoder a few of the rows of data to verify (25 and last row)
            result = self.encoder.run_circuit([row_data[24].tolist(), row_data[49].tolist()],
                                              shots=self.num_shots)

        # Extract the stored encoded data
        if dataset == 'train':
            true_index = training_number - self.num_layer1_entries_train
            if self.merge:
                stored_encoding = self.train_array[true_index, :, :]
            else:
                stored_encoding = self.train_array[true_index * 50:(true_index + 1) * 50, :, :]
        elif dataset == 'val':
            true_index = training_number - self.num_layer1_entries_val
            if self.merge:
                stored_encoding = self.val_array[true_index, :, :]
            else:
                stored_encoding = self.val_array[true_index * 50:(true_index + 1) * 50, :, :]
        else:  # test
            true_index = training_number - self.num_layer1_entries_test
            if self.merge:
                stored_encoding = self.test_array[true_index, :, :]
            else:
                stored_encoding = self.test_array[true_index * 50:(true_index + 1) * 50, :, :]

        # Compare the re-encoded data to the stored encoding
        if self.merge:
            close_x = np.allclose(result[0]['x_counts'], stored_encoding[0], atol=1e-1)
            close_y = np.allclose(result[0]['y_counts'], stored_encoding[1], atol=1e-1)
            close_z = np.allclose(result[0]['z_counts'], stored_encoding[2], atol=1e-1)
        else:
            close_x = (np.allclose(result[0]['x_counts'], stored_encoding[24, 0], atol=1e-1) and
                       np.allclose(result[1]['x_counts'], stored_encoding[49, 0], atol=1e-1))
            close_y = (np.allclose(result[0]['y_counts'], stored_encoding[24, 1], atol=1e-1) and
                       np.allclose(result[1]['y_counts'], stored_encoding[49, 1], atol=1e-1))
            close_z = (np.allclose(result[0]['z_counts'], stored_encoding[24, 2], atol=1e-1) and
                       np.allclose(result[1]['z_counts'], stored_encoding[49, 2], atol=1e-1))

        if close_x and close_y and close_z:
            print(f"{dataset} sample {training_number} verified successfully.")
            return True
        else:
            print(f"{dataset} sample {training_number} verification failed.")
            return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Encode process parameters using a Quantum Circuit with parallelization support.')
    parser.add_argument('--num_pps', type=int, default=10,
                        help='Number of process parameters to use (7 or 10)')
    parser.add_argument('--isotropic', action='store_true',
                        help='Whether to use isotropic encoding (default: False)')
    parser.add_argument('--merge', action='store_true',
                        help='Whether to merge 50 rows of data into one encoding (default: False)')
    parser.add_argument('--num_blocks', type=int, default=1,
                        help='Number of blocks to use in the quantum circuit (default: 1)')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Alpha parameter for the quantum encoder (default: 1.0)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--subset_percent', type=float, default=0.2,
                        help='Subset percentage (default: 0.2)')
    parser.add_argument('--add_more', action='store_true',
                        help='Whether to add more data to existing subset files (default: False)')
    parser.add_argument('--xypt_eil', action='store_true',
                        help='Whether to use xypt directory on eil machine (default: False)')
    parser.add_argument('--encode', action='store_true',
                        help='Whether to perform the encoding (if False, will just prepare the files and arrays)')
    parser.add_argument('--encoding_sets', nargs='+', default=['train', 'val', 'test'],
                        help='Which sets to encode (default: all)')
    parser.add_argument('--num_shots', type=int, default=4096,
                        help='Number of shots to use for the quantum encoding (default: 4096)')
    parser.add_argument('--restart', action='store_true',
                        help='Whether to restart the encoding from scratch, ignoring any previously saved progress (default: False)')

    # Parallelization arguments
    parser.add_argument('--chunk_id', type=int, default=None,
                        help='ID of the chunk to process (0-indexed). Use with --total_chunks for parallel processing.')
    parser.add_argument('--total_chunks', type=int, default=None,
                        help='Total number of chunks to split the data into for parallel processing.')
    parser.add_argument('--merge_chunks', action='store_true',
                        help='Merge previously encoded chunks into a single file.')
    parser.add_argument('--verify_chunk', action='store_true',
                        help='Verify encodings for a specific chunk (requires --chunk_id and --total_chunks)')

    args = parser.parse_args()

    if args.xypt_eil:
        xypt_directory = "../85196AB9232E7202E053245706813DFA2044/Build Command Data/XYPT Commands/"
    else:
        xypt_directory = "./process_parameters/XYPT_commands/"

    # Validate parallelization arguments
    if args.chunk_id is not None or args.total_chunks is not None:
        if args.chunk_id is None or args.total_chunks is None:
            parser.error(
                "Both --chunk_id and --total_chunks must be specified for parallel processing")
        if args.chunk_id >= args.total_chunks or args.chunk_id < 0:
            parser.error(f"--chunk_id must be between 0 and {args.total_chunks - 1}")

    # Handle merge_chunks mode
    if args.merge_chunks:
        if args.total_chunks is None:
            parser.error("--total_chunks must be specified when using --merge_chunks")
        print("=" * 80)
        print("MERGING CHUNKS MODE")
        print("=" * 80)
        merge_chunks(num_pps=args.num_pps,
                     isotropic=args.isotropic,
                     merge=args.merge,
                     total_chunks=args.total_chunks,
                     data_processed_directory="./process_parameters/")
        print("\nChunk merging completed successfully!")
        exit(0)

    # Create the encoder object, which will handle loading/creating the arrays and files
    # as well as the encoding process
    print("=" * 80)
    if args.chunk_id is not None:
        print(
            f"PARALLEL ENCODING MODE: Processing chunk {args.chunk_id + 1}/{args.total_chunks}")
    else:
        print("STANDARD ENCODING MODE")
    print("=" * 80)

    pp_encoder = SamplerEncodePP(num_pps=args.num_pps,
                                 isotropic=args.isotropic,
                                 merge=args.merge,
                                 num_blocks=args.num_blocks,
                                 alpha=args.alpha,
                                 seed=args.seed,
                                 subset_percent=args.subset_percent,
                                 add_more=args.add_more,
                                 xypt_directory=xypt_directory,
                                 num_shots=args.num_shots,
                                 resume=not args.restart,
                                 chunk_id=args.chunk_id,
                                 total_chunks=args.total_chunks)

    if args.encode:
        # Perform the encoding and save the results to the appropriate arrays/memmaps and files
        print("\nStarting encoding process...")
        pp_encoder.encode_pps(set_to_encode=args.encoding_sets)
        print("\nEncoding process completed!")

    # Create index maps
    print("\nCreating subset index maps...")
    pp_encoder.create_subset_index_map()
    print("Index maps created successfully!")

    if args.chunk_id is not None:
        print(f"\nChunk {args.chunk_id + 1}/{args.total_chunks} processing finished.")
        print(f"\nTo merge all chunks after all machines complete, run:")
        print(f"python {os.path.basename(__file__)} --num_pps {args.num_pps} " +
              f"{'--isotropic ' if args.isotropic else ''}" +
              f"{'--merge ' if args.merge else ''}" +
              f"--total_chunks {args.total_chunks} --merge_chunks")
    else:
        print("\nAll processing completed successfully!")

    verifier = SamplerEncoderVerifier(num_pps=args.num_pps,
                                      isotropic=args.isotropic,
                                      merge=args.merge,
                                      num_blocks=args.num_blocks,
                                      alpha=args.alpha,
                                      xypt_directory=xypt_directory,
                                      num_shots=args.num_shots)

    print("evaluating train")
    random_indices = [439, 10000, 20000, 40000, 160000, 165376, 165377, 165378, 250000, 300000,
                      379700, 379800, 450000, 550000, 620165, 700000, 800000, 825237]
    for idx in random_indices:
        verifier.verify_encoding(idx, dataset='train')

    print("evaluating val")
    random_indices = [439, 10000, 20000, 20670, 45000, 77519]
    for idx in random_indices:
        verifier.verify_encoding(idx, dataset='val')
    print("evaluating test")
    for idx in random_indices:
        verifier.verify_encoding(idx, dataset='test')
