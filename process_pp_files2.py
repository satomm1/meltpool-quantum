import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

dt = 0.00001  # Time step between each point in seconds, i.e., 10 microseconds
PP_TO_USE = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use

class PP_Processor2:

    def __init__(self, pp_directory: str, data_processed_directory="./process_parameters/"):
        """
        Initialize the PP_Processor with the directory containing PP files.

        Args:
            pp_directory: Directory path where PP files are stored (str)
        """
        self.pp_directory = pp_directory
        self.pp_files = [f for f in os.listdir(pp_directory) if f.endswith('.csv')]
        self.num_files = len(self.pp_files)

        self.max_vals = None
        self.min_vals = None

        self.data_processed_directory = data_processed_directory
        if not os.path.exists(self.data_processed_directory):
            os.makedirs(self.data_processed_directory)

        # The files specifying train/val/test splits
        # Each row contains: layer_number, image_number
        self.train_file = "./process_parameters/train_indices.txt"
        self.val_file = "./process_parameters/val_indices.txt"
        self.test_file = "./process_parameters/test_indices.txt"

        # Size of dataset = number of rows in the files
        train_size = sum(1 for line in open(self.train_file))
        val_size = sum(1 for line in open(self.val_file))
        test_size = sum(1 for line in open(self.test_file))

        # Ensure user wants to do this because the following will overwrite existing memmaps
        print(f"Preparing to create memmaps for train/val/test sets with sizes:")
        user_input = input("Are you sure you want to overwrite existing memmaps? (y/n): ")
        if user_input.lower() != 'y':
            print("Operation cancelled by user.")
            exit(0)
        print("Creating memmaps...")

        self.train_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'train_data.mmap'),
                                      mode='w+',
                                      dtype='float32',
                                      shape=(train_size*50, len(PP_TO_USE)))  # Placeholder shape
        self.val_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'val_data.mmap'),
                                      mode='w+',
                                      dtype='float32',
                                      shape=(val_size*50, len(PP_TO_USE)))  # Placeholder shape
        self.test_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'test_data.mmap'),
                                      mode='w+',
                                      dtype='float32',
                                      shape=(test_size*50, len(PP_TO_USE)))  # Placeholder shape

        # Initialize max and min values dictionaries for normalization (0-1 scaling)
        self.max_values = {param: -np.inf for param in PP_TO_USE}
        self.min_values = {param: np.inf for param in PP_TO_USE}

        # Keep track of which entries correspond to which images
        # This will map a data set index to (layer_num, image_num, row_num)
        self.train_data_index_map = []
        self.val_data_index_map = []
        self.test_data_index_map = []

        self.train_set_current_index = 0
        self.val_set_current_index = 0
        self.test_set_current_index = 0

    def get_set_sizes(self):
        """
        DEPRECATED: No longer needed since using the provided train/val/test split files.
        (Required to maintain consistency with Autoencoder Training)

        Estimate the sizes of train, val, and test sets based on the PP files.

        Returns:
            tuple: Sizes of train, val, and test sets (int, int, int)
        """
        print("Getting set sizes...")
        train_size = 0
        val_size = 0
        test_size = 0

        file_counts = 0
        for file_name in self.pp_files:
            file_path = os.path.join(self.pp_directory, file_name)
            data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])
            num_triggered = (data['T'] > 0).sum()
            train_size += int(self.train_percentage * num_triggered)
            val_size += int(self.val_percentage * num_triggered)
            test_size += num_triggered - int(self.train_percentage * num_triggered) - int(self.val_percentage * num_triggered)
            file_counts += 1
            if file_counts % 10 == 0:
                print(f"   Processed {file_counts} / {self.num_files} files for size estimation...")
                print(f"      Current sizes - Train: {train_size}, Val: {val_size}, Test: {test_size}")

        print(f"Size of datasets - Train: {train_size}, Val: {val_size}, Test: {test_size}")

        return train_size, val_size, test_size

    def process_all_pp_files2(self):
        """
        Process all PP files in the directory.

        Returns:
            None
        """
        # First process train set:
        prev_layer_num = None
        data = None
        triggered_indexes = None
        with open(self.train_file, 'r') as f:
            for line in f:
                layer_num, image_num = map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing train set - Layer {layer_num}")
                    file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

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

                idx = triggered_indices[image_num]
                # Get the data row and previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx-49):idx+1]
                row_data = row_data[PP_TO_USE]

                # Update max and min values
                self.update_min_max_values(row_data)

                # Save the row data to the appropriate memmap
                self.train_mmap[self.train_set_current_index:self.train_set_current_index + row_data.shape[0], :] = row_data.values
                row_num = self.train_set_current_index
                self.train_set_current_index += row_data.shape[0]

                self.train_data_index_map.append((layer_num, image_num, row_num))

        self.train_mmap.flush()

        # Now save the min and max values after processing train set so they
        # can be recovered later (e.g., during model inference)
        with open(os.path.join(self.data_processed_directory, 'pp_min_max_values.pkl'), 'wb') as f:
            pickle.dump({'min_values': self.min_values, 'max_values': self.max_values}, f)

        # Now process val set:
        prev_layer_num = None
        data = None
        triggered_indexes = None
        with open(self.val_file, 'r') as f:
            for line in f:
                layer_num, image_num = map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing val set - Layer {layer_num}")
                    file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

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

                idx = triggered_indices[image_num]  # Image numbering starts from 1
                # Get the data row and previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx-49):idx+1]
                row_data = row_data[PP_TO_USE]

                # Save the row data to the appropriate memmap
                self.val_mmap[self.val_set_current_index:self.val_set_current_index + row_data.shape[0], :] = row_data.values
                row_num = self.val_set_current_index
                self.val_set_current_index += row_data.shape[0]

                self.val_data_index_map.append((layer_num, image_num, row_num))
        self.val_mmap.flush()

        # Now process test set:
        prev_layer_num = None
        data = None
        triggered_indexes = None
        with open(self.test_file, 'r') as f:
            for line in f:
                layer_num, image_num = map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing test set - Layer {layer_num}")
                    file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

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

                idx = triggered_indices[image_num]
                # Get the data row and previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx - 49):idx + 1]
                row_data = row_data[PP_TO_USE]

                # Save the row data to the appropriate memmap
                self.test_mmap[self.test_set_current_index:self.test_set_current_index + row_data.shape[0], :] = row_data.values
                row_num = self.test_set_current_index
                self.test_set_current_index += row_data.shape[0]

                self.test_data_index_map.append((layer_num, image_num, row_num))
        self.test_mmap.flush()

        # Normalize all the data to be between 0 and 1
        self.normalize_mmaps()

        # Save the index maps
        self.save_index_maps()

        # Final flush to ensure all data is written
        self.train_mmap.flush()
        self.val_mmap.flush()
        self.test_mmap.flush()

        print("Processing complete.")
        print("\n\nFind the processed data in:", self.data_processed_directory)

    def process_all_pp_files(self):
        """
        DEPRECATED:

        Process all PP files in the directory.

        Returns:
            None
        """
        counts = 0
        for file_name in self.pp_files:
            self.process_pp_file(file_name)
            counts += 1

        # Normalize all the data to be between 0 and 1
        self.normalize_mmaps()

        # Save the index maps
        self.save_index_maps()

        # Final flush to ensure all data is written
        self.train_mmap.flush()
        self.val_mmap.flush()
        self.test_mmap.flush()

        print("Processing complete.")
        print("\n\nFind the processed data in:", self.data_processed_directory)

    def process_pp_file(self, file_name: str):
        """
        Process a single PP file.

        Args:
            file_name: Name of the PP file to process (str)

        Returns:
            np.ndarray: Processed data from the PP file
        """
        file_path = os.path.join(self.pp_directory, file_name)
        print(f"Processing file: {file_path}")

        layer_num = int(file_name.split('_layer')[1].split('.')[0])  # Extract layer number from filename
        print(f"   Layer number: {layer_num}")

        # Read the csv file containing the XYPT data (X position, Y position, Laser Power, Camera Trigger)
        data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

        # Count how many rows have T > 0
        num_triggered = (data['T'] > 0).sum()

        # Get indices for train, val, test splits based on triggered rows
        triggered_indices_sorted = np.array(data.index[data['T'] > 0].tolist())
        triggered_indices = data.index[data['T'] > 0].tolist()
        np.random.shuffle(triggered_indices)
        num_train = int(self.train_percentage * num_triggered)
        num_val = int(self.val_percentage * num_triggered)
        train_indices = sorted(triggered_indices[:num_train])
        val_indices = sorted(triggered_indices[num_train:num_train + num_val])
        test_indices = sorted(triggered_indices[num_train + num_val:])
        num_test = len(test_indices)

        # Compute the position change
        data['dX'] = data['X'].diff().fillna(0)
        data['dY'] = data['Y'].diff().fillna(0)

        # Ccompute the velocity components and magnitude at each time step
        data['VX'] = data['dX'] / dt
        data['VY'] = data['dY'] / dt
        data['V'] = np.sqrt(data['VX']**2 + data['VY']**2)

        # Compute the acceleration at each time step
        data['AX'] = data['VX'].diff().fillna(0) / dt
        data['AY'] = data['VY'].diff().fillna(0) / dt
        data['A'] = np.sqrt(data['AX']**2 + data['AY']**2)

        # Compute the energy density at each time step (P/V)
        data['ED'] = data['P'] / data['V'].replace(0, np.nan)  # Avoid division by zero
        data['ED'] = data['ED'].fillna(0)  # Replace NaN values with 0

        # Save the data statistics for normalization later
        for i in range(num_train):
            idx = train_indices[i]
            # Get the data row and previous 49 rows for a total of 50 rows
            row_data = data.iloc[max(0, idx-49):idx+1]
            row_data = row_data[PP_TO_USE]

            # Update max and min values
            self.update_min_max_values(row_data)

            # Save the row data to the appropriate memmap
            self.train_mmap[self.train_set_current_index:self.train_set_current_index + row_data.shape[0], :] = row_data.values
            row_num = self.train_set_current_index
            self.train_set_current_index += row_data.shape[0]

            image_num = np.where(triggered_indices_sorted == idx)[0][0] + 1  # Image numbering starts from 1
            self.train_data_index_map.append((layer_num, image_num, row_num))
        self.train_mmap.flush()

        for i in range(num_val):
            idx = val_indices[i]
            # Get the data row and previous 49 rows for a total of 50 rows
            row_data = data.iloc[max(0, idx-49):idx+1]
            row_data = row_data[PP_TO_USE]

            # Save the row data to the appropriate memmap
            self.val_mmap[self.val_set_current_index:self.val_set_current_index + row_data.shape[0], :] = row_data.values
            row_num = self.val_set_current_index
            self.val_set_current_index += row_data.shape[0]

            image_num = np.where(triggered_indices_sorted == idx)[0][0] + 1  # Image numbering starts from 1
            self.val_data_index_map.append((layer_num, image_num, row_num))
        self.val_mmap.flush()

        for i in range(num_test):
            idx = test_indices[i]
            # Get the data row and previous 49 rows for a total of 50 rows
            row_data = data.iloc[max(0, idx-49):idx+1]
            row_data = row_data[PP_TO_USE]

            # Save the row data to the appropriate memmap
            self.test_mmap[self.test_set_current_index:self.test_set_current_index + row_data.shape[0], :] = row_data.values
            row_num = self.test_set_current_index
            self.test_set_current_index += row_data.shape[0]

            image_num = np.where(triggered_indices_sorted == idx)[0][0] + 1  # Image numbering starts from 1
            self.test_data_index_map.append((layer_num, image_num, row_num))
        self.test_mmap.flush()

    def update_min_max_values(self, row_data):
        """
        Update the min and max values for each process parameter.

        Args:
            row_data: DataFrame containing the current row data (pd.DataFrame)
        """
        for param in PP_TO_USE:
            current_max = row_data[param].max()
            current_min = row_data[param].min()
            if current_max > self.max_values[param]:
                self.max_values[param] = current_max
            if current_min < self.min_values[param]:
                self.min_values[param] = current_min

    def normalize_mmaps(self):
        """
        Normalize the memmap datasets using the computed min and max values.
        The normalized values are scaled to the range [0, 1].
        """
        print("Normalizing memmaps...")

        for param_idx, param in enumerate(PP_TO_USE):
            max_val = self.max_values[param]
            min_val = self.min_values[param]

            # Normalize train memmap
            self.train_mmap[:, param_idx] = (self.train_mmap[:, param_idx] - min_val) / (max_val - min_val)

            # Normalize val memmap
            self.val_mmap[:, param_idx] = (self.val_mmap[:, param_idx] - min_val) / (max_val - min_val)

            # Normalize test memmap
            self.test_mmap[:, param_idx] = (self.test_mmap[:, param_idx] - min_val) / (max_val - min_val)

        # Flush changes to disk
        self.train_mmap.flush()
        self.val_mmap.flush()
        self.test_mmap.flush()

    def save_index_maps(self):
        """
        Save the index maps for train, val, and test datasets to pickle files.
        """
        print("Saving index maps...")
        with open(os.path.join(self.data_processed_directory, 'train_data_index_map.pkl'), 'wb') as f:
            pickle.dump(self.train_data_index_map, f)

        with open(os.path.join(self.data_processed_directory, 'val_data_index_map.pkl'), 'wb') as f:
            pickle.dump(self.val_data_index_map, f)

        with open(os.path.join(self.data_processed_directory, 'test_data_index_map.pkl'), 'wb') as f:
            pickle.dump(self.test_data_index_map, f)

class PP_analyzer:

    def __init__(self, file_to_process, indices_file, pp_min_max_file):
        """
        Initialize the PP_Analyzer with the file to process and min/max values file.

        Args:
            file_to_process: Path to the PP file to analyze (str)
            pp_min_max_file: Path to the pickle file containing min/max values (str)
        """
        index_size = sum(1 for line in open(indices_file))

        num_data = index_size*50  # Each image has 50 rows of data
        self.data_map = np.memmap(filename=file_to_process,
                                    mode='r',
                                    dtype='float32',
                                    shape=(num_data, len(PP_TO_USE)))

        with open(pp_min_max_file, 'rb') as f:
            min_max_data = pickle.load(f)
            self.min_values = min_max_data['min_values']
            self.max_values = min_max_data['max_values']

    def analyze_min_max_denormalized(self):
        """
        Analyze the min and max values of the denormalized data.
        """
        for param_idx, param in enumerate(PP_TO_USE):
            min_val = self.min_values[param]
            max_val = self.max_values[param]
            denormalized_data = self.data_map[:, param_idx] * (max_val - min_val) + min_val
            print(f"Parameter: {param}")
            print(f"   Min: {denormalized_data.min()}")
            print(f"   Max: {denormalized_data.max()}")
            print(f"   Mean: {denormalized_data.mean()}")
            print(f"   Std Dev: {denormalized_data.std()}")
            print()

            if param == "A":
                # Clip max ED to 0.65
                denormalized_data = np.clip(denormalized_data, 0, 1.5E6)

                plt.figure(figsize=(10, 6))
                plt.hist(denormalized_data, bins=100, alpha=0.75, color='green', edgecolor='black')
                plt.title(f"Denormalized Distribution of {param}")
                plt.xlabel(f"{param}")
                plt.ylabel("Frequency")
                plt.grid(True)
                plt.show()

    def plot(self):
        """
        Show distribution of data to identify possible outliers
        """
        for param_idx, param in enumerate(PP_TO_USE):
            data_column = self.data_map[:, param_idx]
            plt.figure(figsize=(10, 6))
            plt.hist(data_column, bins=100, alpha=0.75, color='blue', edgecolor='black')
            plt.title(f"Distribution of {param}")
            plt.xlabel(f"{param} (normalized)")
            plt.ylabel("Frequency")
            plt.grid(True)
            plt.show()




if __name__ == "__main__":
    processor = PP_Processor2(pp_directory="./process_parameters/XYPT_commands")
    processor.process_all_pp_files2()

    # analyzer = PP_analyzer(
    #     file_to_process="./process_parameters/val_data.mmap",
    #     indices_file="./process_parameters/val_indices.txt",
    #     pp_min_max_file="./process_parameters/pp_min_max_values.pkl"
    # )
    # # analyzer.plot()
    # analyzer.analyze_min_max_denormalized()