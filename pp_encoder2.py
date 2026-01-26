import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator

import pandas as pd
import os
import tqdm
import time
import pickle

from utils import compute_all_pp

PP_TO_USE = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use
dt = 0.00001  # Time step between each point in seconds, i.e., 10 microseconds

class PPEncoder2:

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1,
                 pp_directory: str = './process_parameters/XYPT_commands/',
                 data_processed_directory: str = './process_parameters/'):
        """
        Initialize the PPEncoder with a quantum circuit and parameters.
        Starts the circuit in a (fixed) random fiducial state.

        Args:
            num_qubits: Number of qubits in the circuit (int)
            num_pps: Number of process parameters to encode (int)
            alpha: Scaling factor for angle rotations (float)
            seed: Random seed for reproducibility (int)
            num_blocks: Number of times to repeat the full parameterized rotation sequence (int)
            pp_directory: Directory containing process parameter CSV files (str)
            data_processed_directory: Directory for processed data (str)
        Returns:
            None
        """
        np.random.seed(seed)
        self.num_blocks = num_blocks

        # Assert that the number of pp is a multiple of num_qubits-1
        assert num_pps % (num_qubits - 1) == 0, "Number of process parameters must be a multiple of num_qubits - 1"

        self.pp_directory = pp_directory
        self.pp_files = [f for f in os.listdir(pp_directory) if f.endswith('.csv')]
        self.num_files = len(self.pp_files)

        self.mean_values = None
        self.std_values = None

        self.data_processed_directory = data_processed_directory
        if not os.path.exists(self.data_processed_directory):
            os.makedirs(self.data_processed_directory)

        # The files specifying train/val/test splits
        # Each row contains: layer_number, image_number
        self.full_train_file = "./process_parameters/train_indices.txt"
        self.full_val_file = "./process_parameters/val_indices.txt"
        self.full_test_file = "./process_parameters/test_indices.txt"

        self.train_file = "./process_parameters/train_indices_subset.txt"
        self.val_file = "./process_parameters/val_indices_subset.txt"
        self.test_file = "./process_parameters/test_indices_subset.txt"
        self.get_subsets_of_data(percent=0.2)

        # Size of dataset = number of rows in the files
        self.train_size = sum(1 for line in open(self.train_file))
        self.val_size = sum(1 for line in open(self.val_file))
        self.test_size = sum(1 for line in open(self.test_file))

        # Ensure user wants to do this because the following will overwrite existing memmaps
        print(f"Preparing to create memmaps for train/val/test sets with sizes:")
        user_input = input("Are you sure you want to overwrite existing memmaps? (y/n): ")
        if user_input.lower() != 'y':
            print("Operation cancelled by user.")
            exit(0)
        print("Creating memmaps...")

        # Check if existing encoding status file exists
        if os.path.exists(os.path.join(self.data_processed_directory, 'encoding_status.pkl')):
            mode = 'r+'  # Resume existing memmaps
        else:
            mode = 'w+'  # Create new memmaps

        # Create memmaps for quantum train/val/test datasets
        self.train_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'train_data_quantum_subset.mmap'),
                                    mode=mode,
                                    dtype='float32',
                                    shape=(self.train_size * 50, num_qubits*3))
        self.val_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'val_data_quantum_subset.mmap'),
                                  mode=mode,
                                  dtype='float32',
                                  shape=(self.val_size * 50, num_qubits*3))
        self.test_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, 'test_data_quantum_subset.mmap'),
                                   mode=mode,
                                   dtype='float32',
                                   shape=(self.test_size * 50, num_qubits*3))

        # Compute mean and std dev for each process parameter across all training files
        # (Requires the processing from process_pp_files2.py to have already been completed)
        if not os.path.exists(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl')):
            full_train_size = sum(1 for line in open(self.full_train_file))
            self.compute_mean_std(full_train_size)
        else:
            # Load existing mean and std dev values
            with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'), 'rb') as f:
                mean_std_data = pickle.load(f)
                self.mean_values = mean_std_data['mean_values']
                self.std_values = mean_std_data['std_values']

        # Initialize the circuit
        self.num_qubits = num_qubits
        self.circuit = QuantumCircuit(self.num_qubits)
        self.bc = None  # Placeholder for the bound circuit

        self.alpha = alpha
        self.alpha_param = Parameter("α")  # Scaling factor for angle rotations

        # Initialize the simulator using Aer's Estimator V2
        run_options = {}
        backend_options = {"method": "matrix_product_state"}
        self.estimator = Estimator(options={
            "run_options": run_options, 
            "backend_options": backend_options
            })

        # Establish the parameters
        self.parameters = ParameterVector("pp", length=num_pps)

        # Initialize the fiducial state of the qubits
        # These rotations put each qubit in a uniformly random state on the Bloch sphere

        # To sample theta randomly, have to sample z = cos(theta) uniformly from -1 to 1
        # because otherwise the distribution will be biased towards the poles.
        u = np.random.uniform(0, 1, self.num_qubits)
        z = 1 - 2 * u
        theta = np.arccos(z)

        # Sample phi uniformly from 0 to 2pi
        phi = np.random.uniform(0, 2 * np.pi, self.num_qubits)

        # Actually apply the rotations to initialize the fiducial state
        for i in range(self.num_qubits):
            self.circuit.ry(theta[i], i)
            self.circuit.rz(phi[i], i)

    def get_subsets_of_data(self, percent=0.2):
        """
        Since time to encode will be long for this dataset, use a smaller subset for testing.

        Args:
            percent: Percentage of data to use for subset (float)

        Returns:
            None
        """
        original_train_size = sum(1 for line in open(self.full_train_file))
        original_val_size = sum(1 for line in open(self.full_val_file))
        original_test_size = sum(1 for line in open(self.full_test_file))

        subset_train_size = int(original_train_size * percent)
        subset_val_size = int(original_val_size * percent)
        subset_test_size = int(original_test_size * percent)

        # For reproducibility
        np.random.seed(14651)

        # Create subset train file
        # Randomly select subset_train_size lines from full_train_file
        with open(self.full_train_file, 'r') as f:
            lines = f.readlines()
        selected_lines = np.random.choice(lines, size=subset_train_size, replace=False)
        selected_lines = sorted(selected_lines, key=lambda x: (int(x.split(',')[0]), int(x.split(',')[1])))  # Sort the lines
        with open(self.train_file, 'w') as f:
            f.writelines(selected_lines)

        # Create subset val file
        with open(self.full_val_file, 'r') as f:
            lines = f.readlines()
        selected_lines = np.random.choice(lines, size=subset_val_size, replace=False)
        selected_lines = sorted(selected_lines, key=lambda x: (int(x.split(',')[0]), int(x.split(',')[1])))  # Sort the lines
        with open(self.val_file, 'w') as f:
            f.writelines(selected_lines)

        # Create subset test file
        with open(self.full_test_file, 'r') as f:
            lines = f.readlines()
        selected_lines = np.random.choice(lines, size=subset_test_size, replace=False)
        selected_lines = sorted(selected_lines, key=lambda x: (int(x.split(',')[0]), int(x.split(',')[1])))  # Sort the lines
        with open(self.test_file, 'w') as f:
            f.writelines(selected_lines)

    def add_parameterized_rotations(self):
        """
        Add parameterized rotations to the quantum circuit to encode process parameters.
        Adds RZZ, RYY, and RXX gates between pairs of qubits for each process parameter.
        First applies gates to even-indexed qubit pairs, then to odd-indexed pairs,
        repeating until all process parameters are used. If multiple blocks are specified,
        the entire sequence is repeated for the specified number of blocks.

        Args:
            None
        Returns:
            None
        """
        param_index = 0

        for _ in range(self.num_blocks):
            while param_index < len(self.parameters):
                # Iterate through the number of process parameters, only even indices first
                for i in range(0, self.num_qubits, 2):
                    if i+1 >= self.num_qubits:
                        break
                    param = self.parameters[param_index]
                    self.circuit.rzz(self.alpha_param*param, i, i+1)
                    self.circuit.ryy(self.alpha_param*param, i, i+1)
                    self.circuit.rxx(self.alpha_param*param, i, i+1)
                    param_index += 1

                # Now iterate through odd indices
                for i in range(1, self.num_qubits, 2):
                    if i+1 >= self.num_qubits:
                        break
                    param = self.parameters[param_index]
                    self.circuit.rzz(self.alpha_param*param, i, i+1)
                    self.circuit.ryy(self.alpha_param*param, i, i+1)
                    self.circuit.rxx(self.alpha_param*param, i, i+1)
                    param_index += 1

            param_index = 0  # Reset for next block

    def assign_pps(self, pp_values: list = None):
        """
        Assign the pp_values to the circuit parameters. If no values are provided,
        assign random values between 0 and 1.

        Args:
            pp_values: List of process parameter values to assign (list)
        Returns:
            None
        """
        if pp_values is not None:
            if len(pp_values) != len(self.parameters):
                exception_msg = f"Length of pp_values ({len(pp_values)}) does not match number of parameters ({len(self.parameters)})"
                raise ValueError(exception_msg)
        else:
            # Assign random values between 0 and 1 to each process parameter
            pp_values = np.random.uniform(0, 1, len(self.parameters))
        param_dict = {self.parameters[i]: pp_values[i] for i in range(len(self.parameters))}
        param_dict[self.alpha_param] = self.alpha
        self.bc = self.circuit.assign_parameters(param_dict)

    def run_circuit(self):
        """
        Run the quantum circuit with the assigned process parameters and return the expectation values
        for the observables. 

        Args:
            None
        Returns:
            Expectation values for each observable (list)
        """
        if self.bc is None:
            self.assign_pps()  # Assign random values if none assigned yet

        observables = self.get_observables()
        result = self.estimator.run([(self.bc, observables, [])]).result()
        return result[0].data.evs

    def get_observables(self):
        """
        Generate the list of observables (Pauli operators) for each qubit. The order of observables is:
        X, Y, Z for qubit 0, then X, Y, Z for qubit 1, ...
        
        Args:
            None
        Returns:
            List of SparsePauliOp observables for each qubit (list)
        """
        observables = []
        for qubit in range(self.num_qubits):
            # Compute the local Pauli X/Y/Z for each qubit
            obs_x = SparsePauliOp.from_sparse_list([("X", [qubit], 1)], num_qubits=self.num_qubits)
            obs_y = SparsePauliOp.from_sparse_list([("Y", [qubit], 1)], num_qubits=self.num_qubits)
            obs_z = SparsePauliOp.from_sparse_list([("Z", [qubit], 1)], num_qubits=self.num_qubits)
            observables.extend([obs_x, obs_y, obs_z])

        return observables

    def display_circuit(self):
        """
        Display the quantum circuit. If the circuit has been bound with parameters, display that version, 
        otherwise display the circuit with parameterized gates.

        Args:
            None

        Returns:
            None
        """
        if self.bc is not None:
            self.bc.draw('mpl').show()
        else:
            self.circuit.draw('mpl').show()

    def compute_mean_std(self, train_size):
        """
        Compute the mean and standard deviation for each process parameter across all training files.
        """
        self.mean_values = {param: 0.0 for param in PP_TO_USE}
        self.std_values = {param: 0.0 for param in PP_TO_USE}

        # We use the results from the already processed classical process parameter files
        mmap_shape = (train_size * 50, len(PP_TO_USE))
        mmap_location = os.path.join(self.data_processed_directory, 'train_data.mmap')
        X = np.memmap(mmap_location, dtype=np.float32, mode="r", shape=mmap_shape)

        # Also need to unnormalize the data
        with open(os.path.join(self.data_processed_directory, 'pp_min_max_values.pkl'), 'rb') as f:
            pp_min_max = pd.read_pickle(f)
        max_vals = pp_min_max['max_values']
        min_vals = pp_min_max['min_values']

        # Compute mean and std dev of unnormalized data
        for i, param in enumerate(PP_TO_USE):
            unnormalized_data = X[:, i] * (max_vals[param] - min_vals[param]) + min_vals[param]
            self.mean_values[param] = np.mean(unnormalized_data)
            self.std_values[param] = np.std(unnormalized_data)

        # Save the mean and std dev values to a file for later use (pickle)
        with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'), 'wb') as f:
            pickle.dump({'mean_values': self.mean_values, 'std_values': self.std_values}, f)

    def encode_pps(self):
        """
        Encode the given process parameter values into the quantum circuit and run it to get expectation values.

        Args:
            pp_values: List of process parameter values to encode (list)
        Returns:
            None
        """
        # Keep track of how far we have processed, that way if we need to resume we don't have
        # to start from scratch
        # First check if we have saved the status already
        if os.path.exists(os.path.join(self.data_processed_directory, 'encoding_status.pkl')):
            with open(os.path.join(self.data_processed_directory, 'encoding_status.pkl'), 'rb') as f:
                status_data = pickle.load(f)
                train_lines_processed = status_data.get('train_lines_processed', 0)
                val_lines_processed = status_data.get('val_lines_processed', 0)
                test_lines_processed = status_data.get('test_lines_processed', 0)
        else:
            train_lines_processed = 0
            val_lines_processed = 0
            test_lines_processed = 0

        prev_layer_num = None
        data = None
        triggered_indexes = None
        train_set_current_index = 0
        with open(self.train_file, 'r') as f:
            for num_lines_processed, line in enumerate(tqdm.tqdm(f, total=self.train_size, desc="Processing train set", unit="line"), start=1):

                if num_lines_processed < train_lines_processed:
                    continue  # Skip already processed lines

                # Periodically save the status
                if num_lines_processed % 100 == 0:
                    with open(os.path.join(self.data_processed_directory, 'encoding_status.pkl'), 'wb') as status_file:
                        pickle.dump({
                            'train_lines_processed': num_lines_processed,
                            'val_lines_processed': val_lines_processed,
                            'test_lines_processed': test_lines_processed
                        }, status_file)

                layer_num, image_num= map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing train set - Layer {layer_num}")

                    file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                    data, triggered_indexes = compute_all_pp(data)

                idx = triggered_indexes[image_num]

                # Quantumly encode this data row and the previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx-49):idx+1]
                row_data = row_data[PP_TO_USE]

                # Normalize the data so can be used for quantum rotations
                for param in PP_TO_USE:
                    mean = self.mean_values[param]
                    std = self.std_values[param]
                    row_data[param] = 2 * np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

                # Encode each row in the quantum circuit and store the results in the memmap
                quantum_row_data = np.zeros((row_data.shape[0], self.num_qubits*3))
                for i, (_, row) in enumerate(row_data.iterrows()):
                    pp_values = row.tolist()
                    self.assign_pps(pp_values)
                    result = self.run_circuit()
                    quantum_row_data[i] = result
                self.train_mmap[train_set_current_index:train_set_current_index + row_data.shape[0], :] = quantum_row_data
                train_set_current_index += row_data.shape[0]
                self.train_mmap.flush()
        self.train_mmap.flush()

        # Now process the val set
        prev_layer_num = None
        data = None
        triggered_indexes = None
        val_set_current_index = 0
        with open(self.val_file, 'r') as f:
            for num_lines_processed, line in enumerate(tqdm.tqdm(f, total=self.val_size, desc="Processing val set", unit="line"), start=1):

                if num_lines_processed <= val_lines_processed:
                    continue  # Skip already processed lines

                # Periodically save the status
                if num_lines_processed % 100 == 0:
                    with open(os.path.join(self.data_processed_directory, 'encoding_status.pkl'), 'wb') as status_file:
                        pickle.dump({
                            'train_lines_processed': self.train_size,
                            'val_lines_processed': val_lines_processed,
                            'test_lines_processed': test_lines_processed
                        }, status_file)

                layer_num, image_num = map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing val set - Layer {layer_num}")

                    file_path = os.path.join(self.pp_directory,
                                             f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                    data, triggered_indexes = compute_all_pp(data)

                idx = triggered_indexes[image_num]

                # Quantumly encode this data row and the previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx - 49):idx + 1]
                row_data = row_data[PP_TO_USE]

                # Normalize the data so can be used for quantum rotations
                for param in PP_TO_USE:
                    mean = self.mean_values[param]
                    std = self.std_values[param]
                    row_data[param] = 2*np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

                # Encode each row in the quantum circuit and store the results in the memmap
                quantum_row_data = np.zeros((row_data.shape[0], self.num_qubits * 3))
                for i, (_, row) in enumerate(row_data.iterrows()):
                    pp_values = row.tolist()
                    self.assign_pps(pp_values)
                    result = self.run_circuit()
                    quantum_row_data[i] = result
                self.val_mmap[
                    val_set_current_index:val_set_current_index + row_data.shape[0], :] = quantum_row_data
                val_set_current_index += row_data.shape[0]
                self.val_mmap.flush()
        self.val_mmap.flush()

        # Now process the test set
        prev_layer_num = None
        data = None
        triggered_indexes = None
        test_set_current_index = 0
        with open(self.test_file, 'r') as f:
            for num_lines_processed, line in enumerate(tqdm.tqdm(f, total=self.test_size, desc="Processing test set", unit="line"), start=1):

                if num_lines_processed <= test_lines_processed:
                    continue  # Skip already processed lines

                # Periodically save the status
                if num_lines_processed % 100 == 0:
                    with open(os.path.join(self.data_processed_directory, 'encoding_status.pkl'), 'wb') as status_file:
                        pickle.dump({
                            'train_lines_processed': self.train_size,
                            'val_lines_processed': self.val_size,
                            'test_lines_processed': num_lines_processed
                        }, status_file)

                layer_num, image_num = map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"Processing test set - Layer {layer_num}")

                    file_path = os.path.join(self.pp_directory,
                                             f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                    data, triggered_indexes = compute_all_pp(data)

                idx = triggered_indexes[image_num]

                # Quantumly encode this data row and the previous 49 rows for a total of 50 rows
                row_data = data.iloc[max(0, idx - 49):idx + 1]
                row_data = row_data[PP_TO_USE]

                # Normalize the data so can be used for quantum rotations
                for param in PP_TO_USE:
                    mean = self.mean_values[param]
                    std = self.std_values[param]
                    row_data[param] = 2 * np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

                # Encode each row in the quantum circuit and store the results in the memmap
                quantum_row_data = np.zeros_like((row_data.shape[0], self.num_qubits*3))
                for i, (_, row) in enumerate(row_data.iterrows()):
                    pp_values = row.tolist()
                    self.assign_pps(pp_values)
                    result = self.run_circuit()
                    quantum_row_data[i] = result
                self.test_mmap[
                    test_set_current_index:test_set_current_index + row_data.shape[0], :] = quantum_row_data
                test_set_current_index += row_data.shape[0]
                self.test_mmap.flush()
        self.test_mmap.flush()

        # Final flush to ensure all data is written
        self.train_mmap.flush()
        self.val_mmap.flush()
        self.test_mmap.flush()

        print("Processing complete.")
        print("\n\nFind the processed data in:", self.data_processed_directory)

def merge_train_mmaps(num_qubits, split_index=100000):
    train_file_1 = "./process_parameters/train_data_quantum_subset_0_100k.mmap"
    train_file_2 = "./process_parameters/train_data_quantum_subset_100k_plus.mmap"

    train_file_indices = "./process_parameters/train_indices_subset.txt"
    num_train = sum(1 for line in open(train_file_indices))
    print("Number of training samples:", num_train)

    full_mmap = np.memmap(filename="./process_parameters/train_data_quantum_subset_all.mmap",
                            mode='w+',
                            dtype='float32',
                            shape=(num_train * 50, num_qubits*3))

    mmap_1 = np.memmap(filename=train_file_1,
                        mode='r',
                        dtype='float32',
                        shape=(num_train * 50, num_qubits*3))
    mmap_2 = np.memmap(filename=train_file_2,
                        mode='r',
                        dtype='float32',
                        shape=(num_train * 50, num_qubits*3))

    # Extract the data from the two memmaps and combine them into the full memmap
    for i in tqdm.tqdm(range(num_train * 50), desc="Merging train mmaps", unit="row"):
        if i < split_index * 50:
            full_mmap[i, :] = mmap_1[i, :]
        else:
            full_mmap[i, :] = mmap_2[i, :]

    # Final flush to ensure all data is written
    full_mmap.flush()

def get_index_map_subsets():
    """
    Create index map files that map the subset indices to the latent vector indices of the full dataset
    Returns:

    """
    train_file = "./process_parameters/train_indices_subset.txt"
    val_file = "./process_parameters/val_indices_subset.txt"
    test_file = "./process_parameters/test_indices_subset.txt"

    full_train_map_file = "./process_parameters/train_data_index_map.pkl"
    full_val_map_file = "./process_parameters/val_data_index_map.pkl"
    full_test_map_file = "./process_parameters/test_data_index_map.pkl"

    train_map_file = "./process_parameters/train_data_index_map_subset.pkl"
    val_map_file = "./process_parameters/val_data_index_map_subset.pkl"
    test_map_file = "./process_parameters/test_data_index_map_subset.pkl"

    # First do train
    # Read the train_file line by line
    train_map_list = []  # This will map the subset index to the index in the full dataset
    with open(train_file, 'r') as f_subset:
        subset_lines = f_subset.readlines()

    with open(full_train_map_file, 'rb') as f_full:
        full_map = pickle.load(f_full)

    counts = 0
    for subset_line in subset_lines:
        subset_line = subset_line.strip()
        layer_num = int(subset_line.split(',')[0])
        img_num = int(subset_line.split(',')[1])
        if layer_num == 1 or layer_num == 5:
            continue  # Skip layer 1 and 5 since no PP data or meltpool images
        # Now check the full map for this layer_num and img_num
        # Each line of full map is a tuple (layer_num, img_num, full_index)
        while counts < len(full_map):
            full_entry = full_map[counts]
            if full_entry[0] == layer_num and full_entry[1] == img_num:
                train_map_list.append(counts)
                counts += 1
                break
            counts += 1

    # Save the train map of the subset
    with open(train_map_file, 'wb') as f:
        pickle.dump(train_map_list, f)
    print("Train index map subset created.")

    # Now do val
    val_map_list = []  # This will map the subset index to the index in the full dataset
    with open(val_file, 'r') as f_subset:
        subset_lines = f_subset.readlines()
    with open(full_val_map_file, 'rb') as f_full:
        full_map = pickle.load(f_full)

    counts = 0
    for subset_line in subset_lines:
        subset_line = subset_line.strip()
        layer_num = int(subset_line.split(',')[0])
        img_num = int(subset_line.split(',')[1])
        if layer_num == 1 or layer_num == 5:
            continue  # Skip layer 1 and 5 since no PP data or meltpool images
        # Now check the full map for this layer_num and img_num
        # Each line of full map is a tuple (layer_num, img_num, full_index)
        while counts < len(full_map):
            full_entry = full_map[counts]
            if full_entry[0] == layer_num and full_entry[1] == img_num:
                val_map_list.append(counts)
                counts += 1
                break
            counts += 1

    # Save the val map of the subset
    with open(val_map_file, 'wb') as f:
        pickle.dump(val_map_list, f)
    print("Val index map subset created.")

    # Now do test
    test_map_list = []  # This will map the subset index to the index in the full dataset
    with open(test_file, 'r') as f_subset:
        subset_lines = f_subset.readlines()
    with open(full_test_map_file, 'rb') as f_full:
        full_map = pickle.load(f_full)

    counts = 0
    for subset_line in subset_lines:
        subset_line = subset_line.strip()
        layer_num = int(subset_line.split(',')[0])
        img_num = int(subset_line.split(',')[1])
        if layer_num == 1 or layer_num == 5:
            continue  # Skip layer 1 and 5 since no PP data or meltpool images
        # Now check the full map for this layer_num and img_num
        # Each line of full map is a tuple (layer_num, img_num, full_index)
        while counts < len(full_map):
            full_entry = full_map[counts]
            if full_entry[0] == layer_num and full_entry[1] == img_num:
                test_map_list.append(counts)
                counts += 1
                break
            counts += 1

    # Save the test map of the subset
    with open(test_map_file, 'wb') as f:
        pickle.dump(test_map_list, f)
    print("Test index map subset created.")
    print("Index map subsets created.")


if __name__ == "__main__":
    num_pps = len(PP_TO_USE)  # Total number of process parameters to encode
    num_qubits = num_pps + 1
    print("Number of qubits:", num_qubits)

    encoder = PPEncoder2(num_qubits=num_pps+1, num_pps=num_pps, num_blocks=1, pp_directory='./process_parameters/XYPT_commands/')
    encoder.add_parameterized_rotations()

    # Example usage with no data
    # encoder.display_circuit()
    # encoder.assign_pps()

    # start_time = time.time()
    # for i in range(100):
    #     result = encoder.run_circuit()
    # end_time = time.time()
    # print(f"Average time per circuit run: {(end_time - start_time)/100:.4f} seconds")

    # Example usage with data from CSV files
    encoder.encode_pps()

    # merge_train_mmaps(num_qubits)
    # get_index_map_subsets()