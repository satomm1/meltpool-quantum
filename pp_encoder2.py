import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator

import pandas as pd
import os
import tqdm
import time
import pickle
import argparse

from utils import *

class PPEncoder2:

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1,
                 pp_directory: str = './process_parameters/XYPT_commands/',
                 data_processed_directory: str = './process_parameters/',
                 mmap_names: str = 'subset7_50',
                 merge_together: bool = True,
                 resume: bool = True,
                 isotropic: bool = True,
                 add_more: bool = False):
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
        self.mmap_names = mmap_names
        self.resume = resume
        self.merge_together = merge_together
        self.num_qubits = int(num_qubits)

        # Assert that the number of pp is a multiple of num_qubits-1
        if isotropic:
            assert num_pps % (num_qubits - 1) == 0, "Number of process parameters must be a multiple of num_qubits - 1"
        else:
            assert num_qubits == np.ceil(num_pps / 3) + 1, \
                "For anisotropic encoding, num_qubits must be adjusted to match num_pps"

        self.pp_directory = pp_directory
        self.pp_files = [f for f in os.listdir(pp_directory) if f.endswith('.csv')]
        self.num_files = len(self.pp_files)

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
        self.get_subsets_of_data(percent=0.75, add_more=add_more)

        # Size of dataset = number of rows in the files
        self.train_size = sum(1 for line in open(self.train_file))
        self.val_size = sum(1 for line in open(self.val_file))
        self.test_size = sum(1 for line in open(self.test_file))

        if self.merge_together:
            dataset_multiple = 1  # Merge all data points into single encoding
        else:
            dataset_multiple = 50  # Each data point consists of 50 rows
        # Create or load the numpy arrays or memmaps where encoded data will be stored
        self.create_load_datafiles(dataset_multiple)

        # Get mean/std values for the process parameters
        self.mean_values = None
        self.std_values = None
        self.compute_mean_std_values()

        # Initialize the circuit
        self.num_pps = int(num_pps)
        self.alpha = alpha
        self.is_isotropic = isotropic
        self.circuit = None
        self.bc = None
        self.alpha_param = None
        self.estimator = None
        self.parameters = None
        self.init_circuit()  # Initialize the quantum circuit and backend
        self.perform_fiducial_init()  # Initialize the fiducial state

    def init_circuit(self):
        """
        Initialize the quantum circuit and estimator backend.
        """
        self.circuit = QuantumCircuit(self.num_qubits)
        self.bc = None  # Placeholder for the bound circuit
        self.alpha_param = Parameter("α")  # Scaling factor for angle rotations

        # Initialize the simulator using Aer's Estimator V2
        run_options = {}
        backend_options = {"method": "matrix_product_state"}
        self.estimator = Estimator(options={
            "run_options": run_options,
            "backend_options": backend_options
        })

        # Establish the parameters
        self.parameters = ParameterVector("pp", length=self.num_pps)

    def perform_fiducial_init(self):
        """
        Initialize the fiducial state of the qubits
        These rotations put each qubit in a uniformly random state on the Bloch sphere
        """
        # Always perform the sampling to allow for reproducibility

        # To sample theta randomly, have to sample z = cos(theta) uniformly from -1 to 1
        # because otherwise the distribution will be biased towards the poles.
        u = np.random.uniform(0, 1, self.num_qubits)

        # Sample phi uniformly from 0 to 2pi
        phi = np.random.uniform(0, 2 * np.pi, self.num_qubits)
        # First see if we have stored the random angles already
        # The fiducial angle file depends on the encoding paramters (merged/isotropic/num_pps)
        fiducial_file = f"fiducial_angles_{'iso' if self.is_isotropic else ''}{self.num_pps}{'_50' if self.merge_together else ''}.pkl"
        if os.path.exists(os.path.join(self.data_processed_directory, fiducial_file)):
            with open(os.path.join(self.data_processed_directory, fiducial_file), 'rb') as f:
                angles_data = pickle.load(f)
                theta = angles_data['theta']
                phi = angles_data['phi']
        else:
            # Compute the theta from random z sampling
            z = 1 - 2 * u
            theta = np.arccos(z)

            # Save the angles for future reference
            with open(os.path.join(self.data_processed_directory, fiducial_file), 'wb') as f:
                pickle.dump({'theta': theta, 'phi': phi}, f)

        # Actually apply the rotations to initialize the fiducial state
        for i in range(self.num_qubits):
            self.circuit.ry(theta[i], i)
            self.circuit.rz(phi[i], i)

    def compute_mean_std_values(self):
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

    def create_load_datafiles(self, dataset_multiple):
        if self.resume:
            if self.merge_together:
                try:
                    self.train_array = np.load(os.path.join(self.data_processed_directory, f'train_data_quantum_{self.mmap_names}.npy'))
                    if self.train_array.shape[0] != int(self.train_size * dataset_multiple):
                        # We need to add more rows to allow for the increased dataset size
                        additional_rows = np.zeros((int(self.train_size * dataset_multiple) - self.train_array.shape[0], int(self.num_qubits*3)), dtype=np.float32)
                        self.train_array = np.vstack((self.train_array, additional_rows))
                except FileNotFoundError:
                    self.train_array = np.zeros((int(self.train_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)
                try:
                    self.val_array = np.load(os.path.join(self.data_processed_directory, f'val_data_quantum_{self.mmap_names}.npy'))
                    if self.val_array.shape[0] != int(self.val_size * dataset_multiple):
                        # We need to add more rows to allow for the increased dataset size
                        additional_rows = np.zeros((int(self.val_size * dataset_multiple) - self.val_array.shape[0], int(self.num_qubits*3)), dtype=np.float32)
                        self.val_array = np.vstack((self.val_array, additional_rows))
                except FileNotFoundError:
                    self.val_array = np.zeros((int(self.val_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)
                    np.save(os.path.join(self.data_processed_directory, f'val_data_quantum_{self.mmap_names}.npy'), self.val_array)
                try:
                    self.test_array = np.load(os.path.join(self.data_processed_directory, f'test_data_quantum_{self.mmap_names}.npy'))
                    if self.test_array.shape[0] != int(self.test_size * dataset_multiple):
                        # We need to add more rows to allow for the increased dataset size
                        additional_rows = np.zeros((int(self.test_size * dataset_multiple) - self.test_array.shape[0], int(self.num_qubits*3)), dtype=np.float32)
                        self.test_array = np.vstack((self.test_array, additional_rows))
                except FileNotFoundError:
                    self.test_array = np.zeros((int(self.test_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)
                    np.save(os.path.join(self.data_processed_directory, f'test_data_quantum_{self.mmap_names}.npy'), self.test_array)
            else:  # files are big so use mmaps
                mode = 'r+'  # Resume existing memmaps
                # Check the memmaps actually exist
                try:
                    self.train_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'train_data_quantum_{self.mmap_names}.mmap'),
                                                mode=mode,
                                                dtype='float32',
                                                shape=(int(self.train_size * dataset_multiple), int(num_qubits*3)))
                    print("Train shape: ", (int(self.train_size * dataset_multiple), int(num_qubits*3)))
                    self.val_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'val_data_quantum_{self.mmap_names}.mmap'),
                                                mode=mode,
                                                dtype='float32',
                                                shape=(int(self.val_size * dataset_multiple), int(num_qubits*3)))
                    self.test_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'test_data_quantum_{self.mmap_names}.mmap'),
                                                mode=mode,
                                                dtype='float32',
                                                shape=(int(self.test_size * dataset_multiple), int(num_qubits*3)))
                except FileNotFoundError:
                    raise FileNotFoundError("One of train/val/test memmap file not found. Cannot resume.")
        else:  # Start from scratch
            # Ensure user wants to do this because the following will overwrite existing memmaps
            print(f"Preparing to create new arrays for train/val/test sets with name: {self.mmap_names}")
            user_input = input("Are you sure you want to overwrite existing memmaps? (y/n): ")
            if user_input.lower() != 'y':
                print("Operation cancelled by user.")
                exit(0)
            print("Creating memmaps...")

            if self.merge_together:
                self.train_array = np.zeros((int(self.train_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)
                self.val_array = np.zeros((int(self.val_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)
                self.test_array = np.zeros((int(self.test_size * dataset_multiple), int(num_qubits*3)), dtype=np.float32)

                # Save the arrays to npy files
                np.save(os.path.join(self.data_processed_directory, f'train_data_quantum_{self.mmap_names}.npy'), self.train_array)
                np.save(os.path.join(self.data_processed_directory, f'val_data_quantum_{self.mmap_names}.npy'), self.val_array)
                np.save(os.path.join(self.data_processed_directory, f'test_data_quantum_{self.mmap_names}.npy'), self.test_array)
            else: # File is big so use memmaps
                # Create memmaps for quantum train/val/test datasets
                mode = 'w+'
                self.train_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'train_data_quantum_{self.mmap_names}.mmap'),
                                            mode=mode,
                                            dtype='float32',
                                            shape=(int(self.train_size * dataset_multiple), int(num_qubits*3)))
                self.val_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'val_data_quantum_{self.mmap_names}.mmap'),
                                          mode=mode,
                                          dtype='float32',
                                          shape=(int(self.val_size * dataset_multiple), int(num_qubits*3)))
                self.test_mmap = np.memmap(filename=os.path.join(self.data_processed_directory, f'test_data_quantum_{self.mmap_names}.mmap'),
                                           mode=mode,
                                           dtype='float32',
                                           shape=(int(self.test_size * dataset_multiple), int(num_qubits*3)))

    def get_subsets_of_data(self, percent=0.2, add_more=False):
        """
        Since time to encode will be long for this dataset, use a smaller subset for testing.

        Args:
            percent: Percentage of data to use for subset (float)
            add_more: If True, will add more data to existing subset files (bool)
        Returns:
            None
        """
        original_train_size = sum(1 for line in open(self.full_train_file))
        original_val_size = sum(1 for line in open(self.full_val_file))
        original_test_size = sum(1 for line in open(self.full_test_file))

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
        selected_lines = sorted(selected_lines, key=lambda x: (int(x.split(',')[0]), int(x.split(',')[1])))  # Sort the lines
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
        new_selected_lines = np.random.choice(available_lines, size=additional_size, replace=False)
        new_selected_lines = sorted(new_selected_lines, key=lambda x: (int(x.split(',')[0]), int(x.split(',')[1])))  # Sort the lines
        with open(subset_file, 'a') as f:
            f.writelines(new_selected_lines)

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

                    if self.is_isotropic:
                        param = self.parameters[param_index]
                        self.circuit.rzz(self.alpha_param*param, i, i+1)
                        self.circuit.ryy(self.alpha_param*param, i, i+1)
                        self.circuit.rxx(self.alpha_param*param, i, i+1)
                        param_index += 1
                    else:
                        # Anisotropic encoding: use different parameters for each rotation type
                        param_rzz = self.parameters[param_index]
                        if param_index + 1 < len(self.parameters):
                            param_ryy = self.parameters[param_index + 1]
                        else:
                            param_ryy = 0.0  # Default value if not enough parameters
                        if param_index + 2 < len(self.parameters):
                            param_rxx = self.parameters[param_index + 2]
                        else:
                            param_rxx = 0.0  # Default value if not enough parameters
                        self.circuit.rzz(self.alpha_param*param_rzz, i, i+1)
                        self.circuit.ryy(self.alpha_param*param_ryy, i, i+1)
                        self.circuit.rxx(self.alpha_param*param_rxx, i, i+1)
                        param_index += 3

                # Now iterate through odd indices
                for i in range(1, self.num_qubits, 2):
                    if i+1 >= self.num_qubits:
                        break

                    if self.is_isotropic:
                        param = self.parameters[param_index]
                        self.circuit.rzz(self.alpha_param*param, i, i+1)
                        self.circuit.ryy(self.alpha_param*param, i, i+1)
                        self.circuit.rxx(self.alpha_param*param, i, i+1)
                        param_index += 1
                    else:
                        # Anisotropic encoding: use different parameters for each rotation type
                        param_rzz = self.parameters[param_index]
                        if param_index +1 < len(self.parameters):
                            param_ryy = self.parameters[param_index + 1]
                        else:
                            param_ryy = 0.0  # Default value if not enough parameters
                        if param_index +2 < len(self.parameters):
                            param_rxx = self.parameters[param_index + 2]
                        else:
                            param_rxx = 0.0  # Default value if not enough parameters
                        self.circuit.rzz(self.alpha_param*param_rzz, i, i+1)
                        self.circuit.ryy(self.alpha_param*param_ryy, i, i+1)
                        self.circuit.rxx(self.alpha_param*param_rxx, i, i+1)
                        param_index += 3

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

    def process_set(self, set: str, num_already_processed, current_index, status_data):
        """
        Process the specified dataset (train, val, or test) by encoding the process parameters
        into the quantum circuit and storing the results in the corresponding memmap.

        Args:
            set: Dataset to process ('train', 'val', or 'test') (str)
        """
        if set not in ['train', 'val', 'test']:
            raise ValueError("Invalid dataset specified. Choose from 'train', 'val', or 'test'.")

        if set == 'train':
            file_to_process = self.train_file
            size_to_process = self.train_size
            if self.merge_together:
                array_to_use = self.train_array
            else:
                array_to_use = self.train_mmap
        elif set == 'val':
            file_to_process = self.val_file
            size_to_process = self.val_size
            if self.merge_together:
                array_to_use = self.val_array
            else:
                array_to_use = self.val_mmap
        else:  # test
            file_to_process = self.test_file
            size_to_process = self.test_size
            if self.merge_together:
                array_to_use = self.test_array
            else:
                array_to_use = self.test_mmap

        prev_layer_num = None
        data = None
        triggered_indexes = None
        with open(file_to_process, 'r') as f:
            for num_lines_processed, line in enumerate(tqdm.tqdm(f, total=size_to_process, desc=f"Processing {set} set", unit="line"), start=1):

                if num_lines_processed <= num_already_processed:
                    continue  # Skip already processed lines

                layer_num, image_num= map(int, line.strip().split(','))

                if layer_num == 1 or layer_num == 5:
                    continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

                if layer_num != prev_layer_num:
                    prev_layer_num = layer_num
                    print(f"\r\nProcessing {set} set - Layer {layer_num}")

                    file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                    data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                    data, triggered_indexes = compute_all_pp(data)

                idx = triggered_indexes[image_num]
                row_data = self.extract_row_data(data, idx, PP_TO_USE)

                # Encode each row in the quantum circuit and store the results in the memmap
                quantum_row_data = np.zeros((row_data.shape[0], self.num_qubits*3))
                for i, row in enumerate(row_data):
                    pp_values = row.tolist()
                    self.assign_pps(pp_values)
                    result = self.run_circuit()
                    quantum_row_data[i] = result

                array_to_use[current_index:current_index + row_data.shape[0], :] = quantum_row_data
                current_index += row_data.shape[0]

                # Periodically save the status
                if num_lines_processed % 100 == 0:
                    status_data[f'{set}_lines_processed'] = num_lines_processed
                    status_data[f'{set}_current_index'] = current_index
                    with open(os.path.join(self.data_processed_directory, f'encoding_status_{self.mmap_names}.pkl'), 'wb') as status_file:
                        pickle.dump(status_data, status_file)
                    # save the array to npy file as well
                    if self.merge_together:
                        np.save(os.path.join(self.data_processed_directory, f'{set}_data_quantum_{self.mmap_names}.npy'), array_to_use)
                    else:  # flush the memmap
                        array_to_use.flush()

        # Final save of status after processing the entire set
        status_data[f'{set}_lines_processed'] = size_to_process
        status_data[f'{set}_current_index'] = current_index
        with open(os.path.join(self.data_processed_directory, f'encoding_status_{self.mmap_names}.pkl'), 'wb') as status_file:
            pickle.dump(status_data, status_file)
        # save the final array as well
        if self.merge_together:
            np.save(os.path.join(self.data_processed_directory, f'{set}_data_quantum_{self.mmap_names}.npy'), array_to_use)
        else:
            array_to_use.flush()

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
        if os.path.exists(os.path.join(self.data_processed_directory, f'encoding_status_{self.mmap_names}.pkl')) and self.resume:
            with open(os.path.join(self.data_processed_directory, f'encoding_status_{self.mmap_names}.pkl'), 'rb') as f:
                status_data = pickle.load(f)
                train_lines_processed = status_data.get('train_lines_processed', 0)
                val_lines_processed = status_data.get('val_lines_processed', 0)
                test_lines_processed = status_data.get('test_lines_processed', 0)
                train_current_index = status_data.get('train_current_index', 0)
                val_current_index = status_data.get('val_current_index', 0)
                test_current_index = status_data.get('test_current_index', 0)
        else:
            train_lines_processed = 0
            val_lines_processed = 0
            test_lines_processed = 0
            train_current_index = 0
            val_current_index = 0
            test_current_index = 0
            status_data = {
                'train_lines_processed': 0,
                'val_lines_processed': 0,
                'test_lines_processed': 0,
                'train_current_index': 0,
                'val_current_index': 0,
                'test_current_index': 0
            }

        # Now process the train/val/test sets
        self.process_set('train', train_lines_processed, train_current_index, status_data)
        self.process_set('val', val_lines_processed, val_current_index, status_data)
        self.process_set('test', test_lines_processed, test_current_index, status_data)

        print("Processing complete.")
        print("\n\nFind the processed data in:", self.data_processed_directory)

    def extract_row_data(self, data, idx, pps_to_use):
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
        row_data = row_data[pps_to_use]

        # Normalize the data so can be used for quantum rotations
        for param in pps_to_use:
            mean = self.mean_values[param]
            std = self.std_values[param]
            row_data[param] = 2 * np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

        if self.merge_together:
            # Merge all 50 rows into a single encoding by flattening the data
            # We keep the same data next to each other (i.e. first all P values, then all dX values, etc.)
            row_data = row_data.values.flatten(order='F').reshape(1, -1)
        else:
            # Change to numpy array for easier indexing later
            row_data = row_data.values
        return row_data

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
                test_map_list.append(counts)
                counts += 1
                break
            counts += 1

    # Save the test map of the subset
    with open(test_map_file, 'wb') as f:
        pickle.dump(test_map_list, f)
    print("Test index map subset created.")
    print("Index map subsets created.")

class PPEncoder:

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1,
                 isotropic: bool = True, merge_together: bool = True):
        """
        Initialize the PPEncoder with a quantum circuit and parameters.
        Starts the circuit in a (fixed) random fiducial state.

        Args:
            num_qubits: Number of qubits in the circuit (int)
            num_pps: Number of process parameters to encode (int)
            alpha: Scaling factor for angle rotations (float)
            seed: Random seed for reproducibility (int)
            num_blocks: Number of times to repeat the full parameterized rotation sequence (int)
        Returns:
            None
        """
        np.random.seed(seed)
        self.num_blocks = num_blocks

        # Assert that the number of pp is a multiple of num_qubits-1
        if isotropic:
            assert num_pps % (num_qubits - 1) == 0, "Number of process parameters must be a multiple of num_qubits - 1"
        else:
            assert num_qubits == np.ceil(num_pps / 3) + 1, "For anisotropic encoding, num_qubits must be adjusted to match num_pps"


        if merge_together:
            dataset_multiple = 1  # Merge all data points into single encoding
        else:
            dataset_multiple = 50  # Each data point consists of 50 rows

        # Load existing mean and std dev values
        with open(os.path.join('./process_parameters/pp_mean_std_values.pkl'), 'rb') as f:
            mean_std_data = pickle.load(f)
            self.mean_values = mean_std_data['mean_values']
            self.std_values = mean_std_data['std_values']

        # Initialize the circuit
        self.num_qubits = int(num_qubits)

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
        self.is_isotropic = isotropic

        subset_train_size = 165377
        subset_val_size = 20672
        subset_test_size = 20672

        self.full_train_file = "./process_parameters/train_indices.txt"
        self.full_val_file = "./process_parameters/val_indices.txt"
        self.full_test_file = "./process_parameters/test_indices.txt"

        # Initialize the fiducial state of the qubits
        # These rotations put each qubit in a uniformly random state on the Bloch sphere
        fiducial_file = f"fiducial_angles_{'iso' if isotropic else ''}{num_pps}{'_50' if merge_together else ''}.pkl"
        with open(os.path.join("./process_parameters/", fiducial_file), 'rb') as f:
            angles_data = pickle.load(f)
            theta = angles_data['theta']
            phi = angles_data['phi']

        # Actually apply the rotations to initialize the fiducial state
        for i in range(self.num_qubits):
            self.circuit.ry(theta[i], i)
            self.circuit.rz(phi[i], i)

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
                    if i + 1 >= self.num_qubits:
                        break

                    if self.is_isotropic:
                        param = self.parameters[param_index]
                        self.circuit.rzz(self.alpha_param * param, i, i + 1)
                        self.circuit.ryy(self.alpha_param * param, i, i + 1)
                        self.circuit.rxx(self.alpha_param * param, i, i + 1)
                        param_index += 1
                    else:
                        # Anisotropic encoding: use different parameters for each rotation type
                        param_rzz = self.parameters[param_index]
                        if param_index + 1 < len(self.parameters):
                            param_ryy = self.parameters[param_index + 1]
                        else:
                            param_ryy = 0.0  # Default value if not enough parameters
                        if param_index + 2 < len(self.parameters):
                            param_rxx = self.parameters[param_index + 2]
                        else:
                            param_rxx = 0.0  # Default value if not enough parameters
                        self.circuit.rzz(self.alpha_param * param_rzz, i, i + 1)
                        self.circuit.ryy(self.alpha_param * param_ryy, i, i + 1)
                        self.circuit.rxx(self.alpha_param * param_rxx, i, i + 1)
                        param_index += 3

                # Now iterate through odd indices
                for i in range(1, self.num_qubits, 2):
                    if i + 1 >= self.num_qubits:
                        break

                    if self.is_isotropic:
                        param = self.parameters[param_index]
                        self.circuit.rzz(self.alpha_param * param, i, i + 1)
                        self.circuit.ryy(self.alpha_param * param, i, i + 1)
                        self.circuit.rxx(self.alpha_param * param, i, i + 1)
                        param_index += 1
                    else:
                        # Anisotropic encoding: use different parameters for each rotation type
                        param_rzz = self.parameters[param_index]
                        if param_index + 1 < len(self.parameters):
                            param_ryy = self.parameters[param_index + 1]
                        else:
                            param_ryy = 0.0  # Default value if not enough parameters
                        if param_index + 2 < len(self.parameters):
                            param_rxx = self.parameters[param_index + 2]
                        else:
                            param_rxx = 0.0  # Default value if not enough parameters
                        self.circuit.rzz(self.alpha_param * param_rzz, i, i + 1)
                        self.circuit.ryy(self.alpha_param * param_ryy, i, i + 1)
                        self.circuit.rxx(self.alpha_param * param_rxx, i, i + 1)
                        param_index += 3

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

class EncoderVerifier:

    def __init__(self, encoder: PPEncoder, set='train', merge_together: bool = True, name: str = "subset7_50", num_qubits: int = 118):
        self.merge_together = merge_together

        self.train_file = "./process_parameters/train_indices_subset.txt"
        self.train_size = sum(1 for line in open(self.train_file))

        self.val_file = "./process_parameters/val_indices_subset.txt"
        self.val_size = sum(1 for line in open(self.val_file))

        self.test_file = "./process_parameters/test_indices_subset.txt"
        self.test_size = sum(1 for line in open(self.test_file))

        # Load the trained data memmap
        if merge_together:
            train_npy_file = f"./process_parameters/train_data_quantum_{name}.npy"
            self.train_array = np.load(train_npy_file)

            val_npy_file = f"./process_parameters/val_data_quantum_{name}.npy"
            self.val_array = np.load(val_npy_file)

            test_npy_file = f"./process_parameters/test_data_quantum_{name}.npy"
            self.test_array = np.load(test_npy_file)
        else:
            train_mmap_file = f"./process_parameters/train_data_quantum_{name}.mmap"
            self.train_array = np.memmap(filename=train_mmap_file,
                                        mode='r',
                                        dtype='float32',
                                        shape=(self.train_size * 50, num_qubits * 3))
            print("Verifier train shape: ", (self.train_size * 50, num_qubits * 3))

            val_mmap_file = f"./process_parameters/val_data_quantum_{name}.mmap"
            self.val_array = np.memmap(filename=val_mmap_file,
                                      mode='r',
                                      dtype='float32',
                                      shape=(self.val_size * 50, num_qubits * 3))

            test_mmap_file = f"./process_parameters/test_data_quantum_{name}.mmap"
            self.test_array = np.memmap(filename=test_mmap_file,
                                       mode='r',
                                       dtype='float32',
                                       shape=(self.test_size * 50, num_qubits * 3))

        with open(os.path.join('./process_parameters/pp_mean_std_values.pkl'), 'rb') as f:
            mean_std_data = pickle.load(f)
            self.mean_values = mean_std_data['mean_values']
            self.std_values = mean_std_data['std_values']

        # Count number of layer 1 entries so that we can subtract
        with open(self.train_file, 'r') as f:
            self.num_layer1_entries_train = sum(1 for line in f if line.startswith('1,'))
        with open(self.val_file, 'r') as f:
            self.num_layer1_entries_val = sum(1 for line in f if line.startswith('1,'))
        with open(self.test_file, 'r') as f:
            self.num_layer1_entries_test = sum(1 for line in f if line.startswith('1,'))

        self.encoder = encoder

    def verify_encoding(self, training_number: int, set='train') -> bool:
        """
        Verify the training_number of the training set by re-encoding the process parameters
        and comparing to the stored quantum encoded data.

        Args:
            training_number: Index of the training sample to verify (int)

        Returns:
            bool: True if the re-encoded data matches the stored data within a tolerance, False otherwise
        """
        # Extract the layer num and image number
        if set == 'train':
            with open(self.train_file, 'r') as f:
                lines = f.readlines()
                line = lines[training_number].strip()
        elif set == 'val':
            with open(self.val_file, 'r') as f:
                lines = f.readlines()
                line = lines[training_number].strip()
        else:  # test
            with open(self.test_file, 'r') as f:
                lines = f.readlines()
                line = lines[training_number].strip()
        layer_num = int(line.split(',')[0])
        image_num = int(line.split(',')[1])

        if layer_num == 1 or layer_num == 5:
            raise ValueError("Layer 1 and 5 do not have process parameter data.")

        # Load the process parameter data for this layer
        pp_file = f"./process_parameters/XYPT_commands/T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv"
        data = pd.read_csv(pp_file, names=['X', 'Y', 'P', 'T'])
        data, triggered_indexes = compute_all_pp(data)
        idx = triggered_indexes[image_num]

        # Extract the 50 rows of process parameters leading up to this image
        row_data = data.iloc[max(0, idx-49):idx+1]
        row_data = row_data[PP_TO_USE]

        # Normalize the data
        for param in PP_TO_USE:
            mean = self.mean_values[param]
            std = self.std_values[param]
            row_data[param] = 2 * np.pi * np.tanh((row_data[param] - mean) / std / 3)  # 3-sigma normalization

        # Change to numpy array for easier indexing later
        row_data = row_data.values

        # Re-encode the data using the encoder
        if self.merge_together:
            self.encoder.assign_pps(row_data.flatten(order='F').tolist())
        else:
            self.encoder.assign_pps(row_data[-1, :].tolist())  # Only encode the last row
        re_encoded_data = self.encoder.run_circuit()

        # Extract the stored encoded data
        if set == 'train':
            if self.merge_together:
                stored_data = self.train_array[training_number - self.num_layer1_entries_train, :]
            else:
                stored_data = self.train_array[(training_number - self.num_layer1_entries_train) * 50 : (training_number - self.num_layer1_entries_train + 1) * 50 , :]
                stored_data = stored_data[-1, :]  # Only compare the last row
        elif set == 'val':
            if self.merge_together:
                stored_data = self.val_array[training_number - self.num_layer1_entries_val, :]
            else:
                stored_data = self.val_array[(training_number - self.num_layer1_entries_val) * 50: (training_number - self.num_layer1_entries_val + 1) * 50, :]
                stored_data = stored_data[-1, :]  # Only compare the last row
        else:  # test
            if self.merge_together:
                stored_data = self.test_array[training_number - self.num_layer1_entries_test, :]
            else:
                stored_data = self.test_array[(training_number - self.num_layer1_entries_test) * 50: (training_number - self.num_layer1_entries_test + 1) * 50, :]
                stored_data = stored_data[-1, :]  # Only compare the last row

        # Compare the re-encoded data to the stored data
        if np.allclose(re_encoded_data, stored_data, atol=1e-5):
            print(f"Training sample {training_number} verified successfully.")
            return True
        else:
            print(f"Training sample {training_number} verification failed.")
            return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Parameter Quantum Encoder")
    parser.add_argument('--encode', action='store_true', help="Encode the process parameters into quantum circuits")
    args = parser.parse_args()

    isotropic = False
    merge = True
    num_pps = 7
    add_more = True

    if num_pps == 7:
        PP_TO_USE = PP_TO_USE_7
    elif num_pps == 10:
        PP_TO_USE = PP_TO_USE_10
    else:
        raise ValueError("num_pps must be either 7 or 10")

    if merge:
        num_pps = len(PP_TO_USE)*50  # Total number of process parameters to encode
    else:
        num_pps = len(PP_TO_USE)

    num_qubits = get_number_of_qubits(num_pps, isotropic)
    subset_name = f"subset{'iso' if isotropic else ''}{len(PP_TO_USE)}{"_50" if merge else ""}"
    print(f"Subset Name: {subset_name}")

    encoder = PPEncoder2(num_qubits=num_qubits, num_pps=num_pps, num_blocks=1, pp_directory='./process_parameters/XYPT_commands/', resume=True,
                         merge_together=merge, isotropic=isotropic, mmap_names=subset_name, add_more=add_more)
    encoder.add_parameterized_rotations()

    # Example usage with no data
    # encoder.display_circuit()
    # encoder.assign_pps()

    # Example usage with data from CSV files
    if args.encode:
        print("Starting encoding process...")
        encoder.encode_pps()

    # merge_train_mmaps(num_qubits)
    # get_index_map_subsets()

    # Test the data encodings
    encoder = PPEncoder(num_qubits=num_qubits, num_pps=num_pps, num_blocks=1, isotropic=isotropic, merge_together=merge)
    encoder.add_parameterized_rotations()
    # encoder.display_circuit()

    verifier = EncoderVerifier(encoder, num_qubits=num_qubits, merge_together=merge, name=subset_name)
    
    # Set seed
    # np.random.seed(8878)
    print("evaluating train")
    random_indices = [439, 10000, 20000, 40000, 160000, 165376, 165377, 165378, 250000, 300000, 379700, 379800]
    for idx in random_indices:
        verifier.verify_encoding(idx, set='train')

    print("evaluating val/test")
    random_indices = [439, 10000, 20000, 20670]
    for idx in random_indices:
        verifier.verify_encoding(idx, set='val')
        verifier.verify_encoding(idx, set='test')
