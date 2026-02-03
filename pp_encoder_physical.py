from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator

import json
import os
import pickle
import argparse

from pp_encoder2 import PPEncoder2
from utils import *

class PPEncoderPhysical(PPEncoder2):
    """
    This class provides the functionality to encode process parameters using a real
    IBM quantum computer. The class extends the PPEncoder class and overrides methods
    to run the quantum circuit on IBM Quantum backends (rather than a local simulator).

    Since quantum computation time is expensive and limited, this class also provides
    functionality to select the classical inputs and save the quantum encodings to disk,
    so that they can be reused later without needing to rerun the quantum circuits.
    """

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1,
                 pp_directory: str = './process_parameters/XYPT_commands/',
                 data_processed_directory: str = './process_parameters/',
                 mmap_names: str = 'subset7_50',
                 merge_together: bool = True,
                 resume: bool = True,
                 isotropic: bool = True,
                 pps_to_process_file = './process_parameters/test_indices_real.txt'):
        """
        Initialize the PPEncoderPhysical with a quantum circuit and parameters.
        Starts the circuit in the physical ground state |0...0>.

        Args:
            num_qubits: Number of qubits in the circuit (int)
            num_pps: Number of process parameters to encode (int)
            alpha: Scaling factor for angle rotations (float)
            seed: Random seed for reproducibility (int)
            num_blocks: Number of times to repeat the full parameterized rotation sequence (int)
            pp_directory: Directory containing process parameter CSV files (str)
            data_processed_directory: Directory to save processed encoded data (str)
            mmap_names: Name identifier for the encoded data files (str)
            merge_together: Whether to merge multiple process parameters into a single encoding (bool)
            resume: Whether to resume from existing encoded data file (bool)
            isotropic: Whether to use isotropic encoding (bool)
            pps_to_process_file: txt file containing list of process parameters to encode (layer_num, image_num) (str)
        Returns:
            None
        """
        # Here we don't want to initialize the superclass, since the circuit setup is slightly different for
        # the physical quantum computer

        np.random.seed(seed)
        self.num_blocks = num_blocks
        self.mmap_names = mmap_names
        self.resume = resume
        self.merge_together = merge_together

        # Assert that the number of pp is a multiple of num_qubits-1
        if isotropic:
            assert num_pps % (num_qubits - 1) == 0, "Number of process parameters must be a multiple of num_qubits - 1"
        else:
            assert num_qubits == np.ceil(num_pps / 3) + 1, \
                "For anisotropic encoding, num_qubits must be adjusted to match num_pps"

        self.pp_directory = pp_directory
        self.pp_files = [f for f in os.listdir(pp_directory) if f.endswith('.csv')]
        self.num_files = len(self.pp_files)

        self.load_pps_to_process(pps_to_process_file)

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
        self.train_size = sum(1 for _ in open(self.train_file))
        self.val_size = sum(1 for _ in open(self.val_file))
        self.test_size = sum(1 for _ in open(self.test_file))

        if self.merge_together:
            dataset_multiple = 1  # Merge all data points into single encoding
        else:
            dataset_multiple = 50  # Each data point consists of 50 rows

        # Because so few data points will be encoded, we can just create a dictionary and save the
        # encoded values to disk using pickle
        self.encoded_data = dict()  # The vehicle for holding the data, key = (layer_num, image_num)
        self.datafile_path = os.path.join(self.data_processed_directory, f"test_data_quantum_real_{self.mmap_names}.pkl")
        self.create_load_datafiles(dataset_multiple)

        # Get mean/std values for the process parameters
        self.mean_values = None
        self.std_values = None
        self.compute_mean_std_values()

        # Initialize the circuit
        self.num_qubits = int(num_qubits)
        self.num_pps = int(num_pps)
        self.alpha = alpha
        self.is_isotropic = isotropic
        self.circuit = None
        self.bc = None
        self.alpha_param = None
        self.backend = None
        self.pm = None  # Preset pass manager for transpilation
        self.parameters = None
        self.init_circuit()  # Initialize the quantum circuit and backend
        self.perform_fiducial_init()  # Initialize the fiducial state of the qubits

    def init_circuit(self):
        """
        Initialize the quantum circuit, transpiler, and sets up the IBM Quantum backend.
        """
        self.circuit = QuantumCircuit(self.num_qubits)
        self.bc = None  # Placeholder for the bound circuit
        self.alpha_param = Parameter("α")  # Scaling factor for angle rotations

        # Load the API Key (apikey.json)
        try:
            with open('apikey.json', 'r') as f:
                apikey_data = json.load(f)
            api_key = apikey_data['apikey']
        except FileNotFoundError:
            raise FileNotFoundError("API key file 'apikey.json' not found. Please create the file with your IBM Quantum API key.")

        # Save the account (only need to do this once)
        QiskitRuntimeService.save_account(token=api_key, overwrite=True, region='us-east',
                                          instance="crn:v1:bluemix:public:quantum-computing:us-east:a/0d940a59b3684541bae050f33af15f99:98ac63b0-7a49-4808-9605-7245b2a0dae5::"
                                          )

        # Initialize backend simulator using IBM Runtime's Estimator V2
        service = QiskitRuntimeService()
        self.backend = service.least_busy(operational=True, simulator=False, min_num_qubits=self.num_qubits)
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=1)

        # Establish the parameters
        self.parameters = ParameterVector("pp", length=num_pps)

    def create_load_datafiles(self, dataset_multiple):
        """
        The number of encoded data points is so small that we just save them within a python dictionary (unlike the
        memory maps or npy files needed for the much larger datasets from simulation).
        """
        if self.resume:  # File should already exist, so just load it
            try:
                with open(self.datafile_path, 'rb') as f:
                    self.encoded_data = pickle.load(f)
            except FileNotFoundError:
                print(f"Data file {self.datafile_path} not found. Starting with empty dataset.")
                self.encoded_data = dict()
        else:  # Create a new datafile
            # Ensure user really wants to start from scratch
            confirm = input(f"Are you sure you want to create a new data file at {self.datafile_path}? This will overwrite any existing data. (Y/N): ")
            if confirm.lower() != 'y':
                print("Aborting data file creation.")
                print("To resume from existing data file, run with the --resume flag.")
                exit(0)

            # Test to see if file already exists
            if os.path.exists(self.datafile_path):
                print(f"Warning: Data file {self.datafile_path} already exists and will be overwritten.")
                confirm2 = input("Are you absolutely sure you want to overwrite it? (Y/N): ")
                if confirm2.lower() != 'y':
                    print("Aborting data file creation.")
                    exit(0)

            self.encoded_data = dict()
            with open(self.datafile_path, 'wb') as f:
                pickle.dump(self.encoded_data, f)
            print("Created new data file for encoded data at", self.datafile_path)

    def load_pps_to_process(self, pps_to_process_file):
        """
        Load the list of (layer_num, image_num) tuples specifying which process parameters to encode.

        Args:
            pps_to_process_file: Path to the file containing the list of process parameters to encode (str)
        """
        self.pps_to_process = []
        with open(pps_to_process_file, 'r') as f:
            for line in f:
                layer_num, image_num = map(int, line.strip().split(','))
                self.pps_to_process.append((layer_num, image_num))

    def show_transpiled_circuit(self):
        """
        Display the transpiled quantum circuit for the assigned backend.

        Returns:
            None
        """
        if self.bc is None:
            self.assign_pps()  # Assign random values if none assigned yet

        isa_circuit = self.pm.run(self.bc)
        isa_circuit.draw('mpl', fold=150).show()

    def run_circuit(self):
        """
        Run the quantum circuit with the assigned process parameters and return the expectation values
        for the observables.

        Returns:
            Expectation values for each observable (list)
        """
        if self.bc is None:
            self.assign_pps()  # Assign random values if none assigned yet

        observables = self.get_observables()

        isa_circuit = self.pm.run(self.bc)
        isa_observables = [observable.apply_layout(isa_circuit.layout) for observable in observables]

        print("About to use IBM Quantum Resources...")
        perform_quantum = input("Are you sure you want to continue? (Y/N): ")
        if perform_quantum.lower() != 'y':
            print("Aborting quantum execution.")
            return None

        # Create the Estimator and run the circuit
        estimator = Estimator(mode=self.backend)
        estimator.options.twirling.enable_gates = True  # Enable Pauli Twirling for error mitigation
        estimator.options.resilience.measure_mitigation = True  # Enable TREX for measurement error mitigation
        job = estimator.run([(isa_circuit, isa_observables)])
        print("Job ID:", job.job_id())
        result = job.result()[0]
        print("Expectation values:", result.data.evs)

        return result.data.evs

    def encode_pps(self, num_to_encode=1):
        """
        Encode process parameters and save them to the self.encoded_data dictionary.
        Checks which process parameters have already been encoded and processes the next num_to_encode
        process parameters

        Returns:
            None
        """
        num_encoded = 0

        # First we check to see what is the next (layer_num, image_num) to process (that we haven't processed yet)
        for layer_num, image_num in self.pps_to_process:
            if layer_num == 1 or layer_num == 5:
                continue  # Skip layer 1 since no PP data and layer 5 since no meltpool images

            if (layer_num, image_num) in self.encoded_data:
                continue  # Don't reprocess data that we already have

            print(f"Processing Layer {layer_num} Image {image_num}")
            data_file_path = os.path.join(self.pp_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
            data = pd.read_csv(data_file_path, names=['X', 'Y', 'P', 'T'])
            data, triggered_indexes = compute_all_pp(data)
            idx = triggered_indexes[image_num]
            row_data = self.extract_row_data(data, idx, PP_TO_USE)

            # Encode each row in the quantum circuit and store the results in the dictionary
            quantum_row_data = np.zeros((row_data.shape[0], self.num_qubits * 3))
            for i, row in enumerate(row_data):
                pp_values = row.tolist()
                self.assign_pps(pp_values)
                result = self.run_circuit()
                quantum_row_data[i] = result
            self.encoded_data[(layer_num, image_num)] = quantum_row_data

            # Save the data dictionary each time to ensure we never lose the data
            with open(self.datafile_path, 'wb') as f:
                pickle.dump(self.encoded_data, f)

            print(f"Updated encodings saved to {self.datafile_path}")
            num_encoded += 1
            if num_encoded >= num_to_encode:
                return


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Encode Process Parameters using IBM Q. Computer.")
    parser.add_argument('--isotropic', action='store_true', help='Use isotropic encoding if set, else anisotropic.')
    parser.add_argument('--merge', action='store_true', help='Merge multiple process parameters into single encoding if set.')
    parser.add_argument('--num_pps', type=int, choices=[7, 10], default=10, help='Number of process parameters to use (7 or 10).')
    parser.add_argument('--num_to_encode', type=int, default=1, help='Number of process parameter sets to encode.')
    parser.add_argument('--resume', action='store_true', help='Resume from existing encoded data file if set.')
    args = parser.parse_args()

    isotropic = args.isotropic
    merge = args.merge
    num_pps = args.num_pps

    if num_pps == 7:
        PP_TO_USE = PP_TO_USE_7
    elif num_pps == 10:
        PP_TO_USE = PP_TO_USE_10
    else:
        raise ValueError("num_pps must be either 7 or 10")

    subset_name = f"subset{'iso' if isotropic else ''}{num_pps}{"_50" if merge else ""}"

    if merge:
        num_pps = len(PP_TO_USE)*50  # Total number of process parameters to encode
    else:
        num_pps = len(PP_TO_USE)
    print(f"Input size to quantum circuit: {num_pps}")

    num_qubits = get_number_of_qubits(num_pps, isotropic)
    print(f"Output size from quantum circuit: {num_qubits*3}")

    encoder = PPEncoderPhysical(num_qubits=num_qubits, num_pps=num_pps, num_blocks=1,
                                isotropic=isotropic, merge_together=merge,
                                mmap_names=subset_name,
                                pp_directory='./process_parameters/XYPT_commands/',
                                resume=args.resume)
    encoder.add_parameterized_rotations()

    # Example usage with no data
    # encoder.display_circuit()  # Show parameterized circuit
    # encoder.show_transpiled_circuit()  # Show transpiled circuit

    # Encode process parameters and save to files
    encoder.encode_pps(num_to_encode=args.num_to_encode)