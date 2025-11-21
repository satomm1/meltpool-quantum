import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator

import pandas as pd
import os
import tqdm

PP_NAMES = ['P', 'VX', 'VY', 'V', 'ED']
NUM_LAG = 10

class PPEncoder:

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1):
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
        assert num_pps % (num_qubits - 1) == 0, "Number of process parameters must be a multiple of num_qubits - 1"

        # Initialize the circuit
        self.num_qubits = num_qubits
        self.circuit = QuantumCircuit(num_qubits)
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

    def encode_pps(self):
        """
        Encode the given process parameter values into the quantum circuit and run it to get expectation values.

        Args:
            pp_values: List of process parameter values to encode (list)
        Returns:
            None
        """
        # Get the list of normalized process parameter files
        pp_files = [f for f in os.listdir('./process_parameters/normalized_processed_pp_files') if f.endswith('.csv')]

        all_pp_names = []
        for name in PP_NAMES:
            all_pp_names.append(name)
            for lag in range(NUM_LAG):
                all_pp_names.append(f"{name}_prev_{lag+1}")

        for file in pp_files:
            output_file = os.path.join('./process_parameters/encoded_pp_files', file)
            if os.path.exists(output_file):
                print("Encoded file already exists, skipping:", file)
                continue

            # Load the process parameter data from the CSV file
            pp_data = pd.read_csv(os.path.join('./process_parameters/normalized_processed_pp_files', file))

            pp_encoded_results = []

            # Iterate through each row in the data and encode it
            # for index, row in pp_data.iterrows():
            for index, row in tqdm.tqdm(pp_data.iterrows(), total=pp_data.shape[0], desc=f"Encoding {file}"):
                pp_values = [row[pp_name] for pp_name in all_pp_names]
                self.assign_pps(pp_values)
                result = self.run_circuit()
                pp_encoded_results.append(result)

            # Save the encoded results to a new CSV file
            encoded_df = pd.DataFrame(pp_encoded_results)
            encoded_df.to_csv(output_file, index=False)

            print("Processed and encoded file:", file)
            return

if __name__ == "__main__":
    num_pps = len(PP_NAMES) * (NUM_LAG + 1)  # Total number of process parameters to encode
    encoder = PPEncoder(num_qubits=56, num_pps=num_pps, num_blocks=1)
    encoder.add_parameterized_rotations()

    # Example usage with no data
    # encoder.display_circuit()
    # encoder.assign_pps()
    # result = encoder.run_circuit()

    # Example usage with data from CSV files
    encoder.encode_pps()

