import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator

class PPEncoder:

    def __init__(self, num_qubits: int, num_pps: int):
        """
        Initialize the PPEncoder with a quantum circuit and parameters.
        Starts the circuit in a (fixed) random fiducial state.

        Args:
            num_qubits: Number of qubits in the circuit (int)
            num_pps: Number of process parameters to encode (int)
        """
        np.random.seed(42)

        # Initialize the circuit
        self.num_qubits = num_qubits
        self.circuit = QuantumCircuit(num_qubits)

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
        Returns:
            None
        """
        pass

    def assign_pps(self, pp_values: list):
        pass

    def run_circuit(self):
        observables = self.get_observables()
        result = self.estimator.run([(self.circuit, observables, [])]).result()
        print(result[0].data.evs)

    def get_observables(self):
        """
        Generate the list of observables (Pauli operators) for each qubit.
        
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
        Display the quantum circuit.

        Args:
            None

        Returns:
            None
        """
        self.circuit.draw('mpl').show()

if __name__ == "__main__":
    encoder = PPEncoder(num_qubits=32, num_pps=6)
    encoder.display_circuit()
    result = encoder.run_circuit()
