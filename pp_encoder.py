import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector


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
    PPEncoder(num_qubits=4, num_pps=5).display_circuit()