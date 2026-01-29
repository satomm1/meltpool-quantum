import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator

import json

from pp_encoder import PPEncoder

PP_NAMES = ['P', 'VX', 'VY', 'V', 'ED']
NUM_LAG = 10

class PPEncoderPhysical(PPEncoder):

    def __init__(self, num_qubits: int, num_pps: int, alpha: float = 1.0, seed: int = 42, num_blocks: int = 1):
        """
        Initialize the PPEncoderPhysical with a quantum circuit and parameters.
        Starts the circuit in the physical ground state |0...0>.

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

        # Load the API Key (apikey.json)
        with open('apikey.json', 'r') as f:
            apikey_data = json.load(f)
        api_key = apikey_data['apikey']

        # Save the account (only need to do this once)
        QiskitRuntimeService.save_account(token=api_key, overwrite=True, region='us-east',
                                          instance="crn:v1:bluemix:public:quantum-computing:us-east:a/0d940a59b3684541bae050f33af15f99:98ac63b0-7a49-4808-9605-7245b2a0dae5::"
                                            )

        # Initialize backend simulator using IBM Runtime's Estimator V2
        service = QiskitRuntimeService()
        self.backend = service.least_busy(operational=True, simulator=False, min_num_qubits=num_qubits)
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=1)
        # self.estimator = Estimator(mode=backend)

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

    def show_transpiled_circuit(self):
        """
        Display the transpiled quantum circuit for the assigned backend.

        Args:
            None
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

        Args:
            None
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


if __name__ == "__main__":
    num_pps = len(PP_NAMES) * (NUM_LAG + 1)  # Total number of process parameters to encode
    encoder = PPEncoderPhysical(num_qubits=56, num_pps=num_pps, num_blocks=1)
    # encoder.add_parameterized_rotations()
    #
    # # Example usage with no data
    # # encoder.display_circuit()
    # encoder.assign_pps()
    # result = encoder.run_circuit()
    # print(result)