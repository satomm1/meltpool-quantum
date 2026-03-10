from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit_aer.primitives import EstimatorV2 as SimEstimator, SamplerV2 as SimSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler, EstimatorV2 as Estimator
from qiskit_ibm_runtime.options import TwirlingOptions, SamplerOptions
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeTorino

import numpy as np

import os
import pickle
import json
from datetime import datetime, timezone

from utils import compute_expectation_value

class Encoder:
    """
    Create a base encoder class that can be used to encode classical data into quantum states.
    This class will be inherited by specific encoding techniques using different techniques
    and different backends (i.e., simulators or real quantum devices). The base class will define
    the interface for encoding data and will include common methods that can be used by all
    encoders.
    """
    def __init__(self, num_qubits):
        self.num_qubits = num_qubits
        self.circuit = QuantumCircuit(num_qubits)
        self.bc = None  # Bound circuit (circuit after binding parameters to gates)

    def _create_circuit(self):
        """
        Add the gates required to create the quantum circuit for encoding the data.
        This method should be implemented by the specific encoding techniques.
        """
        raise NotImplementedError("The create_circuit method must be implemented by the specific "
                                  "encoding techniques.")

    def run_circuit(self, params_to_encode):
        """
        Encode the classical data into quantum states. This method should be implemented by
        the specific encoding techniques.
        """
        raise NotImplementedError("The encode method must be implemented by the specific encoding "
                                  "techniques.")

    def get_circuit(self):
        """
        Return the quantum circuit with the encoded data.
        """
        return self.circuit

    def bind_parameters(self, params_to_bind):
        """
        Bind the parameters of the circuit to the given values. This method should be called
        before encoding the data, and the parameters should be set to the values corresponding
        to the data to be encoded.
        """
        raise NotImplementedError("The bind_parameters method must be implemented by the specific "
                                  "encoding techniques.")

    def get_bound_circuit(self):
        """
        Return the quantum circuit with the parameters bound to the data values.
        """
        if self.bc is not None:
            return self.bc
        else:
            raise ValueError(
                "The parameters have not been bound to the data values yet. Please call "
                "the encode method first.")

    def display_circuit(self):
        """
        Display the quantum circuit. If the circuit has been bound with parameters, display that
        version, otherwise display the circuit with parameterized gates.
        """
        if self.bc is not None:
            self.bc.draw('mpl').show()
        else:
            self.circuit.draw('mpl').show()


class ProcessParameterEncoder(Encoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits. This
    encoder will use parameterized gates to encode the data into the quantum circuit. This
    encoder is still agnostic to the backend (simulator/real device) and can be used with any
    backend that supports parameterized circuits. The actual simulator/real device functionality
    should be included in a separate class that inherits from this encoder.
    """
    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters"):
        super().__init__(num_qubits)

        # Parameters relevant for the circuit
        self.num_pps = num_pps
        self.num_blocks = num_blocks
        self.alpha = alpha
        self.isotropic = isotropic
        self.merge = merge

        # Directory for saving encoded parameters and other useful information
        self.data_processed_directory = processed_data_directory

        # Verify that the number of process parameters is compatible with the number of qubits
        if isotropic:
            assert num_pps % (num_qubits - 1) == 0, \
                "Number of process parameters must be a multiple of num_qubits - 1"
        else:
            assert num_qubits == np.ceil(num_pps / 3) + 1, \
                "For anisotropic encoding, num_qubits must be adjusted to match num_pps"

        self.alpha_param = None  # Scaling factor for the parameterized gates
        self.rotation_params = None  # Parameters for the rotations (will be a ParameterVector of length num_pps)
        self._create_parameters()  # Create the parameters for the parameterized gates
        self._create_circuit()  # Construct the quantum circuit for encoding the data using the parameterized gates

    def _create_parameters(self):
        """
        Create the parameters for the parameterized gates based on the number of process parameters
        and qubits.
        """
        self.alpha_param = Parameter("alpha")  # Scaling factor
        self.rotation_params = ParameterVector("pp",
                                               length=self.num_pps)  # Parameters for the rotations

    def _prepare_fiducial_state(self):
        """
        Prepare the fiducial state for the encoding.
        These rotations put each qubit in a uniformly random state on the Bloch sphere
        """
        # First see if the fiducial states have been saved
        fiducial_file = (f"fiducial_angles_{'iso' if self.isotropic else ''}{self.num_pps}"
                         f"{'_50' if self.merge else ''}.pkl")
        if os.path.exists(os.path.join(self.data_processed_directory, fiducial_file)):
            with open(os.path.join(self.data_processed_directory, fiducial_file), 'rb') as f:
                angles_data = pickle.load(f)
                theta = angles_data['theta']
                phi = angles_data['phi']
        else:  # If no file exists, generate the fiducial states and save them
            # To sample theta randomly, have to sample z = cos(theta) uniformly from -1 to 1
            # because otherwise the distribution will be biased towards the poles.
            u = np.random.uniform(0, 1, self.num_qubits)
            z = 1 - 2 * u
            theta = np.arccos(z)

            # Sample phi uniformly from 0 to 2pi
            phi = np.random.uniform(0, 2 * np.pi, self.num_qubits)

            # Save the angles for future reference
            with open(os.path.join(self.data_processed_directory, fiducial_file), 'wb') as f:
                pickle.dump({'theta': theta, 'phi': phi}, f)

        # Apply the rotations to initialize the fiducial state
        for i in range(self.num_qubits):
            self.circuit.ry(theta[i], i)
            self.circuit.rz(phi[i], i)

    def _create_circuit(self):
        """
        Create the quantum circuit for encoding the data using parameterized gates. The circuit
        consists of parameterized rotations on each qubit, where the LPBF Process Parameters are
        used to determine the rotation angle. Each pair of adjacent qubits receive RZZ, RYY, RXX
        gates. First, the gates are applied to even-indexed qubit pairs, then odd-indexed qubit
        pairs. This is repeated for the number of blocks specified. The rotation angles are scaled
        by the alpha parameter.
        """
        # Prepare the fiducial state
        self._prepare_fiducial_state()

        # Now apply the parameterized gates
        param_index = 0
        for _ in range(self.num_blocks):
            while param_index < len(self.rotation_params):
                # Iterate through the number of process parameters, only even indices first
                for i in range(0, self.num_qubits, 2):
                    param_index = self._add_circuit_gates(i, param_index)

                # Now iterate through odd indices
                for i in range(1, self.num_qubits, 2):
                    param_index = self._add_circuit_gates(i, param_index)

            param_index = 0  # Reset for next block

    def _add_circuit_gates(self, qubit_index, param_index):
        if qubit_index + 1 >= self.num_qubits:
            # Skip if we are at the last qubit and there is no adjacent qubit to apply gates with
            return param_index

        if self.isotropic:
            param = self.rotation_params[param_index]
            self.circuit.rzz(self.alpha_param * param, qubit_index, qubit_index + 1)
            self.circuit.ryy(self.alpha_param * param, qubit_index, qubit_index + 1)
            self.circuit.rxx(self.alpha_param * param, qubit_index, qubit_index + 1)
            param_index += 1
        else:
            # Anisotropic encoding: use different parameters for each rotation type
            param_rzz = self.rotation_params[param_index]
            if param_index + 1 < len(self.rotation_params):
                param_ryy = self.rotation_params[param_index + 1]
            else:
                param_ryy = 0.0  # Default value if not enough parameters
            if param_index + 2 < len(self.rotation_params):
                param_rxx = self.rotation_params[param_index + 2]
            else:
                param_rxx = 0.0  # Default value if not enough parameters
            self.circuit.rzz(self.alpha_param * param_rzz, qubit_index, qubit_index + 1)
            self.circuit.ryy(self.alpha_param * param_ryy, qubit_index, qubit_index + 1)
            self.circuit.rxx(self.alpha_param * param_rxx, qubit_index, qubit_index + 1)
            param_index += 3
        return param_index

    def _get_observables(self, override_num_qubits=None):
        """
        Generates the list of observables (Pauli Operators) for each qubit. Order of observables is
        X1, Y1, Z1, X2, Y2, Z2, ..., Xn, Yn, Zn for n qubits.
        Returns:
            observables: A list of SparsePauliOp objects representing the Pauli X, Y, Z operators
                        for each qubit.
        """
        observables = []

        if override_num_qubits is not None:
            num_qubits_to_use = override_num_qubits
        else:
            num_qubits_to_use = self.num_qubits
        for qubit in range(self.num_qubits):
            # Compute the local Pauli X/Y/Z for each qubit
            obs_x = SparsePauliOp.from_sparse_list([("X", [qubit], 1)],
                                                   num_qubits=num_qubits_to_use)
            obs_y = SparsePauliOp.from_sparse_list([("Y", [qubit], 1)],
                                                   num_qubits=num_qubits_to_use)
            obs_z = SparsePauliOp.from_sparse_list([("Z", [qubit], 1)],
                                                   num_qubits=num_qubits_to_use)
            observables.extend([obs_x, obs_y, obs_z])

        return observables

    def bind_parameters(self, params_to_bind):
        """
        Bind the parameters of the circuit to the given values. The parameters should be a list of
        values that will be used to set the parameters of the gates. The alpha parameter should
        also be included in the list of parameters, and it should be the first value in the list.
        """
        if len(params_to_bind) != len(self.rotation_params):
            raise ValueError("Parameters length must be equal to the number of rotation parameters")
        param_dict = {self.rotation_params[i]: params_to_bind[i] for i in
                      range(len(self.rotation_params))}
        param_dict[
            self.alpha_param] = self.alpha  # Set to the value specified in the constructor
        self.bc = self.circuit.assign_parameters(param_dict)

    @staticmethod
    def _reformat_parameters(unformatted_parameters):

        if isinstance(unformatted_parameters, np.ndarray) and unformatted_parameters.ndim == 2:
            # If parameters is a 2D numpy array, convert it to a list of lists
            formatted_parameters = unformatted_parameters.tolist()
        elif not isinstance(unformatted_parameters[0], list):
            # If a single set of parameters is passed, convert it to a list of lists
            formatted_parameters = [unformatted_parameters]
        else:
            formatted_parameters = unformatted_parameters
        return formatted_parameters

    def _verify_param_length(self, param_set):
        if len(param_set) != len(self.rotation_params):
            raise ValueError(
                f"Each set of parameters must have the same length as the number of rotation "
                f"parameters in the circuit ({len(self.rotation_params)}).")

    def run_circuit(self, params_to_encode):
        return NotImplementedError(
            "The run_circuit method should be implemented in a separate class that "
            "inherits from this encoder and includes the functionality for running the "
            "circuit on a specific backend (simulator or real device).")


class SimulatorProcessParameterEncoder(ProcessParameterEncoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits and includes
    the functionality for running the circuit on a simulator backend. This class inherits from the
    ProcessParameterEncoder class and implements the run_circuit method to execute the circuit on a
    simulator.
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters",
                 ):
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)
        self.estimator = None
        self._set_up_simulator()
        self.observables = self._get_observables()

    def _set_up_simulator(self):
        """
        Sets up the simulator backend (e.g., Qiskit Aer) for running the circuit. Additionally,
        creates the Estimator object that will be used to execute the circuit and the observables
        for the Estimator.
        """
        # Initialize the simulator using Qiskit Aer EstimatorV2
        run_options = {}
        backend_options = {"method": "matrix_product_state"}
        self.estimator = SimEstimator(options={
            "run_options": run_options,
            "backend_options": backend_options
        })

    def run_circuit(self, params_to_encode):
        """
        Run the circuit using the Estimator and for the given parameters, computes the expectation
        values of the observables. The parameters should be a list of values that will be used to
        set the rotation parameters of the gates.

        Multiple sets of parameters can be passed in a list of lists, where each inner list contains
        the parameter values for a single data point to be encoded and run through the circuit.
        Returns the quantum encoded state (expectation values of the observables) for each set of
        parameters in the list.
        Args:
            params_to_encode: A list of lists, where each inner list contains the parameter values for a
            single data point to be encoded and run through the circuit. The length of each inner
            list should be equal to the number of rotation parameters in the circuit.

        Returns:
            results: A list of lists, where each inner list contains the expectation values of
                     the observables for the corresponding set of parameters in the input list.
        """
        params_to_encode = self._reformat_parameters(params_to_encode)

        results = []
        for param_set in params_to_encode:
            # First ensure the parameters are the correct length
            self._verify_param_length(param_set)

            self.bind_parameters(param_set)  # Bind the parameters to the circuit
            bound_circuit = self.get_bound_circuit()  # Get the bound circuit with parameters set

            # Compute the expectation values of the observables using the Estimator
            result = self.estimator.run([(bound_circuit, self.observables, [])]).result()
            results.append(result[0].data.evs)  # Append the expectation values to the results list
        return results


class NoisySimulatorProcessParameterEncoder(ProcessParameterEncoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits and includes
    the functionality for running the circuit on a simulator backend. This class inherits from the
    ProcessParameterEncoder class and implements the run_circuit method to execute the circuit on a
    simulator.

    This circuit is a noisy version of the SimulatorProcessParameterEncoder, and includes noise
    models to emulate the noise characteristics of a real quantum device.
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters"
                 ):
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)

        self.backend = None
        self.pm = None
        self.estimator = None
        self.observables = None
        self._setup_backend()

        backend_qubits = self.backend.num_qubits
        self.observables = self._get_observables(override_num_qubits=backend_qubits)

    def _setup_backend(self):
        """
        Set up the backend for running the circuit on a real quantum device. This method should
        select an appropriate quantum device from the available options and set up the necessary
        configurations for running the circuit on that device.

        Also sets up the preset pass manager for transpiling the circuit for the real device, which
        can help optimize the circuit for the specific hardware and reduce noise.

        Lastly, creates the SamplerV2 object that will be used to execute the circuit
        and compute the expectation values of the observables based on the raw counts from the
        measurements.
        """
        self.backend = FakeTorino()

        # Preset Pass Manager for transpilation
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=3)

        # SamplerV2 Settings
        # estimator_options = EstimatorOptions()
        self.estimator = Estimator(mode=self.backend)

    def run_circuit(self, params_to_encode):
        """
        Run the circuit using the Estimator and for the given parameters, computes the expectation
        values of the observables. The parameters should be a list of values that will be used to
        set the rotation parameters of the gates.

        Multiple sets of parameters can be passed in a list of lists, where each inner list contains
        the parameter values for a single data point to be encoded and run through the circuit.
        Returns the quantum encoded state (expectation values of the observables) for each set of
        parameters in the list.
        Args:
            params_to_encode: A list of lists, where each inner list contains the parameter values for a
            single data point to be encoded and run through the circuit. The length of each inner
            list should be equal to the number of rotation parameters in the circuit.

        Returns:
            results: A list of lists, where each inner list contains the expectation values of
                     the observables for the corresponding set of parameters in the input list.
        """
        params_to_encode = self._reformat_parameters(params_to_encode)

        results = []
        for param_set in params_to_encode:
            # First ensure the parameters are the correct length
            self._verify_param_length(param_set)

            self.bind_parameters(param_set)
            bound_circuit = self.get_bound_circuit()
            isa_circuit = self.pm.run(bound_circuit)  # Transpile the circuit

            # Compute the expectation values of the observables using the Estimator
            result = self.estimator.run([(isa_circuit, self.observables, [])]).result()

            results.append(result[0].data.evs)  # Append the expectation values to the results list
        return results


class SamplerProcessParameterEncoder(ProcessParameterEncoder):
    """
    A shell class for the sampler based encoder. Serves as a base class for both simulator and
    real quantum computer
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters",
                 ):
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)
        self.sampler = None

    def _prepare_circuit_for_sampling(self, param_set):
        self.bind_parameters(param_set)  # Bind the parameters to the circuit
        bound_circuit = self.get_bound_circuit()  # Get the bound circuit with the parameters set

        x_circuit = bound_circuit.copy()
        y_circuit = bound_circuit.copy()
        z_circuit = bound_circuit.copy()
        for qubit in range(self.num_qubits):
            # X Basis: Apply a Hadamard gate before measurement
            x_circuit.h(qubit)

            # Y Basis: Apply a Sdg gate followed by a Hadamard gate before measurement
            y_circuit.sdg(qubit)
            y_circuit.h(qubit)

        # Add measurements to all circuits
        x_circuit.measure_all()
        y_circuit.measure_all()
        z_circuit.measure_all()

        return x_circuit, y_circuit, z_circuit

    @staticmethod
    def _process_results(job_result):
        """
        Separates out the x_result, y_result, and z_result form each set of parameters and puts the
        counts into a dictionary.

        Args:
            job_result: The results from a Sampler Job

        Returns:
            A list of dictionaries for each set of parameters, where each dictionary contains the
            counts for the x, y, and z observables.
        """
        results = []
        for i in range(0, len(job_result), 3):
            x_result = job_result[i]
            y_result = job_result[i + 1]
            z_result = job_result[i + 2]

            # Extract counts based on the type of object that the results are (may change if using
            # Statevector approach vs SamplerV2 approach)
            if not isinstance(x_result, dict):
                # If using the SamplerV2, the counts will be in a dictionary format
                x_counts = x_result.data.meas.get_counts()
                y_counts = y_result.data.meas.get_counts()
                z_counts = z_result.data.meas.get_counts()
            else:  # The result already holds the counts
                x_counts = x_result
                y_counts = y_result
                z_counts = z_result

            results.append({
                'x_counts': x_counts,
                'y_counts': y_counts,
                'z_counts': z_counts
            })
        return results

    def _compute_expectation_values(self, counts):
        """
        Compute the expectation values of the observables based on the raw counts from the
        measurements. This method can be used to analyze the noise characteristics of the quantum
        device by comparing the expectation values for different sets of parameters and different
        observables.

        Args:
            counts: The raw counts for each measurement outcome, which can be used to compute the
                    expectation values of the observables.
        Returns:
            expectation_values: The computed expectation values for each observable based on the raw
                                counts.
        """
        expectation_values = []
        observables = self._get_observables()
        for i, res in enumerate(counts):
            x_counts = res['x_counts']
            y_counts = res['y_counts']
            z_counts = res['z_counts']

            expected_value = []
            for _, observable in enumerate(observables):
                if observable.paulis[0].to_label().find('X') != -1:
                    counts = x_counts
                elif observable.paulis[0].to_label().find('Y') != -1:
                    counts = y_counts
                elif observable.paulis[0].to_label().find('Z') != -1:
                    counts = z_counts
                else:
                    raise ValueError("Observable must be a Pauli X, Y, or Z operator.")
                expected_value.append(compute_expectation_value(counts, observable))
            expectation_values.append(np.array(expected_value))
        return expectation_values


class SimulatorSamplerProcessParameterEncoder(SamplerProcessParameterEncoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits and includes
    the functionality for running the circuit on a simulator backend. This class inherits from the
    ProcessParameterEncoder class and implements the run_circuit method to execute the circuit on a
    simulator.

    Importantly, this encoder uses the Sampler primitive instead of Estimator, which allows us to
    get the raw counts for each measurement outcome. Results can be used to compute the expectation
    values of the observables and analyze the noise characteristics due to varying numbers of
    shots.
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters",
                 ):
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)
        self._set_up_simulator()

    def _set_up_simulator(self):
        """
        Sets up the simulator backend (e.g., Qiskit Aer) for running the circuit. Additionally,
        creates the Sampler object that will be used to execute the circuit and provide the counts
        of the quantum circuit
        """
        # Initialize the simulator using Qiskit Aer SamplerV2
        run_options = {}
        if self.num_qubits < 20:
            method = "statevector"
        else:
            method = "matrix_product_state"
        backend_options = {"method": method}
        self.sampler = SimSampler(default_shots=4096,
                                  options={
                                      "run_options": run_options,
                                      "backend_options": backend_options
                                  })

    def run_circuit(self, params_to_encode, shots=None):
        """
        Run the circuit using the Sampler and for the given parameters, computes the counts of the
        possible measurement outcomes. The parameters should be a list of values that will be
        used to set the rotation parameters of the gates.

        Multiple sets of parameters can be passed in a list of lists, where each inner list contains
        the parameter values for a single data point to be encoded and run through the circuit.

        Since we are using a Sampler, we have to modify the circuit to include rotations to change
        the measurement basis for each observable, and then explicitly include a measurement of
        all the qubits.
            X Basis: Apply a Hadamard gate before measurement
            Y Basis: Apply a Sdg gate followed by a Hadamard gate before measurement
            Z Basis: No additional gates needed before measurement

        Args:
            params_to_encode: A list of lists, where each inner list contains the parameter values for a
            single data point to be encoded and run through the circuit. The length of each inner
            list should be equal to the number of rotation parameters in the circuit.
            shots: The number of shots to use when running the circuit on the simulator. Can
                        override the default number of shots specified in the Sampler options.

        Returns:
            results: A list of lists, where each inner list contains the counts for each measurement
                        outcome. For each set of process parameters, receive the counts for each
                        observable (X, Y, Z) for each qubit. These counts can then be used to
                        compute the expectation values of the observables.
        """
        params_to_encode = self._reformat_parameters(params_to_encode)

        pub_list = []
        for param_set in params_to_encode:
            # First ensure the parameters are the correct length
            self._verify_param_length(param_set)

            # Prepare the circuits for each observable by adding the necessary gates to change the
            # measurement basis
            x_circuit, y_circuit, z_circuit = self._prepare_circuit_for_sampling(param_set)

            # Combine the circuits into a single list for the Sampler
            pub_list.append(x_circuit)
            pub_list.append(y_circuit)
            pub_list.append(z_circuit)

        # Now that all circuits have been compiled into a single list, we can run them together
        # in a single job to reduce overhead time
        if shots is not None:
            # Override the default number of shots if specified in the method call
            job = self.sampler.run(pub_list, shots=shots)
        else:
            # Use the default number of shots specified in the Sampler options
            job = self.sampler.run(pub_list)
        job_result = job.result()

        # Now separate the results for each x/y/z observable and for each set of parameters
        results = self._process_results(job_result)

        return results


class NoisySimulatorSamplerProcessParameterEncoder(SamplerProcessParameterEncoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits and includes
    the functionality for running the circuit on a simulator backend. This class inherits from the
    ProcessParameterEncoder class and implements the run_circuit method to execute the circuit on a
    simulator.

    Importantly, this encoder uses the Sampler primitive instead of Estimator, which allows us to
    get the raw counts for each measurement outcome. Results can be used to compute the expectation
    values of the observables and analyze the noise characteristics due to varying numbers of
    shots.
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters",
                 ):
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)
        self.backend = None  # The backend for running the circuit on a fake backen with noise
        self.pm = None  # The preset pass manager for transpiling the circuit
        self.sampler = None
        self._setup_backend()

    def _setup_backend(self, num_shots=4096):
        """
        Set up the backend for running the circuit on a real quantum device. This method should
        select an appropriate quantum device from the available options and set up the necessary
        configurations for running the circuit on that device.

        Also sets up the preset pass manager for transpiling the circuit for the real device, which
        can help optimize the circuit for the specific hardware and reduce noise.

        Lastly, creates the SamplerV2 object that will be used to execute the circuit
        and compute the expectation values of the observables based on the raw counts from the
        measurements.

        Args:
            num_shots: The number of shots to use when running the circuit on the real device. This
                            determines how many times the circuit will be executed to
        """
        self.backend = FakeTorino()

        # Preset Pass Manager for transpilation
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=3)

        # SamplerV2 Settings
        sampler_options = SamplerOptions(default_shots=num_shots)
        self.sampler = Sampler(mode=self.backend, options=sampler_options)

    def _set_up_simulator(self):
        """
        Sets up the simulator backend (e.g., Qiskit Aer) for running the circuit. Additionally,
        creates the Sampler object that will be used to execute the circuit and provide the counts
        of the quantum circuit
        """
        # Initialize the simulator using Qiskit Aer SamplerV2
        run_options = {}
        if self.num_qubits < 20:
            method = "statevector"
        else:
            method = "matrix_product_state"
        backend_options = {"method": method}
        self.sampler = SimSampler(default_shots=4096,
                                  options={
                                      "run_options": run_options,
                                      "backend_options": backend_options
                                  })

    def run_circuit(self, params_to_encode, shots=None):
        """
        Run the circuit using the Sampler and for the given parameters, computes the counts of the
        possible measurement outcomes. The parameters should be a list of values that will be
        used to set the rotation parameters of the gates.

        Multiple sets of parameters can be passed in a list of lists, where each inner list contains
        the parameter values for a single data point to be encoded and run through the circuit.

        Since we are using a Sampler, we have to modify the circuit to include rotations to change
        the measurement basis for each observable, and then explicitly include a measurement of
        all the qubits.
            X Basis: Apply a Hadamard gate before measurement
            Y Basis: Apply a Sdg gate followed by a Hadamard gate before measurement
            Z Basis: No additional gates needed before measurement

        Args:
            params_to_encode: A list of lists, where each inner list contains the parameter values for a
            single data point to be encoded and run through the circuit. The length of each inner
            list should be equal to the number of rotation parameters in the circuit.
            shots: The number of shots to use when running the circuit on the simulator. Can
                        override the default number of shots specified in the Sampler options.

        Returns:
            results: A list of lists, where each inner list contains the counts for each measurement
                        outcome. For each set of process parameters, receive the counts for each
                        observable (X, Y, Z) for each qubit. These counts can then be used to
                        compute the expectation values of the observables.
        """
        params_to_encode = self._reformat_parameters(params_to_encode)

        pub_list = []
        for param_set in params_to_encode:
            # First ensure the parameters are the correct length
            self._verify_param_length(param_set)

            # Prepare the circuits for each observable by adding the necessary gates to change the
            # measurement basis
            x_circuit, y_circuit, z_circuit = self._prepare_circuit_for_sampling(param_set)

            # Transpile the circuits for the real device using the preset pass manager to optimize
            # for the hardware
            x_isa_circuit = self.pm.run(x_circuit)
            y_isa_circuit = self.pm.run(y_circuit)
            z_isa_circuit = self.pm.run(z_circuit)

            # Combine the circuits into a single list for the Sampler
            pub_list.append(x_isa_circuit)
            pub_list.append(y_isa_circuit)
            pub_list.append(z_isa_circuit)

        # Now that all circuits have been compiled into a single list, we can run them together
        # in a single job to reduce overhead time
        if shots is not None:
            # Override the default number of shots if specified in the method call
            job = self.sampler.run(pub_list, shots=shots)
        else:
            # Use the default number of shots specified in the Sampler options
            job = self.sampler.run(pub_list)
        job_result = job.result()

        # Now separate the results for each x/y/z observable and for each set of parameters
        results = self._process_results(job_result)

        exp_val = self._compute_expectation_values(results)
        return exp_val

class QuantumComputerProcessParameterEncoder(SamplerProcessParameterEncoder):
    """
    A specific encoder that encodes classical data using parameterized quantum circuits and includes
    the functionality for running the circuit on a real quantum device. This class inherits from the
    ProcessParameterEncoder class and implements the run_circuit method to execute the circuit on a
    real device.

    Because we are interested in noise from the Q.C., we use a sampler to achieve the raw counts
    of different measurement outcomes, which can be used to compute the expectation values of the
    observables
    """

    def __init__(self, num_qubits, num_pps, num_blocks=1, alpha=1.0, isotropic=True, merge=False,
                 processed_data_directory="process_parameters",
                 save_directory="quantum_results",
                 api_key_file="apikey.json",
                 backend_name='ibm_torino',
                 fake=True
                 ):
        """
        Args:
            num_qubits: The number of qubits in the quantum circuit.
            num_pps: The number of process parameters to encode.
            num_blocks: The number of blocks of parameterized gates to apply in the circuit.
            alpha: The scaling factor for the rotation angles of the parameterized gates.
            isotropic: Whether to use the same parameters for the RZZ, RYY, RXX gates (isotropic
                        encoding) or different parameters for each gate (anisotropic encoding).
            merge: Whether multiple sets of parameters are merged and encoded together.
            processed_data_directory: The directory where the processed data (e.g., encoded
                        parameters, fiducial states) will be saved.
            api_key_file: The file containing the API key for accessing the real quantum device.
            backend_name: The name of the backend to use for running the circuit. If None, the least
                        busy backend will be selected automatically.
            fake: Whether to use a fake backend for testing purposes. If True, the code will run on
                        a fake backend instead of a real quantum device, which can be useful for
                        development and testing without consuming real QPU resources.
        """
        super().__init__(num_qubits, num_pps, num_blocks, alpha, isotropic, merge,
                         processed_data_directory)
        self.fake = fake  # Flag to indicate whether to use a fake backend for testing purposes
        self.save_dir = save_directory  # Directory for saving results from the quantum device
        self.api_key_file = api_key_file
        self.api_key_name = os.path.splitext(os.path.basename(api_key_file))[0]
        self.default_num_shots = None

        self.service = None
        self.backend = None  # The backend for running the circuit on a real quantum device
        self.pm = None  # The preset pass manager for transpiling the circuit for the real device
        self._setup_account(api_key_file)
        self._setup_backend(backend_name=backend_name)

    def _setup_account(self, api_key_file):
        """
        Set up the account for accessing the real quantum device. This method should handle the
        authentication process using the provided API key file and set up the necessary
        credentials for accessing the quantum device.
        Args:
            api_key_file: The file containing the API key for accessing the real quantum device.
        """
        if not self.fake:
            # Only need to set this up if we are using the real quantum device. If using a fake
            # backend, we can skip this step.
            try:
                with open(api_key_file, 'r') as f:
                    apikey_data = json.load(f)
                api_key = apikey_data['apikey']
                crn = apikey_data['CRN']
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"API key file '{api_key_file}' not found. Please create the file with your "
                    f"IBM Quantum API key.")

            # Save the account (only need to do this once)
            QiskitRuntimeService.save_account(token=api_key, overwrite=True, region='us-east',
                                              instance=crn
                                              )
            self.service = QiskitRuntimeService()

    def _setup_backend(self, backend_name=None, num_shots=4096):
        """
        Set up the backend for running the circuit on a real quantum device. This method should
        select an appropriate quantum device from the available options and set up the necessary
        configurations for running the circuit on that device.

        Also sets up the preset pass manager for transpiling the circuit for the real device, which
        can help optimize the circuit for the specific hardware and reduce noise.

        Lastly, creates the SamplerV2 object that will be used to execute the circuit
        and compute the expectation values of the observables based on the raw counts from the
        measurements.

        Args:
            backend_name: The name of the backend to use for running the circuit. If None, the least
            busy backend will be selected automatically.
            num_shots: The number of shots to use when running the circuit on the real device. This
                            determines how many times the circuit will be executed to
        """
        if self.fake:
            self.backend = FakeTorino()
        else:
            if self.service is None:
                raise ValueError(
                    "The account has not been set up yet. Please call the _setup_account method "
                    "first.")

            if backend_name:
                self.backend = self.service.backend(backend_name)
                print("Using backend:", self.backend.name)
            else:
                # Get the least busy backend
                self.backend = self.service.least_busy(operational=True, simulator=False,
                                                       min_num_qubits=self.num_qubits)
                print("Using least busy backend:", self.backend.name)

        # Preset Pass Manager for transpilation
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=3)

        # SamplerV2 Settings
        self.default_num_shots = num_shots
        twirling_options = TwirlingOptions(enable_gates=True)
        sampler_options = SamplerOptions(default_shots=num_shots, twirling=twirling_options)
        self.sampler = Sampler(mode=self.backend, options=sampler_options)

    def run_circuit(self, params_to_encode, shots=None):
        """
        Run the circuit using the Sampler and for the given parameters, computes the expectation
        values of the observables. The parameters should be a list of values that will be used to
        set the rotation parameters of the gates.

        Multiple sets of parameters can be passed in a list of lists, where each inner list contains
        the parameter values for a single data point to be encoded and run through the circuit.
        Returns the quantum encoded state (expectation values of the observables) for each set of
        parameters in the list.

        If multiple sets of parameters are passed, the different circuit executions will be combined
        into a single job to reduce QPU overhead time

        Since we are using a Sampler, we have to modify the circuit to include rotations to change
        the measurement basis for each observable, and then explicitly include a measurement of
        all the qubits.
            X Basis: Apply a Hadamard gate before measurement
            Y Basis: Apply a Sdg gate followed by a Hadamard gate before measurement
            Z Basis: No additional gates needed before measurement
        Args:
            params_to_encode: A list of lists, where each inner list contains the parameter values for a
                        single data point to be encoded and run through the circuit. The length of
                        each inner list should be equal to the number of rotation parameters in the
                        circuit.
            shots: The number of shots to use when running the circuit on the real device. Can
                        override the default number of shots specified in the Sampler options.
        Returns:
            results: A list of dicts, where each inner dict contains the counts for each measurement
                        outcome. For each set of process parameters, receive the counts for each
                        observable (X, Y, Z) for each qubit. These counts can then be used to
                        compute the expectation values of the observables.
        """
        params_to_encode = self._reformat_parameters(params_to_encode)

        pub_list = []
        for param_set in params_to_encode:
            # First ensure the parameters are the correct length
            self._verify_param_length(param_set)

            # Prepare the circuits for each observable by adding the necessary gates to change the
            # measurement basis
            x_circuit, y_circuit, z_circuit = self._prepare_circuit_for_sampling(param_set)

            # Transpile the circuits for the real device using the preset pass manager to optimize
            # for the hardware
            x_isa_circuit = self.pm.run(x_circuit)
            y_isa_circuit = self.pm.run(y_circuit)
            z_isa_circuit = self.pm.run(z_circuit)

            # Combine the circuits into a single list for the Sampler
            pub_list.append(x_isa_circuit)
            pub_list.append(y_isa_circuit)
            pub_list.append(z_isa_circuit)

        # Add a user input validation step to ensure that we should actually use some QPU resources
        user_input = input(
            f"You are about to run {len(params_to_encode)} sets of parameters on the real "
                           f"quantum device, which will consume QPU resources. You are going to use "
                           f"the\r\n\r\n-----{self.backend.name}-----\r\n\r\nbackend. Do you want "
                           f"to proceed? (y/n): ")
        if user_input.lower() != 'y':
            print("Aborting the execution on the real quantum device.")
            return None

        # Now that all circuits have been compiled into a single list, we can run them together
        # in a single job to reduce overhead time
        if shots is not None:
            # Override the default number of shots if specified in the method call
            job = self.sampler.run(pub_list, shots=shots)
            shots_used = shots
        else:
            job = self.sampler.run(
                pub_list)  # Use the default number of shots specified in the Sampler options
            shots_used = self.default_num_shots
        print("Job ID:", job.job_id())
        job_result = job.result()

        # Now separate the results for each x/y/z observable and for each set of parameters
        encoding_results = self._process_results(job_result)

        if True:  # not self.fake:
            # Don't save if using fake backend
            self._save_results(
                encoding_results,
                params_to_encode,
                job.job_id(),
                datetime.now(timezone.utc).isoformat(),
                self.backend.name,
                shots_used
            )  # Save the results to a file for future reference
        return encoding_results

    def _save_results(self, results_to_save, params_to_save, job_id, job_timestamp_utc,
                      backend_name, num_shots):
        """
        Save results to a file for future reference. This includes the raw counts for each
        observable for each set of parameters, which can be used to compute the expectation
        values and analyze the noise characteristics of the quantum device
        Args:
            results_to_save: The results to be saved, which should include the raw counts for each
                        observable for each set of parameters.
            params_to_save: The corresponding parameters for each set of results, which can be used to
                            analyze the relationship between the process parameters and the noise
                            characteristics of the quantum device.
            job_id: The ID of the job that was run on the quantum device, which can be used for
                        tracking and reference purposes. The save file will be named with the job ID
            job_timestamp_utc: ISO-8601 UTC timestamp string indicating when the job metadata was
                        saved after completion.
            backend_name: Name of the backend used to run the job.
            num_shots: Number of shots used for the job.
        Returns:
            None
        """
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        save_file = f"{job_id}.json"
        save_path = os.path.join(self.save_dir, save_file)

        # Save the results and parameters in a JSON file
        with open(save_path, 'w') as f:
            json.dump({
                'parameters': params_to_save,
                'results': results_to_save,
                'job_time_utc': job_timestamp_utc,
                'api_key_name': self.api_key_name,
                'backend_name': backend_name,
                'num_shots': num_shots
            }, f, indent=4)


if __name__ == "__main__":
    # Example usage of the SimulatorProcessParameterEncoder
    num_qubits_in_circuit = 11
    num_pps_in_circuit = 10
    encoder = SimulatorProcessParameterEncoder(num_qubits=num_qubits_in_circuit,
                                               num_pps=num_pps_in_circuit, num_blocks=1,
                                               alpha=1.0, isotropic=True, merge=False)

    noisy_encoder = NoisySimulatorProcessParameterEncoder(num_qubits=num_qubits_in_circuit,
                                                          num_pps=num_pps_in_circuit,
                                                          num_blocks=1, alpha=1.0, isotropic=True,
                                                          merge=False)

    # Example set of parameters to encode (length should be equal to num_pps)
    np.random.seed(42)
    parameter1 = np.random.uniform(0, 1, num_pps_in_circuit).tolist()
    parameter2 = np.random.uniform(0, 1, num_pps_in_circuit).tolist()
    parameters = [parameter1, parameter2]  # Combine the parameter sets into a list

    print('-' * 50 + "Estimator Results" + '-' * 50)
    estimator_results = encoder.run_circuit(parameters)
    for estimator_result in estimator_results:
        print("Expectation values of observables for set:\r\n", estimator_result)

    sampler_encoder = NoisySimulatorSamplerProcessParameterEncoder(num_qubits=num_qubits_in_circuit,
                                                                   num_pps=num_pps_in_circuit,
                                                                   num_blocks=1,
                                                                   alpha=1.0, isotropic=True,
                                                                   merge=False)
    sampler_results = sampler_encoder.run_circuit(parameters)

    print('-' * 50 + "Sampler Results" + '-' * 50)
    for sampler_result in sampler_results:
        print("Expectation values of observables for set:\r\n", sampler_result)

    # Now use the QuantumComputerProcessParameterEncoder to run on a real device
    quantum_encoder = QuantumComputerProcessParameterEncoder(num_qubits=num_qubits_in_circuit,
                                                             num_pps=num_pps_in_circuit,
                                                             num_blocks=1, alpha=1.0,
                                                             isotropic=True, merge=False,
                                                             fake=True)
    quantum_results = quantum_encoder.run_circuit(parameters)
    # TODO: Convert the raw counts in quantum_results to expectation values and print those instead for easier comparison with the simulator results
    print('-' * 50 + "Quantum Computer Results" + '-' * 50)
    for quantum_result in quantum_results:
        print("Expectation values of observables for set (Real):\r\n", quantum_result)
