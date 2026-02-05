from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator

from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import os
import time
import pickle

from utils import *
PP_TO_USE = PP_TO_USE_10

class ClusterParameters:
    """
    Takes the process parameters and applies K-Means clustering to group similar patterns.
    If process parameters can be well clustered, then we can reduce the number of
    quantum encodings that need to be performed.
    """

    def __init__(self, xypt_directory, pp_directory, max_samples=1630000):
        self.xypt_directory = xypt_directory  # Location of the XYPT data files
        self.pp_directory = pp_directory  # Location of the process parameters files
        self.max_samples = max_samples  # Maximum number of samples to process
        self.data = np.zeros((max_samples, len(PP_TO_USE)))  # Preallocate data array

        self._load_process_parameters()

    def cluster(self, n_clusters=10000, save=True):
        """
        Applies K-Means clustering to the loaded process parameters.

        Args:
            n_clusters: Number of clusters to form (int)
        Returns:
            KMeans object after fitting the data
        """
        if self.data is None:
            raise ValueError("No data loaded. Please load process parameters first.")

        print(f"\r\nClustering {self.data.shape[0]} samples into {n_clusters} clusters...")
        t1 = time.time()
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, verbose=1)
        kmeans.fit(self.data)
        t2 = time.time()
        print(f"Clustering completed in {t2 - t1:.2f} seconds.")

        # Save the KMeans Model
        if save:
            model_path = os.path.join(self.pp_directory, f"kmeans_{n_clusters}_clusters.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(kmeans, f)
            print(f"KMeans model saved to {model_path}")

        return kmeans

    def evaluate_clustering(self, kmeans):
        """
        Evaluates the clustering performance by inspecting the difference
        between cluster centers and the data points.

        Args:
            kmeans: Fitted KMeans object
        Returns:

        """

        # Randomly sample 500000 data points from self.data to evaluate
        sample_indices = np.random.choice(self.data.shape[0], size=500000, replace=False)
        sample_data = self.data[sample_indices, :]

        distances = kmeans.transform(sample_data)

        # Plot histogram of distances to closest cluster center
        closest_distances = np.min(distances, axis=1)
        plt.hist(closest_distances, bins=50)
        plt.title("Histogram of Distances to Closest Cluster Center")
        plt.xlabel("Distance")
        plt.ylabel("Frequency")
        plt.show()

    def _load_process_parameters(self):
        """
        Looks at the subset of samples and loads the corresponding process parameters.

        Returns:
            None
        """
        # Read the txt file containing layer_num,image_num for the subset of samples
        subset_file = os.path.join(self.pp_directory, "train_indices_subset.txt")
        subset = np.loadtxt(subset_file, dtype=int, delimiter=",")

        prev_layer_num = None
        data = None
        triggered_indexes = None
        data_index = 0
        for layer_num, image_num in subset:

            if layer_num == 1 or layer_num == 5:
                continue  # Skip layers 1 and 5

            if layer_num != prev_layer_num:
                prev_layer_num = layer_num
                print(f"\r\nProcessing Layer {layer_num}")

                file_path = os.path.join(self.xypt_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
                data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

                data, triggered_indexes = compute_all_pp(data)

            idx = triggered_indexes[image_num]
            row_data = self._extract_row_data(data, idx, PP_TO_USE)

            self.data[data_index:data_index + row_data.shape[0], :] = row_data
            data_index += row_data.shape[0]

            if data_index >= self.data.shape[0]:
                print(f"\r\nReached maximum of {self.max_samples} samples for clustering.")
                return  # Only process  samples for clustering

    def _extract_row_data(self, data, idx, pps_to_use, subsample=10):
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
        row_data = row_data[pps_to_use].values

        # Randomly subsample "subsample" rows from the 50 rows
        if row_data.shape[0] > subsample:
            selected_indices = np.random.choice(row_data.shape[0], subsample, replace=False)
            row_data = row_data[selected_indices, :]
        return row_data

class EncodeClusters:
    """
    Encodes the cluster centers into quantum circuits for further processing.
    """

    def __init__(self, kmeans_path, num_blocks=1, data_processed_directory="./process_parameters/", alpha=1.0):
        with open(kmeans_path, 'rb') as f:
            kmeans = pickle.load(f)
        self.cluster_centers = kmeans.cluster_centers_

        self.data_processed_directory = data_processed_directory

        # Encoding parameters
        self.num_pps = 10
        self.num_qubits = 11
        self.num_blocks = num_blocks

        # Preallocate array for encoded clusters
        self.encoded_clusters = np.zeros((self.kmeans.n_clusters, self.num_qubits * 3), dtype=np.float32)

        # Get mean/std values for the process parameters
        self.mean_values = None
        self.std_values = None
        self.compute_mean_std_values()

        # Create the quantum circuit
        self.alpha = alpha
        self.alpha_param = None
        self.parameters = None
        self.circuit = None
        self.bc = None
        self.estimator = None
        self.init_circuit()  # Initialize the quantum circuit and backend
        self.perform_fiducial_init()  # Initialize the fiducial state
        self._add_parameterized_rotations()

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

        # First see if we have stored the random angles already
        # The fiducial angle file depends on the encoding paramters (merged/isotropic/num_pps)
        fiducial_file = f"fiducial_angles_iso{self.num_pps}.pkl"
        if os.path.exists(os.path.join(self.data_processed_directory, fiducial_file)):
            with open(os.path.join(self.data_processed_directory, fiducial_file), 'rb') as f:
                angles_data = pickle.load(f)
                theta = angles_data['theta']
                phi = angles_data['phi']
        else:
            raise FileNotFoundError

        # Actually apply the rotations to initialize the fiducial state
        for i in range(self.num_qubits):
            self.circuit.ry(theta[i], i)
            self.circuit.rz(phi[i], i)

    def compute_mean_std_values(self):
        # Compute mean and std dev for each process parameter across all training files
        # (Requires the processing from process_pp_files2.py to have already been completed)
        if os.path.exists(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl')):
            # Load existing mean and std dev values
            with open(os.path.join(self.data_processed_directory, 'pp_mean_std_values.pkl'), 'rb') as f:
                mean_std_data = pickle.load(f)
                self.mean_values = mean_std_data['mean_values']
                self.std_values = mean_std_data['std_values']
        else:
            raise FileNotFoundError("Mean and std dev values file not found.")

    def _add_parameterized_rotations(self):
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

    def _assign_pps(self, pp_values: list = None):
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

    def _get_observables(self):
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
            self._assign_pps()  # Assign random values if none assigned yet

        observables = self._get_observables()
        result = self.estimator.run([(self.bc, observables, [])]).result()
        return result[0].data.evs

    def encode_clusters(self):
        """
        Encodes the cluster centers into quantum circuits. Saves the encoded clusters to a file.

        Returns:
            None
        """
        i = 0
        for cluster_center in self.cluster_centers:
            # Normalize the data so can be used for quantum rotations
            for index, param in enumerate(PP_TO_USE):
                mean = self.mean_values[param]
                std = self.std_values[param]
                cluster_center[index] = 2 * np.pi * np.tanh((cluster_center[index] - mean) / std / 3)  # 3-sigma normalization

            cluster_center = cluster_center.values  # Convert to numpy array
            self._assign_pps(cluster_center.tolist())
            result = self.run_circuit()
            self.encoded_clusters[i, :] = result
            i += 1

        # Save the encoded clusters to a .npy file
        encoded_file = os.path.join(self.data_processed_directory, f"encoded_clusters_iso{self.num_pps}.npy")
        np.save(encoded_file, self.encoded_clusters)
        print(f"Encoded clusters saved to {encoded_file}")


if __name__ == "__main__":

    xypt_directory = "./process_parameters/XYPT_commands"
    pp_directory = "./process_parameters"

    np.random.seed(169846)

    clusterer = ClusterParameters(xypt_directory, pp_directory)

    k_means_path = os.path.join(pp_directory, "kmeans_10000_clusters.pkl")
    if os.path.exists(k_means_path):
        with open(k_means_path, 'rb') as f:
            kmeans = pickle.load(f)
        print(f"Loaded existing KMeans model from {k_means_path}")
    else:
        kmeans = clusterer.cluster()
    clusterer.evaluate_clustering(kmeans)