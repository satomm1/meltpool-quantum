from encoder import SimulatorProcessParameterEncoder

from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tqdm

import os
import time
import pickle
import argparse

from utils import PP_TO_USE_10, compute_all_pp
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
        subset_file = os.path.join(self.pp_directory, "train_indices_subset20.txt")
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
                print(f"Current data size: {data_index} samples")

                # Get unique rows in self.data to reduce memory usage before loading new data
                data_index = self._get_unique_rows(data_index)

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

        # After processing all samples, get unique rows one last time to reduce memory usage
        data_index = self._get_unique_rows(data_index)
        # Trim self.data to the actual number of unique samples loaded
        self.data = self.data[:data_index, :]
        print(f"\r\nFinished loading process parameters. Total unique samples: {data_index}")

    @staticmethod
    def _extract_row_data(data, idx, pps_to_use, subsample=10):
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

        # Round 'A', 'AX', 'AY' to 2 decimal places (if they exist in the data)
        for param in ['A', 'AX', 'AY']:
            if param in row_data.columns:
                row_data[param] = row_data[param].round(2)

        row_data = row_data[pps_to_use].values

        # Round all data to 8 decimal places to reduce the number of unique rows
        row_data = np.round(row_data, decimals=8)

        # Get unique rows in row_data (since many rows may be identical)
        row_data = np.unique(row_data, axis=0)

        # Randomly subsample "subsample" rows from the 50 rows
        if row_data.shape[0] > subsample:
            selected_indices = np.random.choice(row_data.shape[0], subsample, replace=False)
            row_data = row_data[selected_indices, :]
        return row_data

    def _get_unique_rows(self, data_index):
        unique_data = np.unique(self.data[:data_index, :], axis=0)

        # Now insert back into self.data, filling the rest with zeros
        self.data = np.zeros_like(self.data)  # Reset data array
        self.data[:unique_data.shape[0], :] = unique_data  # Fill with unique rows

        # Return data index of shortened data
        return unique_data.shape[0]

class ClusterEncoder:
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
        self.encoded_clusters = np.zeros((kmeans.n_clusters, self.num_qubits * 3), dtype=np.float32)

        # Get mean/std values for the process parameters
        self.mean_values = None
        self.std_values = None
        self._load_mean_std_values()

        # Create the quantum enocder
        self.alpha = alpha
        self.encoder = SimulatorProcessParameterEncoder(num_qubits=self.num_qubits,
                                                        num_pps=self.num_pps,
                                                        alpha=self.alpha,
                                                        num_blocks=self.num_blocks)

    def _load_mean_std_values(self):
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

    def encode_clusters(self):
        """
        Encodes the cluster centers into quantum circuits. Saves the encoded clusters to a file.

        Returns:
            None
        """
        i = 0
        for cluster_center in tqdm.tqdm(self.cluster_centers, desc="Encoding cluster centers"):
            # Normalize the data so can be used for quantum rotations
            for index, param in enumerate(PP_TO_USE):
                mean = self.mean_values[param]
                std = self.std_values[param]
                cluster_center[index] = 2 * np.pi * np.tanh((cluster_center[index] - mean) / std / 3)  # 3-sigma normalization

            # Perform the encoding and store the result
            result = self.encoder.run_circuit(cluster_center)
            self.encoded_clusters[i, :] = result[0]
            i += 1

        # Save the encoded clusters to a .npy file
        encoded_file = os.path.join(self.data_processed_directory,
                                    f"encoded_{len(self.cluster_centers)}clusters_iso{self.num_pps}.npy")
        np.save(encoded_file, self.encoded_clusters)
        print(f"Encoded clusters saved to {encoded_file}")


def map_data_to_clusters(kmeans, pp_directory, xypt_directory):
    """
    Creates a file that contains a map from each datapoint to its closest cluster center.
    Used in a pytorch Dataset to quickly load the correct encoded cluster center for each
    data point during training.

    Returns:
        None
    """
    print("Mapping data points to closest cluster centers (this may take a while)...")
    print("    Beginning with train set...")
    _map_set_to_cluster('train', kmeans, pp_directory, xypt_directory)
    print("    Beginning with val set...")
    _map_set_to_cluster('val', kmeans, pp_directory, xypt_directory)
    print("    Beginning with test set...")
    _map_set_to_cluster('test', kmeans, pp_directory, xypt_directory)


def _map_set_to_cluster(dataset: str, kmeans, pp_directory, xypt_directory):
    """
    Maps a set of data points to their closest cluster centers.

    Args:
        dataset: Name of the set to map (e.g., "train", "val", "test")
    Returns:
        None
    """
    # Read the txt file containing layer_num,image_num for the full set of sample
    indices_file = os.path.join(pp_directory, f"{dataset}_indices.txt")
    indices = np.loadtxt(indices_file, dtype=int, delimiter=",")

    # first count the number of data points to be mapped for progress tracking
    num_data_points = 0
    for layer_num, image_num in indices:

        if layer_num == 1 or layer_num == 5:
            continue  # Skip layers 1 and 5
        num_data_points += 1

    # Prepare to save the mapping from each data point to its closest cluster center
    # We will write to a numpy memmap file for efficient storage and read access
    cluster_map_file = os.path.join(pp_directory, f"{dataset}_cluster_mapping.npy")

    # Note: uint16 works as long as num_clusters <= 65535, which is the case for our clustering
    cluster_map = np.memmap(cluster_map_file, dtype=np.uint16, mode='w+',
                            shape=(num_data_points * 50,))

    prev_layer_num = None
    data = None
    triggered_indexes = None
    current_index = 0
    for layer_num, image_num in indices:

        if layer_num == 1 or layer_num == 5:
            continue  # Skip layers 1 and 5

        if layer_num != prev_layer_num:
            # Flush the memmap to save the current mapping before loading new data
            cluster_map.flush()

            prev_layer_num = layer_num
            print(f"        Processing Layer {layer_num}")

            file_path = os.path.join(xypt_directory, f"T500_3D_Scan_Strategies_fused_layer{layer_num:04d}.csv")
            data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

            data, triggered_indexes = compute_all_pp(data)

        idx = triggered_indexes[image_num]
        row_data = data.iloc[max(0, idx - 49):idx + 1]
        row_data = row_data[PP_TO_USE].values

        # Map each row of row_data to the closest cluster center and save the mapping to a file
        cluster_mapping = kmeans.predict(row_data)

        # Save the cluster mapping
        cluster_map[current_index:current_index + cluster_mapping.shape[0]] = cluster_mapping
        current_index += cluster_mapping.shape[0]

    # Flush the memmap to ensure all data is written to disk
    cluster_map.flush()
    print(f"Cluster mapping for {dataset} set saved to {cluster_map_file}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Cluster process parameters and encode cluster centers.")
    parser.add_argument("--kmeans", action="store_true", help="Whether to perform KMeans clustering (if False, will load existing model)")
    parser.add_argument("--n_clusters", type=int, default=10000,
                        help="Number of clusters to form in KMeans")
    parser.add_argument("--encode", action="store_true", help="Whether to encode the cluster centers into quantum circuits")
    parser.add_argument('--map', action="store_true",
                        help="Whether to map each data point to its closest cluster center and save the mapping to a file")
    args = parser.parse_args()

    xypt_directory = "./process_parameters/XYPT_commands"
    pp_directory = "./process_parameters"
    k_means_path = os.path.join(pp_directory, f"kmeans_{args.n_clusters}_clusters.pkl")

    np.random.seed(169846)

    if args.kmeans:
        print("Performing KMeans clustering of process parameters...")
        clusterer = ClusterParameters(xypt_directory, pp_directory)
        kmeans = clusterer.cluster(n_clusters=args.n_clusters, save=True)
        # clusterer.evaluate_clustering(kmeans)

    if args.encode:
        print("Performing quantum encoding of cluster centers...")
        # quantum encode the cluster centers
        encoder = ClusterEncoder(k_means_path, num_blocks=1)
        encoder.encode_clusters()

    if args.map:
        # Map each data point to its closest cluster center and save the mapping to a file
        # This is used in the PyTorch Dataset to quickly load the correct encoded cluster center for
        # each data point during training
        if os.path.exists(k_means_path):
            with open(k_means_path, 'rb') as f:
                kmeans = pickle.load(f)
            map_data_to_clusters(kmeans, pp_directory, xypt_directory)
