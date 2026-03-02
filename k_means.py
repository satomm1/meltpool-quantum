from encoder import SimulatorProcessParameterEncoder, SimulatorSamplerProcessParameterEncoder

from sklearn.cluster import MiniBatchKMeans, KMeans
import numpy as np
import matplotlib.pyplot as plt
import tqdm

import os
import time
import pickle
import argparse

from utils import PP_TO_USE_10
PP_TO_USE = PP_TO_USE_10

class ClusterParameters:
    """
    Takes the process parameters and applies K-Means clustering to group similar patterns.
    If process parameters can be well clustered, then we can reduce the number of
    quantum encodings that need to be performed.
    """

    def __init__(self, xypt_directory, pp_directory, minibatch=False, round_decimals=3):
        self.xypt_directory = xypt_directory  # Location of the XYPT data files
        self.pp_directory = pp_directory  # Location of the process parameters files
        self.minibatch = minibatch  # Whether to use MiniBatchKMeans for clustering (if False, will use KMeans)
        self.data = None  # Preallocate data array

        self._load_process_parameters(round_decimals=round_decimals)

    def cluster(self, n_clusters=10000, save=True):
        """
        Applies K-Means clustering to the loaded process parameters.

        Args:
            n_clusters: Number of clusters to form (int)
            save: Whether to save the fitted KMeans model to a file (bool)
        Returns:
            KMeans object after fitting the data
        """
        if self.data is None:
            raise ValueError("No data loaded. Please load process parameters first.")

        print(f"\r\nClustering {self.data.shape[0]} samples into {n_clusters} clusters...")
        t1 = time.time()
        if self.minibatch:
            kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, verbose=1,
                                     batch_size=4096 * 24)
        else:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, verbose=1)
        kmeans = kmeans.fit(self.data)
        t2 = time.time()
        print(f"Clustering completed in {t2 - t1:.2f} seconds.")

        # Save the KMeans Model
        if save:
            kmeans_dir = os.path.join(self.pp_directory, "kmeans")
            os.makedirs(kmeans_dir, exist_ok=True)

            model_path = os.path.join(kmeans_dir,
                                      f"kmeans{"mb" if self.minibatch else ""}_{n_clusters}_clusters.pkl")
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

        # Plot histogram of distances to the closest cluster center
        closest_distances = np.min(distances, axis=1)
        plt.hist(closest_distances, bins=50)
        plt.title("Histogram of Distances to Closest Cluster Center")
        plt.xlabel("Distance")
        plt.ylabel("Frequency")
        plt.show()

    def _load_process_parameters(self, round_decimals=3):
        """
        Looks at the subset of samples and loads the corresponding process parameters.

        Returns:
            None
        """
        # Classical process parameters
        train_data_file = os.path.join(self.pp_directory, "train_data_normalized.mmap")

        # Load index file to get number of samples:
        with open("./process_parameters/train_data_index_map.pkl", "rb") as f:
            index_map = pickle.load(f)
        num_samples = len(index_map)
        train_data_shape = (num_samples * 50,
                            len(PP_TO_USE))  # Each sample corresponds to 50 rows of data
        full_data = np.memmap(train_data_file, dtype=np.float32, mode='r', shape=train_data_shape)
        print(f"Loaded full memmap data with shape {full_data.shape} and dtype {full_data.dtype}")

        # Round full_data to 3 decimal places to reduce the number of unique rows (since many
        # rows may be identical)
        full_data = np.round(full_data, decimals=round_decimals)

        # Now get unique rows in full_data (since many rows may be identical)
        self.data = np.unique(full_data, axis=0)
        print(f"Extracted unique rows from memmap data. Unique data shape: {self.data.shape}")

    @staticmethod
    def _extract_row_data(data, idx, pps_to_use, subsample=20):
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

    def __init__(self,
                 kmeans_path,
                 num_blocks=1,
                 data_processed_directory="./process_parameters/",
                 alpha=1.0,
                 minibatch=False,
                 sample=False,
                 num_shots=4096
                 ):

        with open(kmeans_path, 'rb') as f:
            kmeans = pickle.load(f)
        self.cluster_centers = kmeans.cluster_centers_
        self.minibatch = minibatch
        self.sample = sample
        self.num_shots = num_shots

        self.data_processed_directory = data_processed_directory

        # Encoding parameters
        self.num_pps = 10
        self.num_qubits = 11
        self.num_blocks = num_blocks

        # Create the quantum enocder
        self.alpha = alpha

        if self.sample:  # Use the Sampler encoder
            self.encoder = SimulatorSamplerProcessParameterEncoder(num_qubits=self.num_qubits,
                                                                   num_pps=self.num_pps,
                                                                   alpha=self.alpha,
                                                                   num_blocks=self.num_blocks)

            # Preallocate numpy memmap for counts from encoded clusters
            memmap_shape = (kmeans.n_clusters, 3, 2 ** self.num_qubits)
            print(f"memmap shape for encoded clusters: {memmap_shape}")
            kmeans_dir = os.path.join(self.data_processed_directory, "kmeans")
            memmap_name = os.path.join(kmeans_dir,
                                       f"encoded_{len(self.cluster_centers)}clusters"
                                       f"{"_mb" if self.minibatch else ""}_iso{self.num_pps}"
                                       f"_{self.num_blocks}blocks_sampled_"
                                       f"{self.num_shots}shots.mmap")
            self.encoded_clusters = np.memmap(memmap_name, dtype=np.uint16, mode='w+',
                                              shape=memmap_shape)
        else:  # Use the Estimator encoder
            self.encoder = SimulatorProcessParameterEncoder(num_qubits=self.num_qubits,
                                                        num_pps=self.num_pps,
                                                        alpha=self.alpha,
                                                        num_blocks=self.num_blocks)

            # Preallocate array for encoded clusters
            self.encoded_clusters = np.zeros((kmeans.n_clusters, self.num_qubits * 3),
                                             dtype=np.float32)

    def encode_clusters(self):
        """
        Encodes the cluster centers into quantum circuits. Saves the encoded clusters to a file.

        Returns:
            None
        """
        if self.sample:
            self._encode_sampler()
        else:
            self._encode_estimator()

    def _encode_sampler(self):
        """
        Encoding when using the Sampler-based encoding method.
        Returns:
            None
        """
        i = 0
        for cluster_center in tqdm.tqdm(self.cluster_centers, desc="Encoding cluster centers"):
            # Perform the encoding and store the result
            result = self.encoder.run_circuit(cluster_center, shots=self.num_shots)
            x_counts = result[0]['x_counts']
            y_counts = result[0]['y_counts']
            z_counts = result[0]['z_counts']
            for binary_key, count in x_counts.items():
                state_index = int(binary_key, 2)
                self.encoded_clusters[i, 0, state_index] = count
            for binary_key, count in y_counts.items():
                state_index = int(binary_key, 2)
                self.encoded_clusters[i, 1, state_index] = count
            for binary_key, count in z_counts.items():
                state_index = int(binary_key, 2)
                self.encoded_clusters[i, 2, state_index] = count
            i += 1

        # Flush the memmap to ensure all data is written to disk
        self.encoded_clusters.flush()
        print(f"Encoded clusters saved to {self.encoded_clusters.filename}")

    def _encode_estimator(self):
        """
        Encoding when using the Estimator-based encoding method.
        Returns:
            None
        """
        i = 0
        for cluster_center in tqdm.tqdm(self.cluster_centers, desc="Encoding cluster centers"):
            # Perform the encoding and store the result
            result = self.encoder.run_circuit(cluster_center)
            self.encoded_clusters[i, :] = result[0]
            i += 1

        # Save the encoded clusters to a .npy file
        kmeans_dir = os.path.join(self.data_processed_directory, "kmeans")
        encoded_file = os.path.join(kmeans_dir,
                                    f"encoded_{len(self.cluster_centers)}clusters"
                                    f"{"_mb" if self.minibatch else ""}_iso{self.num_pps}"
                                    f"_{self.num_blocks}blocks.npy")
        np.save(encoded_file, self.encoded_clusters)
        print(f"Encoded clusters saved to {encoded_file}")

def map_data_to_clusters(kmeans, pp_directory, num_clusters=10000):
    """
    Creates a file that contains a map from each datapoint to its closest cluster center.
    Used in a pytorch Dataset to quickly load the correct encoded cluster center for each
    data point during training.

    Args:
        kmeans: Fitted KMeans object containing the cluster centers
        pp_directory: Directory where the process parameters data is stored
            num_clusters: Number of clusters in the KMeans model
        num_clusters: Number of clusters in the KMeans model

    Returns:
        None
    """
    print("Mapping data points to closest cluster centers (this may take a while)...")
    print("    Beginning with train set...")
    _map_set_to_cluster('train', kmeans, pp_directory, num_clusters=num_clusters)
    print("    Beginning with val set...")
    _map_set_to_cluster('val', kmeans, pp_directory, num_clusters=num_clusters)
    print("    Beginning with test set...")
    _map_set_to_cluster('test', kmeans, pp_directory, num_clusters=num_clusters)


def _map_set_to_cluster(dataset: str, kmeans, pp_directory, num_clusters=10000):
    """
    Maps a set of data points to their closest cluster centers.

    Args:
        dataset: Name of the set to map (e.g., "train", "val", "test")
        kmeans: Fitted KMeans object containing the cluster centers
        pp_directory: Directory where the process parameters data is stored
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
    kmeans_dir = os.path.join(pp_directory, "kmeans")
    cluster_map_file = os.path.join(kmeans_dir, f"{dataset}_{num_clusters}cluster_mapping.npy")

    if num_clusters <= 65535:
        dtype = np.uint16  # Use uint16 if number of clusters is less than or equal to 65535
    else:
        dtype = np.uint32  # Use uint32 if number of clusters exceeds 65535

    # Note: uint16 works as long as num_clusters <= 65535, which is the case for our clustering
    cluster_map = np.memmap(cluster_map_file, dtype=dtype, mode='w+',
                            shape=(num_data_points * 50,))

    data_file = os.path.join(pp_directory, f"{dataset}_data_normalized.mmap")
    data_map = np.memmap(data_file, dtype=np.float32, mode='r',
                         shape=(num_data_points * 50, len(PP_TO_USE)))

    # Iterate through the data points (50 at a time) and map each one to its closest cluster center
    for i in tqdm.tqdm(range(num_data_points), desc=f"Mapping {dataset} data points to "
                                                         f"clusters"):
        data_point = data_map[i * 50:(i + 1) * 50, :]
        # Find the closest cluster center for this data point
        closest_clusters = kmeans.predict(data_point)
        cluster_map[i * 50:(i + 1) * 50] = closest_clusters

        if (i + 1) % 100000 == 0:
            cluster_map.flush()  # Flush the memmap every 100000 data points to ensure data is written to disk

    # Flush the memmap to ensure all data is written to disk
    cluster_map.flush()
    print(f"Cluster mapping for {dataset} set saved to {cluster_map_file}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Cluster process parameters and encode cluster centers.")
    parser.add_argument("--kmeans", action="store_true", help="Whether to perform KMeans clustering (if False, will load existing model)")
    parser.add_argument("--n_clusters", type=int, default=10000,
                        help="Number of clusters to form in KMeans")
    parser.add_argument("--encode", action="store_true", help="Whether to encode the cluster centers into quantum circuits")
    parser.add_argument("--sampler_encode", action="store_true",
                        help="Whether to encode the cluster centers using a sampler-based encoding method (instead of the default encoding method)")
    parser.add_argument("--num_shots", type=int, default=4096, )
    parser.add_argument("--encode_blocks", type=int, default=1, help="Number of blocks to use in "
                                                                     "quantum encoding of cluster centers")
    parser.add_argument("--encode_alpha", type=float, default=1.0,
                        help="Alpha parameter to use in quantum encoding of cluster centers")
    parser.add_argument('--map', action="store_true",
                        help="Whether to map each data point to its closest cluster center and save the mapping to a file")
    parser.add_argument('--minibatch', action="store_true",
                        help="Whether to use MiniBatchKMeans instead of KMeans for clustering (only applies if --kmeans is set)")
    parser.add_argument('--round_decimals', type=int, default=3, )
    args = parser.parse_args()

    xypt_dir = "./process_parameters/XYPT_commands"
    pp_dir = "./process_parameters"
    kmeans_directory = os.path.join(pp_dir, "kmeans")
    k_means_path = os.path.join(kmeans_directory, f"kmeans{"mb" if args.minibatch else ""}"
                                                  f"_{args.n_clusters}_clusters.pkl")

    np.random.seed(169846)

    if args.kmeans:
        print("Performing KMeans clustering of process parameters...")
        clusterer = ClusterParameters(xypt_dir, pp_dir, minibatch=args.minibatch,
                                      round_decimals=args.round_decimals)
        kmeans_fitted = clusterer.cluster(n_clusters=args.n_clusters, save=True)

    if args.encode or args.sampler_encode:
        print("Performing quantum encoding of cluster centers...")
        # quantum encode the cluster centers
        encoder = ClusterEncoder(k_means_path, num_blocks=args.encode_blocks,
                                 alpha=args.encode_alpha,
                                 data_processed_directory=pp_dir,
                                 minibatch=args.minibatch,
                                 sample=args.sampler_encode,
                                 num_shots=args.num_shots)
        encoder.encode_clusters()

    if args.map:
        # Map each data point to its closest cluster center and save the mapping to a file
        # This is used in the PyTorch Dataset to quickly load the correct encoded cluster center for
        # each data point during training
        if os.path.exists(k_means_path):
            with open(k_means_path, 'rb') as file:
                kmeans_fitted = pickle.load(file)
            map_data_to_clusters(kmeans_fitted, pp_dir, num_clusters=args.n_clusters)
