import torch
from torch.utils.data import Dataset
import numpy as np

import pickle

from utils import PP_TO_USE_10, PP_TO_USE_7

class MeltpoolDataset(Dataset):
    """
    This acts as a Pytorch Dataset for the melt pool data. This dataset can handle a variety of
    data input types:
        1) Classical input and Quantum encoded input
        2) Merged and non-merged data:
            a) Merged data: The input features over 50 time steps merged together, used in a f.c.
                nn architecture.
            b) Non-merged data: The input features for a single sample consists of 50 time steps,
                used for an RNN architecture.
    """
    def __init__(self,
                 data_location: str,
                 target_latent_vectors_location: str,
                 index_location: str,
                 data_type: str = 'classical',
                 merged: bool = False):
        """
        A dataset class for melt pool process parameter data and target latent vectors.
        The dataset can provide both classical and quantum encoded data, as well as merged and
        non-merged data.

        Args:
            data_location: the file path to the input data (either classical or quantum encoded)
            target_latent_vectors_location: The file path to the target latent vectors (ground
            truth)
            index_location: The file path to the index mapping (used for quantum data to map from
            sample index to latent vector index)
            data_type: The type of data to load, either 'classical' or 'quantum'
            merged: Whether or not the input data is merged over the 50 time steps
        """
        if data_type not in ['classical', 'quantum']:
            raise ValueError("data_type must be either 'classical' or 'quantum'")
        self.data_type = data_type
        self.merged = merged

        # Get the length of each sample in the data_location file
        if data_type == 'classical':
            # For classical data, both merged and non-merged data come from the same input file,
            # This data consists of the 10 PPs, and we can later reduce it to the 7 PPs if needed.
            # (i.e., in the __getitem__ method, we can select the relevant PPs and merge them if
            # needed)
            self.data_length = len(PP_TO_USE_10)
        else: # quantum
            if self.merged:
                self.data_length = 3*np.ceil(len(PP_TO_USE_7)*50/3+1)  # 3 outputs for each qubit
            else:
                self.data_length = 3*(len(PP_TO_USE_10) + 1) # 3 outputs for each qubit

        # Load the index_location with pickle
        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)

        # Load the input data
        if data_type == 'classical':
            memmap_shape = (self.num_samples*50, self.data_length)
            self.x = np.memmap(data_location,
                                dtype=np.float32,
                                mode='r',
                                shape=memmap_shape)
        else:  # quantum
            if self.merged:
                # Assuming the merged quantum data is stored in a .npy file
                self.x = np.load(data_location)
            else:
                memmap_shape = (self.num_samples*50, self.data_length)
                self.x = np.memmap(data_location,
                                    dtype=np.float32,
                                    mode='r',
                                    shape=memmap_shape)

        # Load the target latent vectors (ground truth)
        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

    def __len__(self) -> int:
        """
        Returns the length of the dataset

        Returns:
            int: The length of the dataset
        """
        return self.num_samples

    def __getitem__(self, idx: int):
        """
        Provides the input features and target latent vector for a given index. The input features
        are returned as a torch tensor, and the target latent vector is also returned as a torch
        tensor.

        Args:
            idx: The index of the sample to retrieve
        """
        # Get the input features for the given index
        if self.data_type == 'classical':
            pp = self.x[idx*50:(idx+1)*50] # Get the 50 time steps for the given index
            if self.merged:
                pp = pp[:, [PP_TO_USE_10.index(pp_name) for pp_name in PP_TO_USE_7]]
                pp = pp.flatten() # Flatten the 50 time steps into a single vector

            target = self.target_latent_vectors[idx]
        else:  # quantum
            if self.merged:
                pp = self.x[idx]
            else:
                pp = self.x[idx*50:(idx+1)*50] # Get the 50 time steps for the given index

            latent_index = self.index_map[idx]
            target = self.target_latent_vectors[latent_index]

        pp = torch.tensor(pp, dtype=torch.float32)  # Convert to torch tensors
        return pp, target

class KMeansMeltpoolDataset(Dataset):
    """
    A Pytorch Dataset class for providing quantum encoded process parameter data. The process
    parameters are mapped to discrete clusters using KMeans clustering, and encoded version
    of the cluster center is provided as the input features for each sample. The target latent
    vectors are also provided as the ground truth for each sample.
    """

    def __init__(self, encoded_clusters_location, target_latent_vectors_location, index_location,
                 cluster_map_location):
        """

        Args:
            encoded_clusters_location: The file path to the encoded cluster centers (input
            features for each sample)
            target_latent_vectors_location: The file path to the target latent vectors (ground
            truth)
            index_location: The file path to the index mapping (used to map from sample index to
            latent vector index)
            cluster_map_location: The file path to the cluster map (used to map from sample index to
            cluster center index)
        """
        # Load the encoded clusters using numpy
        self.encoded_clusters = np.load(encoded_clusters_location)

        # Load the index_location with pickle
        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)

        # Load the cluster_map (txt file with each line containing index for the sample)
        with open(cluster_map_location, "r") as f:
            self.cluster_map = [int(line.strip()) for line in f]

        # Load the target latent vectors (ground truth)
        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

    def __len__(self):
        """
        Returns the length of the dataset

        Returns:
            int: The length of the dataset
        """
        return self.num_samples

    def __getitem__(self, idx):
        """
        Provides the input features and target latent vector for a given index. The input features
        are returned as a torch tensor, and the target latent vector is also returned as a torch
        tensor.

        Args:
            idx: The index of the sample to retrieve
        """
        # Get the cluster indices corresponding to the given sample index from the cluster_map
        cluster_indices = self.cluster_map[50*idx:50*(idx+1)]
        pp = self.encoded_clusters[cluster_indices]  # Get the encoded cluster center for the cluster index
        target_latent_vector_index = self.index_map[idx]  # Get the latent vector index for the given sample index
        target = self.target_latent_vectors[target_latent_vector_index]  # Get the target latent vector

        pp = torch.tensor(pp, dtype=torch.float32)  # Convert to torch tensors
        return pp, target


if __name__ == "__main__":

    # Test the k-manes dataset
    dataset = KMeansMeltpoolDataset(
        encoded_clusters_location="process_parameters/encoded_clusters_iso10.npy",
        target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
        index_location="process_parameters/test_data_index_map_subset.pkl",
        cluster_map_location="process_parameters/test_cluster_mapping.txt"
    )

    dataset_iter = iter(dataset)

    for i in range(5):
        pp, target = next(dataset_iter)
        print(f"Sample {i}:")
        print(f"Input features (encoded cluster center): {pp}")
        print(f"PP shape: {pp.shape}")
        print(f"Target latent vector: {target}")
        print()