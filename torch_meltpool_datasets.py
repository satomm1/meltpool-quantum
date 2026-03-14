import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
from torchvision import transforms
from PIL import Image
import numpy as np
import json
from pathlib import Path
from typing import Optional, Callable

import pickle
import time
import os

from utils import PP_TO_USE_10, PP_TO_USE_7, compute_all_expectation_values, get_observables


class AutoencoderMeltpoolDataset(Dataset):
    """
    Pytorch Dataset for training autoencoder. Dataset consists of 100x100 meltpool images
    Args:
        meltpool_dir: Directory containing meltpool images (str)
    """

    def __init__(
            self,
            meltpool_dir: str,
            image_transform: Optional[Callable] = None,
    ):
        self.meltpool_dir = meltpool_dir

        if image_transform is not None:
            self.image_transform = image_transform
        else:
            self.image_transform = transforms.Compose([
                transforms.ToTensor(),
            ])

        self.length = 0
        self.num_in_layer = dict()

        self.img_dirs = os.listdir(self.meltpool_dir)
        self.layer_nums = []
        for img_dir in self.img_dirs:
            dir_path = os.path.join(self.meltpool_dir, img_dir)
            self.length += len(os.listdir(dir_path))
            layer_num = int(img_dir.split('L')[1])
            self.layer_nums.append(layer_num)
            self.num_in_layer[layer_num] = len(os.listdir(dir_path))

        # sort layer nums
        self.layer_nums = sorted(self.layer_nums)

    def __len__(self) -> int:
        return self.length

    def get_layer_from_index(self, idx: int):
        cumulative = 0
        for layer_num in self.layer_nums:
            layer_size = self.num_in_layer[layer_num]
            if idx < cumulative + layer_size:
                return layer_num, idx - cumulative
            cumulative += layer_size
        raise IndexError("Index out of range")

    def __getitem__(self, idx: int) -> torch.Tensor:
        layer_num, idx = self.get_layer_from_index(idx)

        # Get path (idx starts from 0, images start from 1)
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{idx + 1:05d}.png"
        image = Image.open(img_path)
        image = self.image_transform(image)

        return image

class MeltpoolDataset(Dataset):
    """
    This acts as a Pytorch Dataset for the melt pool data. This dataset can handle a variety of
    data input types:
        1) Classical input and Quantum encoded input
        2) Merged and non-merged data:
            a) Merged data: The input features over 50 time steps merged together, used in an f.c.
                nn architecture.
            b) Non-merged data: The input features for a single sample consists of 50 time steps,
                used for an RNN architecture.
    """
    def __init__(self,
                 data_location: str,
                 target_latent_vectors_location: str,
                 index_location: str,
                 data_type: str = 'classical',
                 merged: bool = False,
                 target_image: bool = False,
                 layer_img_num_file: str = None,
                 meltpool_dir: str = None,
                 prev_time_steps: int = 50
                 ):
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
            target_image: Whether or not we should target the latent vector (False) or the image
                            (True).
            layer_img_num_file: The file path to the layer image number mapping (used to map from
                            sample index to layer image number, only needed if target_image is True)
            meltpool_dir: Directory path for meltpool images
            prev_time_steps: The number of previous time steps to include in the input features
                                for each sample (default is 50)
        """
        if data_type not in ['classical', 'quantum']:
            raise ValueError("data_type must be either 'classical' or 'quantum'")
        self.data_type = data_type
        self.merged = merged

        if prev_time_steps > 50 or prev_time_steps <= 0:
            raise ValueError("prev_time_steps must be between 1 and 50")
        elif prev_time_steps != 50 and self.merged:
            raise ValueError(
                "prev_time_steps must be 50 if merged is True, since merging is done over 50 time steps")
        self.prev_time_steps = prev_time_steps

        self.target_image = target_image
        self.layer_img_num_map = None
        self.meltpool_dir = meltpool_dir
        self.image_transform = None
        if self.target_image:
            if layer_img_num_file is None or meltpool_dir is None:
                raise ValueError("layer_img_num_file must be provided if target_image is True")
            else:
                # Load the layer image number mapping with pickle
                with open(layer_img_num_file, "rb") as f:
                    self.layer_img_num_map = pickle.load(f)
                self.image_transform = transforms.Compose([
                    transforms.Resize((128, 128)),
                    transforms.ToTensor()
                ])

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
            # Get only the self.prev_time_steps time steps for the given index (e.g., if prev_time_steps is 10, get the last 10 time steps)
            pp = self.x[(idx + 1) * 50 - self.prev_time_steps:(idx + 1) * 50]
            if self.merged:
                pp = pp[:, [PP_TO_USE_10.index(pp_name) for pp_name in PP_TO_USE_7]]
                pp = pp.flatten() # Flatten the 50 time steps into a single vector

            if self.target_image:
                target = self._get_image_from_idx(idx)
            else:
                target = self.target_latent_vectors[idx]
        else:  # quantum
            if self.merged:
                pp = self.x[idx]
            else:
                # Get only the self.prev_time_steps time steps for the given index (e.g., if prev_time_steps is 10, get the last 10 time steps)
                pp = self.x[(idx + 1) * 50 - self.prev_time_steps:(idx + 1) * 50]

            latent_index = self.index_map[idx]

            if self.target_image:
                target = self._get_image_from_idx(idx)
            else:
                target = self.target_latent_vectors[latent_index]

        pp = torch.tensor(pp, dtype=torch.float32)  # Convert to torch tensors
        return pp, target

    def _get_image_from_idx(self, idx: int):
        # Get the layer number and image number
        layer_num, img_num = self.layer_img_num_map[idx]

        # Construct file name from layer number and image number, and load the image
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{img_num + 1:05d}.png"
        image = Image.open(img_path)

        # Convert to tensor
        image = self.image_transform(image)
        return image

class KMeansMeltpoolDataset(Dataset):
    """
    A Pytorch Dataset class for providing quantum encoded process parameter data. The process
    parameters are mapped to discrete clusters using KMeans clustering, and encoded version
    of the cluster center is provided as the input features for each sample. The target latent
    vectors are also provided as the ground truth for each sample.
    """

    def __init__(self, encoded_clusters_location: str,
                 target_latent_vectors_location: str,
                 index_location: str,
                 cluster_map_location: str,
                 target_image: bool = False,
                 layer_img_num_file: str = None,
                 meltpool_dir: str = None,
                 prev_time_steps: int = 50,
                 sampled: bool = False,
                 min_shots: int = 1,
                 max_shots: int = 4096,
                 num_qubits: int = 11,
                 num_clusters: int = 50000
                 ):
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
            target_image: Whether or not we should target the latent vector (False) or the image
                            (True).
            layer_img_num_file: The file path to the layer image number mapping (used to map from
                            sample index to layer image number, only needed if target_image is True)
            meltpool_dir: Directory path for meltpool images
            prev_time_steps: The number of previous time steps to include in the input features
                                    for each sample (default is 50)
            sampled: Whether or not the data format is sampled (Comes from Sampler rather than
                        an Estimator Qiskit Primitive)
            min_shots: The minimum number of shots used in the quantum encoding (only needed if
                        sampled is True)
            max_shots: The maximum number of shots used in the quantum encoding (only needed if
                        sampled is True)
            num_qubits: The number of qubits used in the quantum encoding (only needed if
                        sampled is True)
            num_clusters: The number of clusters used in the KMeans clustering (only needed if
                        sampled is True)
        """
        self.sampled = sampled
        self.min_shots = min_shots
        self.max_shots = max_shots
        self.num_qubits = num_qubits
        self.num_clusters = num_clusters

        # Load the encoded clusters using numpy
        if self.sampled:
            memmap_shape = (self.num_clusters, 3, 2 ** self.num_qubits)
            self.encoded_clusters = np.memmap(encoded_clusters_location,
                                              dtype=np.uint16,
                                              mode='r',
                                              shape=memmap_shape)
            self.observables = get_observables(self.num_qubits)
        else:
            self.encoded_clusters = np.load(encoded_clusters_location)
            self.observables = None

        if prev_time_steps > 50 or prev_time_steps <= 0:
            raise ValueError("prev_time_steps must be between 1 and 50")
        self.prev_time_steps = prev_time_steps

        self.target_image = target_image
        self.layer_img_num_map = None
        self.meltpool_dir = meltpool_dir
        self.image_transform = None
        if self.target_image:
            if layer_img_num_file is None or meltpool_dir is None:
                raise ValueError("layer_img_num_file must be provided if target_image is True")
            else:
                # Load the layer image number mapping with pickle
                with open(layer_img_num_file, "rb") as f:
                    self.layer_img_num_map = pickle.load(f)
                self.image_transform = transforms.Compose([
                    transforms.Resize((128, 128)),
                    transforms.ToTensor()
                ])

        # Load the index_location with pickle
        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)

        # Load the cluster_map (numpy memmap) to map from sample index to cluster center index
        self.cluster_map = np.memmap(cluster_map_location,
                                     dtype=np.uint16,
                                     mode='r',
                                     shape=(self.num_samples * 50,))

        # Load the target latent vectors (ground truth)
        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

        np.random.seed(42)

        base_feature_dim = (
            len(self.observables) if self.sampled else int(self.encoded_clusters.shape[-1])
        )
        print(
            "[KMeansMeltpoolDataset] "
            f"mode={'sampled' if self.sampled else 'estimator'}, "
            f"clusters={self.num_clusters}, samples={self.num_samples}, "
            f"rows={self.num_samples * self.prev_time_steps}, prev_time_steps={self.prev_time_steps}, "
            f"features={base_feature_dim}, target_image={self.target_image}"
        )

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
        if self.sampled:
            return self._get_item_sampled(idx)
        else:
            return self._get_item_estimator(idx)

    def _gather_encoded_clusters(self, cluster_indices):
        """
        Gather encoded cluster rows while avoiding repeated memmap reads for duplicate IDs.
        """
        unique_indices, inverse = np.unique(cluster_indices, return_inverse=True)
        unique_encoded = self.encoded_clusters[unique_indices]
        return unique_encoded[inverse]

    def _get_item_sampled(self, idx):
        """
        Get input features and target for given index using sampled data
        """
        cluster_indices = self.cluster_map[50 * (idx + 1) - self.prev_time_steps:50 * (idx + 1)]

        # extract counts: shape (self.prev_time_steps, 3, 2^num_qubits)
        counts = self._gather_encoded_clusters(cluster_indices)
        num_shots = np.random.randint(self.min_shots,
                                      self.max_shots + 1)  # Randomly sample number of shots between min and max

        # Compute expectation values from counts and num_shots to get pp
        pp = compute_all_expectation_values(counts, self.observables, num_shots)
        pp = torch.from_numpy(pp.astype(np.float32, copy=False))  # Convert to tensor with minimal copying
        target = self._get_target(idx)
        return pp, target, num_shots

    def _get_item_estimator(self, idx):
        """
        Get input features and target for given index using estimator data
        """
        # Get the cluster indices corresponding to the given sample index from the cluster_map
        cluster_indices = self.cluster_map[50 * (idx + 1) - self.prev_time_steps:50 * (idx + 1)]
        pp = self._gather_encoded_clusters(
            cluster_indices)  # Get the encoded cluster center for the cluster index
        pp = torch.from_numpy(pp.astype(np.float32, copy=False))  # Convert to tensor with minimal copying
        target = self._get_target(idx)
        return pp, target

    def _get_target(self, idx):
        if self.target_image:
            return self._get_image_from_idx(idx)
        else:
            return self.target_latent_vectors[idx]

    def _get_image_from_idx(self, idx: int):
        # Get the layer number and image number
        layer_num, img_num = self.layer_img_num_map[idx]

        # Construct file name from layer number and image number, and load the image
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{img_num + 1:05d}.png"
        image = Image.open(img_path)

        # Convert to tensor
        image = self.image_transform(image)
        return image


class KMeansMultiShotMeltpoolDataset(Dataset):
    """
    KMeans dataset that cycles through multiple shot values by expanding each original sample
    across all provided shot values, using precomputed cluster expectation-value cache.

    Dataset indexing layout:
        idx = shot_idx * num_samples + original_sample_idx
    """

    def __init__(
            self,
            shot_values,
            target_latent_vectors_location: str,
            index_location: str,
            cluster_map_location: str,
            precomputed_cluster_ev_metadata_location: str,
            precomputed_cluster_ev_data_location: str = None,
            include_shot_feature: bool = True,
            target_image: bool = False,
            layer_img_num_file: str = None,
            meltpool_dir: str = None,
            prev_time_steps: int = 50,
            num_qubits: int = 11,
            num_clusters: int = 50000,
    ):
        if not shot_values:
            raise ValueError("shot_values must contain at least one value.")
        if prev_time_steps > 50 or prev_time_steps <= 0:
            raise ValueError("prev_time_steps must be between 1 and 50")
        if not precomputed_cluster_ev_metadata_location:
            raise ValueError(
                "precomputed_cluster_ev_metadata_location is required for KMeansMultiShotMeltpoolDataset."
            )

        self.prev_time_steps = prev_time_steps
        self.num_qubits = num_qubits
        self.num_clusters = num_clusters
        self.shot_values = [int(s) for s in shot_values]
        self.min_shots = 16
        self.max_shots = 4096
        self.include_shot_feature = bool(include_shot_feature)
        self.num_shot_values = len(self.shot_values)
        self.observables = get_observables(self.num_qubits)
        self.base_feature_dim = len(self.observables)
        self.num_features = self.base_feature_dim + (1 if self.include_shot_feature else 0)

        with open(precomputed_cluster_ev_metadata_location, "r", encoding="utf-8") as f:
            cache_metadata = json.load(f)
        cache_shot_values = [int(s) for s in cache_metadata.get("shot_values", [])]
        cache_shot_to_idx = {int(s): i for i, s in enumerate(cache_shot_values)}
        missing_shots = [s for s in self.shot_values if s not in cache_shot_to_idx]
        if missing_shots:
            raise ValueError(
                "Requested shot_values are missing from precomputed cluster EV metadata: "
                f"{missing_shots}. Available shots: {cache_shot_values}"
            )
        self._cache_shot_indices = [cache_shot_to_idx[s] for s in self.shot_values]
        cache_data_path = precomputed_cluster_ev_data_location or cache_metadata.get(
            "cluster_ev_data_path"
        )
        if not cache_data_path:
            raise ValueError(
                "precomputed_cluster_ev_data_location was not provided and metadata has no cluster_ev_data_path."
            )
        cache_shape = tuple(cache_metadata.get("shape", []))
        expected_cache_shape = (len(cache_shot_values), self.num_clusters, self.base_feature_dim)
        if cache_shape != expected_cache_shape:
            raise ValueError(
                f"Precomputed cluster EV shape mismatch. Expected {expected_cache_shape}, got {cache_shape}."
            )
        self.precomputed_cluster_evs = np.memmap(
            cache_data_path,
            dtype=np.float32,
            mode="r",
            shape=expected_cache_shape,
        )

        self.target_image = target_image
        self.layer_img_num_map = None
        self.meltpool_dir = meltpool_dir
        self.image_transform = None
        if self.target_image:
            if layer_img_num_file is None or meltpool_dir is None:
                raise ValueError("layer_img_num_file must be provided if target_image is True")
            with open(layer_img_num_file, "rb") as f:
                self.layer_img_num_map = pickle.load(f)
            self.image_transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor()
            ])

        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)
        self.num_expanded_samples = self.num_samples * self.num_shot_values

        cluster_map_dtype = np.uint16 if self.num_clusters <= np.iinfo(np.uint16).max else np.uint32
        self.cluster_map = np.memmap(
            cluster_map_location,
            dtype=cluster_map_dtype,
            mode='r',
            shape=(self.num_samples * 50,),
        )
        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

        print(
            "[KMeansMultiShotMeltpoolDataset] "
            f"mode=precomputed_ev, samples={self.num_samples}, expanded_samples={self.num_expanded_samples}, "
            f"rows={self.num_expanded_samples * self.prev_time_steps}, clusters={self.num_clusters}, "
            f"shots={self.shot_values}, features={self.num_features} (base={self.base_feature_dim}, "
            f"shot_feature={self.include_shot_feature})"
        )

    def __len__(self):
        return self.num_expanded_samples

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.num_expanded_samples:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {self.num_expanded_samples}.")

        shot_idx = idx // self.num_samples
        original_sample_idx = idx % self.num_samples
        num_shots = self.shot_values[shot_idx]

        cluster_indices = self.cluster_map[
            50 * (original_sample_idx + 1) - self.prev_time_steps:50 * (original_sample_idx + 1)
        ]
        pp = np.empty((self.prev_time_steps, self.num_features), dtype=np.float32)
        cache_shot_idx = self._cache_shot_indices[shot_idx]
        pp[:, :self.base_feature_dim] = self.precomputed_cluster_evs[
            cache_shot_idx, cluster_indices, :
        ]

        if self.include_shot_feature:
            log_shots = np.log(num_shots)
            scaled_shots = (log_shots - np.log(self.min_shots)) / (
                    np.log(self.max_shots) - np.log(self.min_shots))
            pp[:, -1] = scaled_shots

        pp_tensor = torch.from_numpy(pp)
        target = self._get_target(original_sample_idx)
        return pp_tensor, target

    def _get_target(self, idx):
        if self.target_image:
            return self._get_image_from_idx(idx)
        return self.target_latent_vectors[idx]

    def _get_image_from_idx(self, idx: int):
        layer_num, img_num = self.layer_img_num_map[idx]
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{img_num + 1:05d}.png"
        image = Image.open(img_path)
        image = self.image_transform(image)
        return image


class KMeansRealQuantumSubsetDataset(Dataset):
    """
    Dataset for real-QC subset training using compact cluster IDs.

    This dataset consumes split-specific subset artifacts produced by
    `build_real_qc_training_subset.py`:
      - `usable_sample_indices_*.npy`: maps subset index -> original global sample index
      - `compact_cluster_map_*.mmap`: compact cluster IDs for each timestep in each retained sample

    Feature source modes
    --------------------
    1) Precomputed EV mode (preferred for speed):
       - Provide `precomputed_cluster_ev_data_location` and/or
         `precomputed_cluster_ev_metadata_location`.
       - The EV cache stores one deterministic feature vector per compact cluster ID:
         shape = (num_selected_clusters_encoded, num_features), dtype=float32.
       - If metadata is provided, this class infers memmap shape (and can resolve relative data
         paths from metadata).

    2) On-the-fly EV mode:
       - Provide `encoded_clusters_location` plus `num_selected_clusters`.
       - Counts are loaded as shape (num_selected_clusters, 3, 2**num_qubits), and EVs are computed
         during `__getitem__`.

    Sample construction
    -------------------
    For each sample:
      - the last `prev_time_steps` cluster IDs are selected from the 50-step sequence,
      - unique compact IDs are gathered once,
      - EV rows are looked up/computed once per unique ID,
      - rows are expanded back to timestep order via inverse indices.

    This avoids recomputation when the same cluster appears repeatedly within a sample.
    """

    def __init__(
            self,
            encoded_clusters_location: str,
            usable_sample_indices_location: str,
            compact_cluster_map_location: str,
            target_latent_vectors_location: str,
            num_selected_clusters: int = None,
            num_qubits: int = 11,
            num_shots: int = 4096,
            precomputed_cluster_ev_data_location: str = None,
            precomputed_cluster_ev_metadata_location: str = None,
            prev_time_steps: int = 50,
            include_shot_feature: bool = False,
            target_image: bool = False,
            layer_img_num_file: str = None,
            meltpool_dir: str = None,
    ):
        if prev_time_steps > 50 or prev_time_steps <= 0:
            raise ValueError("prev_time_steps must be between 1 and 50")
        if num_shots <= 0:
            raise ValueError("num_shots must be > 0")

        self.prev_time_steps = prev_time_steps
        self.num_qubits = int(num_qubits)
        self.num_shots = int(num_shots)
        self.include_shot_feature = bool(include_shot_feature)
        self.observables = get_observables(self.num_qubits)
        self.base_feature_dim = len(self.observables)
        self.num_features = self.base_feature_dim + (1 if self.include_shot_feature else 0)
        self.precomputed_cluster_evs = None
        self.encoded_clusters = None

        if (
                precomputed_cluster_ev_data_location is not None
                or precomputed_cluster_ev_metadata_location is not None
        ):
            self.feature_source_mode = "precomputed_ev"
            inferred_clusters = None
            inferred_features = None
            resolved_data_path = precomputed_cluster_ev_data_location

            if precomputed_cluster_ev_metadata_location is not None:
                # Metadata defines authoritative EV shape for precomputed mode.
                with open(precomputed_cluster_ev_metadata_location, "r", encoding="utf-8") as f:
                    ev_meta = json.load(f)
                shape = ev_meta.get("shape")
                if (not isinstance(shape, list)) or len(shape) != 2:
                    raise ValueError(
                        "precomputed_cluster_ev_metadata_location must contain a valid 'shape' field "
                        "with [num_selected_clusters, num_features]."
                    )
                inferred_clusters = int(shape[0])
                inferred_features = int(shape[1])
                if inferred_features != self.base_feature_dim:
                    raise ValueError(
                        "Precomputed EV feature dimension does not match expected observables "
                        f"({inferred_features} vs {self.base_feature_dim})."
                    )
                if num_selected_clusters is not None and int(
                        num_selected_clusters) != inferred_clusters:
                    raise ValueError(
                        "num_selected_clusters does not match precomputed EV metadata shape "
                        f"({int(num_selected_clusters)} vs {inferred_clusters})."
                    )

                # Support relative paths stored in metadata JSON.
                if ev_meta.get(
                        "output_ev_data_path") and precomputed_cluster_ev_data_location is None:
                    metadata_dir = Path(precomputed_cluster_ev_metadata_location).resolve().parent
                    resolved_data_path = str(
                        (metadata_dir / ev_meta["output_ev_data_path"]).resolve())

            if resolved_data_path is None:
                raise ValueError(
                    "Precomputed EV mode requires precomputed_cluster_ev_data_location, or "
                    "output_ev_data_path in precomputed_cluster_ev_metadata_location."
                )

            if inferred_clusters is None and num_selected_clusters is None:
                raise ValueError(
                    "num_selected_clusters must be provided when precomputed EV metadata is not provided."
                )
            self.num_selected_clusters = (
                inferred_clusters if inferred_clusters is not None else int(num_selected_clusters)
            )
            if self.num_selected_clusters <= 0:
                raise ValueError("num_selected_clusters must be > 0 for precomputed EV mode.")

            self.precomputed_cluster_evs = np.memmap(
                resolved_data_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_selected_clusters, self.base_feature_dim),
            )
            self.feature_source_path = str(Path(resolved_data_path).resolve())
        else:
            self.feature_source_mode = "on_the_fly_counts"
            if encoded_clusters_location is None:
                raise ValueError(
                    "Provide either precomputed_cluster_ev_data_location or encoded_clusters_location."
                )
            if num_selected_clusters is None:
                raise ValueError(
                    "num_selected_clusters must be provided when using encoded_clusters_location."
                )
            self.num_selected_clusters = int(num_selected_clusters)
            if self.num_selected_clusters <= 0:
                raise ValueError("num_selected_clusters must be > 0")
            count_dtype = np.uint16 if self.num_shots <= np.iinfo(np.uint16).max else np.uint32
            self.encoded_clusters = np.memmap(
                encoded_clusters_location,
                dtype=count_dtype,
                mode="r",
                shape=(self.num_selected_clusters, 3, 2 ** self.num_qubits),
            )
            self.feature_source_path = str(Path(encoded_clusters_location).resolve())

        self.usable_sample_indices = np.load(usable_sample_indices_location).astype(np.int64,
                                                                                    copy=False)
        if self.usable_sample_indices.ndim != 1:
            raise ValueError("usable_sample_indices must be a 1D array.")
        self.num_samples = int(self.usable_sample_indices.shape[0])

        compact_dtype = np.uint16 if self.num_selected_clusters <= np.iinfo(
            np.uint16).max else np.uint32
        self.compact_cluster_map = np.memmap(
            compact_cluster_map_location,
            dtype=compact_dtype,
            mode="r",
            shape=(self.num_samples * 50,),
        )
        if self.compact_cluster_map.size > 0:
            max_cluster = int(self.compact_cluster_map.max())
            if max_cluster >= self.num_selected_clusters:
                raise ValueError(
                    f"compact_cluster_map has out-of-range compact IDs (max {max_cluster}, "
                    f"num_selected_clusters={self.num_selected_clusters})."
                )

        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

        self.target_image = target_image
        self.layer_img_num_map = None
        self.meltpool_dir = meltpool_dir
        self.image_transform = None
        if self.target_image:
            if layer_img_num_file is None or meltpool_dir is None:
                raise ValueError("layer_img_num_file must be provided if target_image is True")
            with open(layer_img_num_file, "rb") as f:
                self.layer_img_num_map = pickle.load(f)
            self.image_transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor()
            ])

        # One-time runtime summary so training logs clearly show what real-QC dataset is used.
        total_sequence_rows = self.num_samples * self.prev_time_steps
        source_label = (
            Path(precomputed_cluster_ev_metadata_location).name
            if precomputed_cluster_ev_metadata_location is not None
            else Path(self.feature_source_path).name
        )
        print(
            "[KMeansRealQuantumSubsetDataset] "
            f"mode={self.feature_source_mode}, source={source_label}, "
            f"selected_clusters={self.num_selected_clusters}, samples={self.num_samples}, "
            f"rows={total_sequence_rows}, prev_time_steps={self.prev_time_steps}, "
            f"features={self.num_features} (base={self.base_feature_dim}, "
            f"shot_feature={self.include_shot_feature}), shots={self.num_shots}"
        )

    def __len__(self):
        return self.num_samples

    @staticmethod
    def _gather_unique_rows(arr, indices):
        unique_indices, inverse = np.unique(indices, return_inverse=True)
        unique_rows = arr[unique_indices]
        return unique_rows, inverse

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.num_samples}.")

        original_sample_idx = int(self.usable_sample_indices[idx])
        compact_cluster_indices = self.compact_cluster_map[
            50 * idx + (50 - self.prev_time_steps):50 * (idx + 1)
        ]

        if self.precomputed_cluster_evs is not None:
            # Fast path: gather EV rows directly from precomputed cache.
            unique_pp, inverse = self._gather_unique_rows(
                self.precomputed_cluster_evs, compact_cluster_indices
            )
            pp = unique_pp[inverse]
        else:
            # Compatibility path: compute EVs from raw real-QC counts on demand.
            unique_counts, inverse = self._gather_unique_rows(
                self.encoded_clusters, compact_cluster_indices
            )
            unique_pp = compute_all_expectation_values(
                unique_counts, self.observables, self.num_shots
            ).astype(np.float32, copy=False)
            pp = unique_pp[inverse]

        if self.include_shot_feature:
            pp_with_shot = np.empty((self.prev_time_steps, self.num_features), dtype=np.float32)
            pp_with_shot[:, :self.base_feature_dim] = pp
            pp_with_shot[:, -1] = np.float32(1.0 / np.sqrt(self.num_shots))
            pp_tensor = torch.from_numpy(pp_with_shot)
        else:
            pp_tensor = torch.from_numpy(pp)

        target = self._get_target(original_sample_idx)
        return pp_tensor, target

    def _get_target(self, original_sample_idx: int):
        if self.target_image:
            return self._get_image_from_idx(original_sample_idx)
        return self.target_latent_vectors[original_sample_idx]

    def _get_image_from_idx(self, original_sample_idx: int):
        layer_num, img_num = self.layer_img_num_map[original_sample_idx]
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{img_num + 1:05d}.png"
        image = Image.open(img_path)
        image = self.image_transform(image)
        return image


class KMeansStochasticShotMeltpoolDataset(Dataset):
    """
    KMeans dataset that uses a single high-shot counts file (e.g., 4096 shots) and performs
    stochastic without-replacement subsampling on-the-fly for lower shot values.

    Dataset indexing layout:
        idx = shot_idx * num_samples + original_sample_idx
    """

    def __init__(
            self,
            encoded_clusters_location: str,
            full_shots: int,
            shot_values,
            target_latent_vectors_location: str,
            index_location: str,
            cluster_map_location: str,
            target_image: bool = False,
            layer_img_num_file: str = None,
            meltpool_dir: str = None,
            prev_time_steps: int = 50,
            num_qubits: int = 11,
            num_clusters: int = 50000,
            random_seed: int = 42,
    ):
        if not shot_values:
            raise ValueError("shot_values must contain at least one value.")
        if prev_time_steps > 50 or prev_time_steps <= 0:
            raise ValueError("prev_time_steps must be between 1 and 50")
        self.shot_values = [int(s) for s in shot_values]
        if any(s <= 0 for s in self.shot_values):
            raise ValueError("All shot_values must be > 0.")
        if any(s > int(full_shots) for s in self.shot_values):
            raise ValueError("All shot_values must be <= full_shots.")
        self.full_shots = int(full_shots)
        self.num_shot_values = len(self.shot_values)
        self.min_shots = min(self.shot_values)
        self.max_shots = max(self.shot_values)

        self.prev_time_steps = prev_time_steps
        self.num_qubits = num_qubits
        self.num_clusters = num_clusters
        self.observables = get_observables(self.num_qubits)
        self.base_feature_dim = len(self.observables)
        self.num_features = self.base_feature_dim + 1
        self.random_seed = int(random_seed)
        self._rng_by_worker = {}

        memmap_shape = (self.num_clusters, 3, 2 ** self.num_qubits)
        self.encoded_clusters = np.memmap(
            encoded_clusters_location,
            dtype=np.uint16,
            mode="r",
            shape=memmap_shape,
        )

        self.target_image = target_image
        self.layer_img_num_map = None
        self.meltpool_dir = meltpool_dir
        self.image_transform = None
        if self.target_image:
            if layer_img_num_file is None or meltpool_dir is None:
                raise ValueError("layer_img_num_file must be provided if target_image is True")
            with open(layer_img_num_file, "rb") as f:
                self.layer_img_num_map = pickle.load(f)
            self.image_transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor()
            ])

        with open(index_location, "rb") as f:
            self.index_map = pickle.load(f)
        self.num_samples = len(self.index_map)
        self.num_expanded_samples = self.num_samples * self.num_shot_values

        cluster_map_dtype = np.uint16 if self.num_clusters <= np.iinfo(np.uint16).max else np.uint32
        self.cluster_map = np.memmap(
            cluster_map_location,
            dtype=cluster_map_dtype,
            mode='r',
            shape=(self.num_samples * 50,),
        )
        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

        print(
            "[KMeansStochasticShotMeltpoolDataset] "
            f"mode=stochastic_resample, samples={self.num_samples}, expanded_samples={self.num_expanded_samples}, "
            f"rows={self.num_expanded_samples * self.prev_time_steps}, clusters={self.num_clusters}, "
            f"full_shots={self.full_shots}, shots={self.shot_values}, features={self.num_features}"
        )

    def __len__(self):
        return self.num_expanded_samples

    @staticmethod
    def _gather_unique_encoded_clusters(encoded_clusters, cluster_indices):
        """
        Gather unique cluster rows and return inverse map so repeated cluster IDs share the same
        sampled expectation values within one sample.
        """
        unique_indices, inverse = np.unique(cluster_indices, return_inverse=True)
        unique_encoded = encoded_clusters[unique_indices]
        return unique_encoded, inverse

    def _get_rng(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else -1
        rng = self._rng_by_worker.get(worker_id)
        if rng is None:
            # Keep per-worker RNG state so repeated epochs continue stochastic draws.
            seed = self.random_seed + (worker_id + 1) * 1000003
            rng = np.random.default_rng(seed)
            self._rng_by_worker[worker_id] = rng
        return rng

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.num_expanded_samples:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {self.num_expanded_samples}.")

        shot_idx = idx // self.num_samples
        original_sample_idx = idx % self.num_samples
        num_shots = self.shot_values[shot_idx]

        cluster_indices = self.cluster_map[
            50 * (original_sample_idx + 1) - self.prev_time_steps:50 * (original_sample_idx + 1)
        ]
        unique_counts, inverse = self._gather_unique_encoded_clusters(self.encoded_clusters,
                                                                      cluster_indices)

        # compute_all_expectation_values uses precomputed eigenvectors + matrix multiplications.
        unique_pp = compute_all_expectation_values(
            unique_counts,
            self.observables,
            num_shots,
            rng=self._get_rng(),
        ).astype(np.float32, copy=False)
        pp = unique_pp[inverse]

        pp_with_shots = np.empty((self.prev_time_steps, self.num_features), dtype=np.float32)
        pp_with_shots[:, :self.base_feature_dim] = pp
        log_shots = np.log(num_shots)
        scaled_shots = (log_shots - np.log(self.min_shots)) / (
                np.log(self.max_shots) - np.log(self.min_shots))
        pp_with_shots[:, -1] = scaled_shots

        pp_tensor = torch.from_numpy(pp_with_shots)
        target = self._get_target(original_sample_idx)
        return pp_tensor, target

    def _get_target(self, idx):
        if self.target_image:
            return self._get_image_from_idx(idx)
        return self.target_latent_vectors[idx]

    def _get_image_from_idx(self, idx: int):
        layer_num, img_num = self.layer_img_num_map[idx]
        img_path = self.meltpool_dir + f"/Processed_L{layer_num:04d}/frame{img_num + 1:05d}.png"
        image = Image.open(img_path)
        image = self.image_transform(image)
        return image


class KMeansPrecomputedDataset(Dataset):
    """
    Dataset for precomputed expectation-value features produced by
    precompute_sampled_expectations.py.

    This dataset expects a metadata JSON file that includes memmap shape info and an
    expanded-index memmap that maps each expanded sample row to the original sample index.
    """

    def __init__(self,
                 metadata_location: str,
                 target_latent_vectors_location: str,
                 expanded_index_location: str = None,
                 data_location: str = None):
        with open(metadata_location, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.metadata = metadata
        self.data_location = data_location or metadata["data_path"]
        self.expanded_index_location = expanded_index_location or metadata["expanded_index_path"]

        if "shape" not in metadata or len(metadata["shape"]) != 3:
            raise ValueError("Metadata must include 3D 'shape': [num_samples, prev_time_steps, num_features].")

        self.shape = tuple(metadata["shape"])
        self.dtype = np.float32 if metadata.get("dtype", "float32") == "float32" else np.float32

        self.x = np.memmap(
            self.data_location,
            dtype=self.dtype,
            mode='r',
            shape=self.shape
        )

        self.expanded_index = np.memmap(
            self.expanded_index_location,
            dtype=np.int64,
            mode='r',
            shape=(self.shape[0],)
        )

        self.target_latent_vectors = torch.load(target_latent_vectors_location, map_location="cpu")

        print(
            "[KMeansPrecomputedDataset] "
            f"samples={self.shape[0]}, rows={self.shape[0] * self.shape[1]}, "
            f"prev_time_steps={self.shape[1]}, features={self.shape[2]}, "
            f"data={Path(self.data_location).name}, metadata={Path(metadata_location).name}"
        )

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        pp = self.x[idx]
        original_sample_idx = int(self.expanded_index[idx])
        target = self.target_latent_vectors[original_sample_idx]

        pp = torch.tensor(pp, dtype=torch.float32)  # Convert to torch tensor
        return pp, target


if __name__ == "__main__":

    # Test the k-manes dataset
    # dataset = KMeansMeltpoolDataset(
    #     encoded_clusters_location="process_parameters/kmeans/encoded_50000clusters_mb_iso10_1blocks_sampled.mmap",
    #     target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
    #     index_location="process_parameters/test_data_index_map.pkl",
    #     cluster_map_location="process_parameters/kmeans/test_50000cluster_mapping.npy",
    #     sampled=True,
    #     min_shots=1024,
    #     max_shots=2048
    # )

    # loader = DataLoader(dataset, batch_size=64, shuffle=False)
    # prev_t = time.time()
    # for pp, target, num_shots in loader:
    #     new_t = time.time()
    #     print(f"Batch time: {new_t - prev_t:.4f} seconds")
    #     prev_t = new_t

    # dataset_iter = iter(dataset)
    #
    # for i in range(5):
    #     pp_i, target_i, num_shots = next(dataset_iter)
    #     print(f"Sample {i}:")
    #     print(f"Input features (encoded cluster center): {pp_i}")
    #     # print(f"PP shape: {pp_i.shape}")
    #     # print(f"Target latent vector: {target_i}")
    #     # print(f"Number of shots used in encoding: {num_shots}")
    #     print()

    # test_precomputed_dataset = KMeansPrecomputedDataset(
    #     metadata_location="./process_parameters/sampled_data"
    #                       "/test_precomputed_sampled_50000clusters_5shots_1024-4096_metadata.json",
    #     target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
    #     expanded_index_location="./process_parameters/sampled_data"
    #                             "/test_precomputed_sampled_50000clusters_5shots_1024-4096_expanded_index.mmap",
    #     data_location="./process_parameters/sampled_data"
    #                   "/test_precomputed_sampled_50000clusters_5shots_1024-4096_data.mmap"
    # )
    # print(f"Dataset size: {len(test_precomputed_dataset)}")

    # dataset = KMeansMultiShotMeltpoolDataset(
    #     shot_values=[256, 512, 1024, 2048, 4096],
    #     target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
    #     index_location="process_parameters/test_data_index_map.pkl",
    #     cluster_map_location="process_parameters/kmeans/test_50000cluster_mapping.npy",
    #     precomputed_cluster_ev_metadata_location="process_parameters/kmeans/multishot_cluster_ev_cache_metadata.json",
    #     precomputed_cluster_ev_data_location="process_parameters/kmeans/multishot_cluster_ev_cache_data.mmap",
    # )

    # -------- Real-QC subset smoke test --------
    # This test runs only when the expected real-QC subset artifacts exist.
    real_qc_required = [
        Path("./process_parameters/quantum_data/quantum_encoded_clusters.mmap"),
        Path("./process_parameters/quantum_data/usable_sample_indices_test.npy"),
        Path("./process_parameters/quantum_data/compact_cluster_map_test.mmap"),
        Path("./process_parameters/test_latent_vectors.pt"),
    ]
    real_qc_precomputed_ev = Path("./process_parameters/quantum_data/cluster_ev_cache.mmap")
    real_qc_precomputed_ev_meta = Path(
        "./process_parameters/quantum_data/cluster_ev_cache_metadata.json"
    )
    if all(p.exists() for p in real_qc_required):
        print("Running KMeansRealQuantumSubsetDataset smoke test...")
        precomputed_ev_location = str(
            real_qc_precomputed_ev) if real_qc_precomputed_ev.exists() else None
        precomputed_ev_meta_location = (
            str(real_qc_precomputed_ev_meta) if real_qc_precomputed_ev_meta.exists() else None
        )
        real_qc_dataset = KMeansRealQuantumSubsetDataset(
            encoded_clusters_location=str(
                real_qc_required[0]) if precomputed_ev_location is None else None,
            precomputed_cluster_ev_data_location=precomputed_ev_location,
            precomputed_cluster_ev_metadata_location=precomputed_ev_meta_location,
            usable_sample_indices_location=str(real_qc_required[1]),
            compact_cluster_map_location=str(real_qc_required[2]),
            target_latent_vectors_location=str(real_qc_required[3]),
            num_qubits=11,
            num_shots=4096,
            prev_time_steps=50,
            include_shot_feature=False,
        )
        print(f"Real-QC subset dataset size: {len(real_qc_dataset)}")
        real_qc_iter = iter(real_qc_dataset)
        for i in range(min(3, len(real_qc_dataset))):
            pp_i, target_i = next(real_qc_iter)
            print(
                f"[Real-QC] Sample {i}: pp shape={tuple(pp_i.shape)}, target shape={tuple(target_i.shape)}")
    else:
        print("Skipping real-QC subset smoke test (required files not found).")

    # -------- Stochastic shot dataset smoke test --------
    stochastic_required = [
        Path(
            "./process_parameters/kmeans/encoded_50000clusters_mb_iso10_1blocks_sampled_4096shots.mmap"),
        Path("./process_parameters/test_latent_vectors.pt"),
        Path("./process_parameters/test_data_index_map.pkl"),
        Path("./process_parameters/kmeans/test_50000cluster_mapping.npy"),
    ]
    if all(p.exists() for p in stochastic_required):
        print("\nRunning KMeansStochasticShotMeltpoolDataset smoke test...")
        dataset = KMeansStochasticShotMeltpoolDataset(
            encoded_clusters_location=str(stochastic_required[0]),
            full_shots=4096,
            shot_values=[256, 512, 1024, 2048, 4096],
            target_latent_vectors_location=str(stochastic_required[1]),
            index_location=str(stochastic_required[2]),
            cluster_map_location=str(stochastic_required[3]),
        )

        dataset_iter = iter(dataset)
        for i in range(3):
            pp_i, target_i = next(dataset_iter)
            print(
                f"[Stochastic] Sample {i}: pp shape={tuple(pp_i.shape)}, target shape={tuple(target_i.shape)}")
    else:
        print("Skipping stochastic-shot smoke test (required files not found).")
