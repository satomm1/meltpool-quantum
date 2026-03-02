import argparse
import json
import pickle
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

import numpy as np
import tqdm

from utils import compute_all_expectation_values, get_observables


def precompute_kmeans_sampled_expectations(
    encoded_clusters_location: str,
    cluster_map_location: str,
    index_location: str,
    min_shots: int = 1,
    max_shots: int = 4096,
    num_qubits: int = 11,
    num_clusters: int = 50000,
        output_dir: str = None,
        dataset: str = "train",
        resume: bool = False,
        flush_every_samples: int = 250,
):
    """
    Precompute sampled expectation-value features and save to a float32 memmap.

    Output layout is expanded by shot-count variants:
        output_idx = sample_idx * num_shot_values + shot_idx

    Saved data shape:
        (num_samples * num_shot_values, prev_time_steps, num_features)

    where:
        num_features = 3 * num_qubits + 1
    """
    if min_shots <= 0 or max_shots < min_shots:
        raise ValueError("Require 0 < min_shots <= max_shots")
    shot_values = _powers_of_two_in_range(min_shots=min_shots, max_shots=max_shots)
    num_shot_values = len(shot_values)

    if flush_every_samples <= 0:
        raise ValueError("flush_every_samples must be > 0")

    output_data_location, output_expanded_index_location, output_metadata_location = _resolve_output_paths(
        cluster_map_location=cluster_map_location,
        min_shots=min_shots,
        max_shots=max_shots,
        num_clusters=num_clusters,
        output_dir=output_dir,
        dataset=dataset
    )

    with open(index_location, "rb") as f:
        index_map = pickle.load(f)
    num_samples = len(index_map)

    encoded_clusters = np.memmap(
        encoded_clusters_location,
        dtype=np.uint16,
        mode="r",
        shape=(num_clusters, 3, 2 ** num_qubits),
    )
    cluster_map = np.memmap(
        cluster_map_location,
        dtype=np.uint16,
        mode="r",
        shape=(num_samples * 50,),
    )

    observables = get_observables(num_qubits)
    base_feature_dim = len(observables)
    num_features = base_feature_dim + 1

    num_sequences_expanded = num_samples * num_shot_values
    output_shape = (num_sequences_expanded, 50, num_features)
    progress_state_location = f"{output_metadata_location}.progress.json"

    if resume:
        if not Path(output_data_location).exists() or not Path(
                output_expanded_index_location).exists():
            raise FileNotFoundError(
                "Resume requested but output files do not exist. "
                "Run without --resume first to create them."
            )
        memmap_mode = "r+"
    else:
        memmap_mode = "w+"

    output_data = np.memmap(
        output_data_location,
        dtype=np.float32,
        mode=memmap_mode,
        shape=output_shape,
    )

    expanded_index = np.memmap(
        output_expanded_index_location,
        dtype=np.int64,
        mode=memmap_mode,
        shape=(num_sequences_expanded),
    )

    metadata = {
        "data_path": str(Path(output_data_location).resolve()),
        "expanded_index_path": str(Path(output_expanded_index_location).resolve()),
        "progress_state_path": str(Path(progress_state_location).resolve()),
        "num_samples_original": int(num_samples),
        "num_shot_values": int(num_shot_values),
        "shot_values": [int(s) for s in shot_values],
        "num_samples_expanded": int(num_sequences_expanded),
        "num_rows_flattened": int(num_sequences_expanded * 50),
        "num_qubits": int(num_qubits),
        "num_features": int(num_features),
        "base_feature_dim_without_shot": int(base_feature_dim),
        "min_shots": int(min_shots),
        "max_shots": int(max_shots),
        "dtype": "float32",
        "shape": list(output_shape),
        "dataset": dataset,
        "status": "in_progress",
    }
    with open(output_metadata_location, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    start_sample_idx = 0
    if resume:
        if not Path(progress_state_location).exists():
            if Path(output_metadata_location).exists():
                with open(output_metadata_location, "r", encoding="utf-8") as f:
                    existing_metadata = json.load(f)
                if existing_metadata.get("status") == "completed":
                    print("Run already completed. Nothing to resume.")
                    return
            raise FileNotFoundError(
                "Resume requested but no progress state file was found: "
                f"{progress_state_location}"
            )
        with open(progress_state_location, "r", encoding="utf-8") as f:
            progress_state = json.load(f)

        start_sample_idx = int(progress_state.get("next_sample_idx", 0))

    for sample_idx in tqdm.tqdm(range(start_sample_idx, num_samples), desc="Precomputing samples",
                                unit="sample",
                                mininterval=1.0, maxinterval=10.0, initial=start_sample_idx,
                                total=num_samples):
        start = 50 * sample_idx
        end = 50 * (sample_idx + 1)
        cluster_indices = cluster_map[start:end]
        counts = encoded_clusters[cluster_indices]

        for shot_idx, num_shots in enumerate(shot_values):
            output_idx = sample_idx * num_shot_values + shot_idx

            pp = compute_all_expectation_values(counts, observables, num_shots)
            output_data[output_idx, :, :base_feature_dim] = pp.astype(np.float32, copy=False)
            output_data[output_idx, :, -1] = np.float32(1.0 / np.sqrt(num_shots))

            # Store the mapping from expanded index back to original sample index for reference
            expanded_index[output_idx] = sample_idx

        if ((sample_idx + 1) % flush_every_samples == 0) or (sample_idx + 1 == num_samples):
            output_data.flush()
            expanded_index.flush()
            progress_state = {
                "next_sample_idx": sample_idx + 1,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            with open(progress_state_location, "w", encoding="utf-8") as f:
                json.dump(progress_state, f, indent=2)

    metadata["status"] = "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()

    with open(output_metadata_location, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Successful completion; no resume checkpoint needed anymore.
    progress_path = Path(progress_state_location)
    if progress_path.exists():
        progress_path.unlink()

    print("Done.")
    print(f"Saved data memmap: {output_data_location}")
    print(f"Saved expanded index memmap: {output_expanded_index_location}")
    print(f"Saved metadata json: {output_metadata_location}")

def _resolve_output_paths(
    cluster_map_location: str,
    min_shots: int,
    max_shots: int,
    num_clusters: int,
    output_dir: Optional[str],
        dataset: str
):
    auto_prefix = (
        f"{dataset}_precomputed_sampled_"
        f"{num_clusters}clusters"
        f"_pow2shots_{min_shots}-{max_shots}"
    )
    auto_prefix = auto_prefix.replace(" ", "_")

    resolved_output_dir = Path(output_dir) if output_dir else Path(cluster_map_location).resolve().parent
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    output_data_location = str((resolved_output_dir / f"{auto_prefix}_data.mmap").resolve())
    output_expanded_index_location = str(
        (resolved_output_dir / f"{auto_prefix}_expanded_index.mmap").resolve())
    output_metadata_location = str((resolved_output_dir / f"{auto_prefix}_metadata.json").resolve())

    return output_data_location, output_expanded_index_location, output_metadata_location


def _powers_of_two_in_range(min_shots: int, max_shots: int):
    shots = []
    current = 1
    while current < min_shots:
        current <<= 1
    while current <= max_shots:
        shots.append(current)
        current <<= 1
    if not shots:
        raise ValueError(
            f"No power-of-two shot counts in range [{min_shots}, {max_shots}]"
        )
    return shots


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Precompute sampled expectation-value dataset for KMeans meltpool data."
    )
    parser.add_argument("--encoded-clusters-location", required=True)
    parser.add_argument("--cluster-map-location", required=True)
    parser.add_argument("--index-location", required=True)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for auto-generated output names when output file paths are omitted.",
    )
    parser.add_argument("--dataset", type=str, help="[train, val, test]", default="train")
    parser.add_argument("--min-shots", type=int, default=1024)
    parser.add_argument("--max-shots", type=int, default=4096)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume an interrupted run from the progress state file.",
    )
    parser.add_argument(
        "--flush-every-samples",
        type=int,
        default=250,
        help="Flush memmaps and write progress state every N samples.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    precompute_kmeans_sampled_expectations(
        encoded_clusters_location=args.encoded_clusters_location,
        cluster_map_location=args.cluster_map_location,
        index_location=args.index_location,
        min_shots=args.min_shots,
        max_shots=args.max_shots,
        num_qubits=args.num_qubits,
        num_clusters=args.num_clusters,
        output_dir=args.output_dir,
        dataset=args.dataset,
        resume=args.resume,
        flush_every_samples=args.flush_every_samples,
    )
