"""
Precompute expectation-value (EV) features for real-QC encoded clusters.

This utility is intended for the real-QC subset training path, where cluster counts are already
encoded on a quantum backend and stored in:
    (num_selected_clusters, 3, 2**num_qubits)

Instead of recomputing expectation values at dataset runtime, this script computes and stores a
single float32 EV vector per encoded selected cluster:
    (num_selected_clusters_encoded, num_features)

The number of clusters to process is inferred from
`quantum_encoded_clusters_metadata.json`:
  - `num_selected_clusters` gives the total selected set size.
  - `next_index` indicates how many selected clusters were actually encoded so far.
  - We use `min(num_selected_clusters, next_index)` as the encoded prefix length.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tqdm

from utils import compute_all_expectation_values, get_observables


def _relative_path(path: Path, base_dir: Path) -> str:
    """
    Return a path string relative to `base_dir` when possible.

    Uses `os.path.relpath` fallback so this works even when `path` is not under `base_dir`.
    """
    path = path.resolve()
    base_dir = base_dir.resolve()
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return os.path.relpath(str(path), str(base_dir))


def _infer_cluster_counts_from_quantum_metadata(quantum_encoded_metadata_location: str):
    """
    Infer selected/encoded cluster counts from quantum encoding metadata.

    Args:
        quantum_encoded_metadata_location: Path to metadata JSON written by
            `encode_selected_clusters_quantum.py`.

    Returns:
        Tuple of:
            total_selected_clusters (int),
            encoded_selected_clusters (int),
            quantum_meta (dict),
            meta_path (Path)

    Raises:
        FileNotFoundError: If the metadata file does not exist.
        ValueError: If required keys are missing or inferred counts are invalid.
    """
    meta_path = Path(quantum_encoded_metadata_location).resolve()
    if not meta_path.exists():
        raise FileNotFoundError(f"quantum encoded metadata file not found: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        quantum_meta = json.load(f)

    if "num_selected_clusters" not in quantum_meta:
        raise ValueError(
            "quantum encoded metadata is missing required key: num_selected_clusters"
        )

    total_selected_clusters = int(quantum_meta["num_selected_clusters"])
    if total_selected_clusters <= 0:
        raise ValueError(
            "quantum encoded metadata has invalid num_selected_clusters "
            f"({total_selected_clusters})."
        )

    next_index = int(quantum_meta.get("next_index", total_selected_clusters))
    encoded_selected_clusters = min(total_selected_clusters, next_index)
    if encoded_selected_clusters <= 0:
        raise ValueError(
            "quantum encoded metadata indicates zero encoded selected clusters "
            f"(num_selected_clusters={total_selected_clusters}, next_index={next_index})."
        )

    return total_selected_clusters, encoded_selected_clusters, quantum_meta, meta_path


def precompute_real_qc_cluster_expectations(
        encoded_clusters_location: str,
        output_data_location: str,
        output_metadata_location: str,
        quantum_encoded_metadata_location: str = None,
        num_qubits: int = 11,
        num_shots: int = 4096,
        flush_every_clusters: int = 1000,
):
    """
    Precompute cluster-level EV features from real-QC encoded counts.

    The script reads encoded count tensors from `encoded_clusters_location`, computes EV features
    per cluster using `compute_all_expectation_values`, and writes a memmap EV cache plus metadata.
    The number of clusters processed is inferred from quantum encoding metadata (see module docs).

    Args:
        encoded_clusters_location: Memmap file with encoded counts. Expected shape:
            (N, 3, 2**num_qubits), where N is the encoded selected cluster prefix.
        output_data_location: Output memmap path for EV cache (float32).
        output_metadata_location: Output JSON metadata path for provenance and shape/config.
        quantum_encoded_metadata_location: Metadata JSON path used to infer selected/encoded
            cluster counts.
        num_qubits: Number of qubits used for encoding.
        num_shots: Number of shots per basis in the encoded counts file.
        flush_every_clusters: Flush EV memmap every N clusters to limit data loss risk on long runs.

    Raises:
        FileNotFoundError: If required input files do not exist.
        ValueError: If numeric arguments or metadata values are invalid.
    """
    if num_shots <= 0:
        raise ValueError("num_shots must be > 0.")
    if flush_every_clusters <= 0:
        raise ValueError("flush_every_clusters must be > 0.")

    encoded_path = Path(encoded_clusters_location).resolve()
    if not encoded_path.exists():
        raise FileNotFoundError(f"encoded clusters file not found: {encoded_path}")

    output_data_path = Path(output_data_location).resolve()
    output_metadata_path = Path(output_metadata_location).resolve()
    output_data_path.parent.mkdir(parents=True, exist_ok=True)
    output_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_metadata_path.parent

    # Infer how many selected clusters were actually encoded (possibly partial run).
    (
        inferred_total_selected,
        inferred_encoded_selected,
        quantum_meta,
        quantum_meta_path,
    ) = _infer_cluster_counts_from_quantum_metadata(quantum_encoded_metadata_location)
    clusters_to_precompute = inferred_encoded_selected

    observables = get_observables(num_qubits)
    num_features = len(observables)
    ev_shape = (clusters_to_precompute, num_features)

    count_dtype = np.uint16 if num_shots <= np.iinfo(np.uint16).max else np.uint32
    encoded_clusters = np.memmap(
        str(encoded_path),
        dtype=count_dtype,
        mode="r",
        shape=(clusters_to_precompute, 3, 2 ** num_qubits),
    )

    evs = np.memmap(
        str(output_data_path),
        dtype=np.float32,
        mode="w+",
        shape=ev_shape,
    )

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "encoded_clusters_path": _relative_path(encoded_path, metadata_dir),
        "output_ev_data_path": _relative_path(output_data_path, metadata_dir),
        "num_selected_clusters": int(clusters_to_precompute),
        "num_selected_clusters_total": (
            int(inferred_total_selected) if inferred_total_selected is not None else int(
                clusters_to_precompute)
        ),
        "num_selected_clusters_encoded": (
            int(inferred_encoded_selected) if inferred_encoded_selected is not None else int(
                clusters_to_precompute)
        ),
        "quantum_encoded_metadata_path": (
            _relative_path(quantum_meta_path,
                           metadata_dir) if quantum_meta_path is not None else None
        ),
        "quantum_encoded_metadata_next_index": (
            int(quantum_meta.get(
                "next_index")) if quantum_meta is not None and "next_index" in quantum_meta else None
        ),
        "num_qubits": int(num_qubits),
        "num_shots": int(num_shots),
        "num_features": int(num_features),
        "dtype": "float32",
        "shape": list(ev_shape),
        "status": "in_progress",
    }
    with open(output_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Each cluster is deterministic here (no resampling): one EV vector per encoded selected ID.
    for cluster_idx in tqdm.tqdm(range(clusters_to_precompute), desc="Precomputing real-QC EVs"):
        counts_one = encoded_clusters[cluster_idx:cluster_idx + 1]
        ev = compute_all_expectation_values(counts_one, observables, num_shots)[0]
        evs[cluster_idx, :] = ev.astype(np.float32, copy=False)

        if ((cluster_idx + 1) % flush_every_clusters == 0) or (
                cluster_idx + 1 == clusters_to_precompute):
            evs.flush()

    metadata["status"] = "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(output_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved EV data: {output_data_path}")
    print(f"Saved metadata: {output_metadata_path}")


def _build_parser():
    """Build CLI parser for real-QC EV cache precomputation."""
    parser = argparse.ArgumentParser(
        description="Precompute expectation values for real-QC encoded selected clusters."
    )
    parser.add_argument("--encoded-clusters-location", type=str,
                        default="./process_parameters/quantum_data/quantum_encoded_clusters.mmap")
    parser.add_argument("--output-data-location", type=str,
                        default="./process_parameters/quantum_data/cluster_ev_cache.mmap")
    parser.add_argument("--output-metadata-location", type=str,
                        default="./process_parameters/quantum_data/cluster_ev_cache_metadata.json")
    parser.add_argument(
        "--quantum-encoded-metadata-location",
        type=str,
        default="./process_parameters/quantum_data/quantum_encoded_clusters_metadata.json",
        help=(
            "Path to quantum encoding metadata JSON used to infer selected and encoded cluster counts. "
            "If omitted, --num-selected-clusters is required."
        ),
    )
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--num-shots", type=int, default=4096)
    parser.add_argument("--flush-every-clusters", type=int, default=1000)
    return parser


if __name__ == "__main__":
    # Typical usage:
    # python precompute_real_qc_cluster_expectations.py \
    #   --encoded-clusters-location process_parameters/quantum_data/quantum_encoded_clusters.mmap \
    #   --quantum-encoded-metadata-location process_parameters/quantum_data/quantum_encoded_clusters_metadata.json \
    #   --output-data-location process_parameters/quantum_data/real_qc_subset/real_qc_cluster_ev_cache_data.mmap \
    #   --output-metadata-location process_parameters/quantum_data/real_qc_subset/real_qc_cluster_ev_cache_metadata.json
    args = _build_parser().parse_args()
    precompute_real_qc_cluster_expectations(
        encoded_clusters_location=args.encoded_clusters_location,
        output_data_location=args.output_data_location,
        output_metadata_location=args.output_metadata_location,
        quantum_encoded_metadata_location=args.quantum_encoded_metadata_location,
        num_qubits=args.num_qubits,
        num_shots=args.num_shots,
        flush_every_clusters=args.flush_every_clusters,
    )
