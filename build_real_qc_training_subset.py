"""
Build strict real-QC training subset artifacts from KMeans cluster maps.

This utility creates split-specific artifacts that contain only samples fully covered by
real-quantum encoded selected clusters (all 50 timesteps in a sample must map to encoded IDs).

Outputs per split:
  - usable_sample_indices_<split>.npy
  - compact_cluster_map_<split>.mmap
and one metadata report:
  - real_qc_subset_metadata.json
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np

SAMPLE_LENGTH = 50


def _relative_path(path: Path, base_dir: Path) -> str:
    """
    Return a path relative to base_dir (portable across machines/layout roots).
    """
    return Path(os.path.relpath(path.resolve(), base_dir.resolve())).as_posix()


def _infer_cluster_map_dtype(
        map_path: Path,
        num_clusters: Optional[int],
        explicit_dtype: Optional[str],
) -> np.dtype:
    """
    Infer the dtype used by a flat cluster-map file.

    Priority:
      1) explicit dtype from CLI
      2) derive from known num_clusters (uint16 if <=65535 else uint32)
      3) infer from file-size divisibility checks
    """
    if explicit_dtype is not None:
        return np.dtype(explicit_dtype)
    if num_clusters is not None:
        return np.dtype(np.uint16 if num_clusters <= np.iinfo(np.uint16).max else np.uint32)

    file_size = map_path.stat().st_size
    candidates = []
    for candidate in (np.dtype(np.uint16), np.dtype(np.uint32)):
        if file_size % candidate.itemsize == 0:
            length = file_size // candidate.itemsize
            if length % SAMPLE_LENGTH == 0:
                candidates.append(candidate)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        raise ValueError(
            f"Could not infer cluster map dtype for '{map_path}'. "
            "Provide --cluster-map-dtype."
        )
    return np.dtype(np.uint16)


def _load_flat_cluster_map(map_path: Path, dtype: np.dtype) -> np.memmap:
    """Open a 1D memmap cluster map and validate expected SAMPLE_LENGTH alignment."""
    file_size = map_path.stat().st_size
    if file_size % dtype.itemsize != 0:
        raise ValueError(
            f"Cluster map file '{map_path}' size is not divisible by dtype itemsize {dtype.itemsize}."
        )
    length = file_size // dtype.itemsize
    if length % SAMPLE_LENGTH != 0:
        raise ValueError(
            f"Cluster map '{map_path}' length {length} is not multiple of {SAMPLE_LENGTH}."
        )
    return np.memmap(map_path, dtype=dtype, mode="r", shape=(length,))


def _build_split_subset_artifacts(
        split_name: str,
        cluster_map_path: Path,
        cluster_map_dtype: np.dtype,
        compact_id_map: np.ndarray,
        out_dir: Path,
) -> Dict[str, object]:
    """
    Build strict subset artifacts for one split.

    A sample is usable iff all 50 timesteps map to non-negative compact IDs.
    """
    cluster_map_flat = _load_flat_cluster_map(cluster_map_path, dtype=cluster_map_dtype)
    num_samples = cluster_map_flat.shape[0] // SAMPLE_LENGTH
    cluster_map_2d = cluster_map_flat.reshape(num_samples, SAMPLE_LENGTH)

    # Map original cluster IDs -> compact selected IDs (-1 means unavailable / unencoded).
    compact_map_rows = compact_id_map[cluster_map_2d.astype(np.int64, copy=False)]
    # Strict criterion: keep only samples with full 50/50 coverage.
    usable_mask = np.all(compact_map_rows >= 0, axis=1)
    usable_sample_indices = np.flatnonzero(usable_mask).astype(np.int64, copy=False)

    compact_rows = compact_map_rows[usable_sample_indices]
    if compact_rows.size > 0 and np.any(compact_rows < 0):
        raise RuntimeError(
            f"Internal error in split '{split_name}': compact map contains negative IDs after filtering."
        )

    num_selected_clusters = int(np.count_nonzero(compact_id_map >= 0))
    compact_dtype = np.uint16 if num_selected_clusters <= np.iinfo(np.uint16).max else np.uint32

    usable_indices_path = out_dir / f"usable_sample_indices_{split_name}.npy"
    compact_cluster_map_path = out_dir / f"compact_cluster_map_{split_name}.mmap"
    np.save(usable_indices_path, usable_sample_indices)

    compact_cluster_map = np.memmap(
        compact_cluster_map_path,
        dtype=compact_dtype,
        mode="w+",
        shape=(usable_sample_indices.shape[0] * SAMPLE_LENGTH,),
    )
    if usable_sample_indices.size > 0:
        # Flatten as contiguous [sample0_50, sample1_50, ...] for fast dataset slicing.
        compact_cluster_map[:] = compact_rows.reshape(-1).astype(compact_dtype, copy=False)
    compact_cluster_map.flush()

    usable_fraction = (
        float(usable_sample_indices.shape[0]) / float(num_samples) if num_samples > 0 else 0.0
    )
    return {
        "cluster_map_path": _relative_path(cluster_map_path, out_dir),
        "usable_sample_indices_path": _relative_path(usable_indices_path, out_dir),
        "compact_cluster_map_path": _relative_path(compact_cluster_map_path, out_dir),
        "num_samples_total": int(num_samples),
        "num_samples_usable": int(usable_sample_indices.shape[0]),
        "usable_fraction": float(usable_fraction),
        "compact_cluster_map_dtype": str(np.dtype(compact_dtype)),
    }


def build_real_qc_training_subset(
        selected_cluster_ids_path: Path,
        selected_id_to_compact_id_path: Path,
        train_cluster_map_path: Path,
        val_cluster_map_path: Path,
        test_cluster_map_path: Path,
        output_dir: Path,
        num_clusters: Optional[int] = None,
        cluster_map_dtype: Optional[str] = None,
        quantum_encoded_metadata_path: Optional[Path] = None,
):
    """
    Build train/val/test subset artifacts and report for real-QC training.

    If quantum_encoded_metadata_path is provided, only compact IDs known to be encoded are
    considered available. This is useful when encoding was interrupted and only a prefix of
    selected clusters was actually written.
    """
    if not selected_cluster_ids_path.exists():
        raise FileNotFoundError(f"selected_cluster_ids not found: {selected_cluster_ids_path}")
    if not selected_id_to_compact_id_path.exists():
        raise FileNotFoundError(
            f"selected_id_to_compact_id not found: {selected_id_to_compact_id_path}")
    for path in (train_cluster_map_path, val_cluster_map_path, test_cluster_map_path):
        if not path.exists():
            raise FileNotFoundError(f"cluster map not found: {path}")

    selected_cluster_ids = np.load(selected_cluster_ids_path).astype(np.int64, copy=False)
    compact_id_map = np.load(selected_id_to_compact_id_path).astype(np.int64, copy=False)
    if compact_id_map.ndim != 1:
        raise ValueError("selected_id_to_compact_id must be a 1D array.")
    if selected_cluster_ids.ndim != 1:
        raise ValueError("selected_cluster_ids must be a 1D array.")
    if selected_cluster_ids.size == 0:
        raise ValueError("selected_cluster_ids is empty.")

    if num_clusters is not None and compact_id_map.shape[0] != int(num_clusters):
        raise ValueError(
            "num_clusters does not match selected_id_to_compact_id length: "
            f"{num_clusters} vs {compact_id_map.shape[0]}"
        )

    inferred_num_selected = int(np.count_nonzero(compact_id_map >= 0))
    if inferred_num_selected != int(selected_cluster_ids.shape[0]):
        raise ValueError(
            "Mismatch between selected_cluster_ids size and selected_id_to_compact_id mapping."
        )

    # If real-QC encoding metadata is provided, only keep compact IDs that are actually encoded.
    # encode_selected_clusters_quantum.py writes selected clusters in compact-order prefix and
    # tracks progress in `next_index`.
    encoded_selected_clusters = inferred_num_selected
    if quantum_encoded_metadata_path is not None:
        if not quantum_encoded_metadata_path.exists():
            raise FileNotFoundError(
                f"quantum encoded metadata not found: {quantum_encoded_metadata_path}"
            )
        with open(quantum_encoded_metadata_path, "r", encoding="utf-8") as f:
            quantum_meta = json.load(f)

        meta_selected = int(quantum_meta.get("num_selected_clusters", inferred_num_selected))
        next_index = int(quantum_meta.get("next_index", meta_selected))
        encoded_selected_clusters = min(meta_selected, next_index)
        if encoded_selected_clusters <= 0:
            raise ValueError(
                "quantum encoded metadata indicates zero encoded selected clusters "
                f"(num_selected_clusters={meta_selected}, next_index={next_index})."
            )
        if encoded_selected_clusters > inferred_num_selected:
            raise ValueError(
                "quantum encoded metadata claims more encoded selected clusters than selection mapping supports: "
                f"{encoded_selected_clusters} > {inferred_num_selected}"
            )

        # Only first encoded_selected_clusters compact IDs are valid.
        # Mark remaining compact IDs as unavailable so samples using them are excluded.
        compact_id_map = compact_id_map.copy()
        compact_id_map[compact_id_map >= encoded_selected_clusters] = -1

    output_dir.mkdir(parents=True, exist_ok=True)

    inferred_dtype = _infer_cluster_map_dtype(
        train_cluster_map_path, num_clusters=num_clusters, explicit_dtype=cluster_map_dtype
    )
    splits = {
        "train": train_cluster_map_path,
        "val": val_cluster_map_path,
        "test": test_cluster_map_path,
    }
    split_reports = {}
    for split_name, split_path in splits.items():
        split_reports[split_name] = _build_split_subset_artifacts(
            split_name=split_name,
            cluster_map_path=split_path,
            cluster_map_dtype=inferred_dtype,
            compact_id_map=compact_id_map,
            out_dir=output_dir,
        )

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {
            "selected_cluster_ids_path": _relative_path(selected_cluster_ids_path, output_dir),
            "selected_id_to_compact_id_path": _relative_path(
                selected_id_to_compact_id_path, output_dir
            ),
            "num_selected_clusters": inferred_num_selected,
            "num_selected_clusters_encoded": int(encoded_selected_clusters),
            "num_clusters_total": int(compact_id_map.shape[0]),
        },
        "config": {
            "sample_length": SAMPLE_LENGTH,
            "cluster_map_dtype": str(inferred_dtype),
            "strict_all_50_timesteps_selected": True,
            "quantum_encoded_metadata_path": (
                _relative_path(quantum_encoded_metadata_path, output_dir)
                if quantum_encoded_metadata_path is not None else None
            ),
        },
        "splits": split_reports,
    }
    metadata_path = output_dir / "real_qc_subset_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote subset metadata: {metadata_path.resolve()}")
    for split_name in ("train", "val", "test"):
        report = split_reports[split_name]
        print(
            f"[{split_name}] usable: {report['num_samples_usable']}/{report['num_samples_total']} "
            f"({100.0 * report['usable_fraction']:.2f}%)"
        )
        print(f"  usable indices: {report['usable_sample_indices_path']}")
        print(f"  compact map:    {report['compact_cluster_map_path']}")


def _build_parser() -> argparse.ArgumentParser:
    """CLI for generating strict all-50-steps real-QC subset artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Build strict (all 50 timesteps selected) training subset artifacts for real-QC "
            "encoded selected clusters."
        )
    )
    parser.add_argument("--train-cluster-map", type=Path,
                        default=Path("./process_parameters/kmeans/train_50000cluster_mapping.npy"))
    parser.add_argument("--val-cluster-map", type=Path,
                        default=Path("./process_parameters/kmeans/val_50000cluster_mapping.npy"))
    parser.add_argument("--test-cluster-map", type=Path,
                        default=Path("./process_parameters/kmeans/test_50000cluster_mapping.npy"))
    parser.add_argument("--selected-cluster-ids", type=Path,
                        default=Path("./process_parameters/kmeans/selected_cluster_ids.npy"))
    parser.add_argument("--selected-id-to-compact-id", type=Path,
                        default="./process_parameters/kmeans/selected_id_to_compact_id.npy")
    parser.add_argument("--output-dir", type=Path, default=Path(
        "./process_parameters/quantum_data"))
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--cluster-map-dtype", choices=["uint16", "uint32"], default=None)
    parser.add_argument(
        "--quantum-encoded-metadata",
        type=Path,
        default=Path("./process_parameters/quantum_data/quantum_encoded_clusters_metadata.json"),
        help=(
            "Metadata JSON from encode_selected_clusters_quantum.py; used to infer how many "
            "selected clusters are actually encoded."
        ),
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    build_real_qc_training_subset(
        selected_cluster_ids_path=args.selected_cluster_ids,
        selected_id_to_compact_id_path=args.selected_id_to_compact_id,
        train_cluster_map_path=args.train_cluster_map,
        val_cluster_map_path=args.val_cluster_map,
        test_cluster_map_path=args.test_cluster_map,
        output_dir=args.output_dir,
        num_clusters=args.num_clusters,
        cluster_map_dtype=args.cluster_map_dtype,
        quantum_encoded_metadata_path=args.quantum_encoded_metadata,
    )
