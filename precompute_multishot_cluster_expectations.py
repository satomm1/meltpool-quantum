import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tqdm

from utils import compute_all_expectation_values, get_observables


def precompute_multishot_cluster_expectations(
        encoded_clusters_path,
        shot_values,
        output_dir=None,
        cache_prefix="multishot_cluster_ev_cache",
        num_clusters=50000,
        num_qubits=11,
        flush_every_clusters=1000,
        overwrite=False,
):
    if not shot_values:
        raise ValueError("shot_values must contain at least one value.")
    if any(int(s) <= 0 for s in shot_values):
        raise ValueError("All shot_values must be > 0.")
    if flush_every_clusters <= 0:
        raise ValueError("flush_every_clusters must be > 0.")

    shot_values = [int(s) for s in shot_values]
    encoded_clusters_files = []
    encoded_clusters_prefix = f"encoded_{num_clusters}clusters_mb_iso10_1blocks_sampled_"
    for shot in shot_values:
        expected_filename = f"{encoded_clusters_prefix}{shot}shots.mmap"
        expected_path = Path(encoded_clusters_path) / expected_filename
        if not expected_path.exists():
            raise FileNotFoundError(f"Expected encoded clusters file not found: {expected_path}")
        encoded_clusters_files.append(str(expected_path.resolve()))

    resolved_output_dir = Path(output_dir).resolve() if output_dir else Path(
        encoded_clusters_files[0]).parent
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    cache_data_path = (resolved_output_dir / f"{cache_prefix}_data.mmap").resolve()
    cache_metadata_path = (resolved_output_dir / f"{cache_prefix}_metadata.json").resolve()
    cache_progress_path = Path(f"{cache_metadata_path}.progress.json")

    observables = get_observables(num_qubits)
    base_feature_dim = len(observables)
    cache_shape = (len(shot_values), num_clusters, base_feature_dim)

    if cache_data_path.exists() and cache_metadata_path.exists() and not overwrite:
        with open(cache_metadata_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if (
                existing.get("status") == "completed"
                and existing.get("shape") == list(cache_shape)
                and existing.get("shot_values") == shot_values
                and existing.get("encoded_clusters_files") == encoded_clusters_files
        ):
            print(f"Cache already exists and matches config: {cache_data_path}")
            print(f"Metadata: {cache_metadata_path}")
            return str(cache_data_path), str(cache_metadata_path)
        raise ValueError(
            "Existing cache metadata does not match requested configuration. "
            "Use --overwrite to rebuild."
        )

    cache = np.memmap(
        str(cache_data_path),
        dtype=np.float32,
        mode="w+",
        shape=cache_shape,
    )
    metadata = {
        "cluster_ev_data_path": str(cache_data_path),
        "cluster_ev_progress_path": str(cache_progress_path.resolve()),
        "encoded_clusters_files": encoded_clusters_files,
        "shot_values": shot_values,
        "num_shot_values": int(len(shot_values)),
        "num_clusters": int(num_clusters),
        "num_qubits": int(num_qubits),
        "num_features": int(base_feature_dim),
        "dtype": "float32",
        "shape": list(cache_shape),
        "status": "in_progress",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(cache_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for shot_idx, (encoded_path, num_shots) in enumerate(zip(encoded_clusters_files, shot_values)):
        encoded = np.memmap(
            encoded_path,
            dtype=np.uint16,
            mode="r",
            shape=(num_clusters, 3, 2 ** num_qubits),
        )
        for cluster_idx in tqdm.tqdm(
                range(num_clusters),
                desc=f"Precomputing cluster EVs (shots={num_shots})",
                unit="cluster",
                mininterval=1.0,
                maxinterval=10.0,
        ):
            cluster_counts = encoded[cluster_idx:cluster_idx + 1]
            pp = compute_all_expectation_values(cluster_counts, observables, num_shots)[0]
            cache[shot_idx, cluster_idx, :] = pp.astype(np.float32, copy=False)

            if ((cluster_idx + 1) % flush_every_clusters == 0) or (cluster_idx + 1 == num_clusters):
                cache.flush()
                with open(cache_progress_path, "w", encoding="utf-8") as pf:
                    json.dump(
                        {
                            "next_shot_idx": shot_idx,
                            "next_cluster_idx": cluster_idx + 1,
                            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                        pf,
                        indent=2,
                    )

    cache.flush()
    metadata["status"] = "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(cache_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if cache_progress_path.exists():
        cache_progress_path.unlink()

    print(f"Saved cluster EV cache: {cache_data_path}")
    print(f"Saved cluster EV metadata: {cache_metadata_path}")
    return str(cache_data_path), str(cache_metadata_path)


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Precompute per-shot, per-cluster expectation value cache."
    )
    parser.add_argument("--encoded-clusters-path", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--cache-prefix", default="multishot_cluster_ev_cache")
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--flush-every-clusters", type=int, default=1000)
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overwrite existing cache files.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    precompute_multishot_cluster_expectations(
        encoded_clusters_path=args.encoded_clusters_path,
        shot_values=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        output_dir=args.output_dir,
        cache_prefix=args.cache_prefix,
        num_clusters=args.num_clusters,
        num_qubits=args.num_qubits,
        flush_every_clusters=args.flush_every_clusters,
        overwrite=args.overwrite,
    )
