import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SAMPLE_LENGTH = 50


def _infer_dtype(
        map_path: Path,
        num_clusters: Optional[int],
        explicit_dtype: Optional[str],
) -> np.dtype:
    if explicit_dtype is not None:
        return np.dtype(explicit_dtype)
    if num_clusters is not None:
        return np.dtype(np.uint16 if num_clusters <= np.iinfo(np.uint16).max else np.uint32)

    file_size = map_path.stat().st_size
    candidates: List[np.dtype] = []
    for candidate in (np.dtype(np.uint16), np.dtype(np.uint32)):
        if file_size % candidate.itemsize == 0:
            length = file_size // candidate.itemsize
            if length % SAMPLE_LENGTH == 0:
                candidates.append(candidate)

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        raise ValueError(
            f"Could not infer dtype for '{map_path}'. "
            "Provide --cluster-map-dtype explicitly."
        )

    # Ambiguous case (both work): default to uint16 because this is the common path.
    return np.dtype(np.uint16)


def _load_cluster_map(map_path: Path, dtype: np.dtype) -> np.memmap:
    file_size = map_path.stat().st_size
    if file_size % dtype.itemsize != 0:
        raise ValueError(
            f"Map file '{map_path}' size is not divisible by dtype itemsize ({dtype.itemsize})."
        )
    length = file_size // dtype.itemsize
    if length % SAMPLE_LENGTH != 0:
        raise ValueError(
            f"Map file '{map_path}' has {length} timesteps; expected multiple of {SAMPLE_LENGTH}."
        )
    return np.memmap(map_path, dtype=dtype, mode="r", shape=(length,))


def _build_split_profile(cluster_map_flat: np.ndarray, num_clusters: int) -> Dict[str, np.ndarray]:
    num_samples = cluster_map_flat.size // SAMPLE_LENGTH
    cluster_ids = cluster_map_flat.astype(np.int64, copy=False)
    usage = np.bincount(cluster_ids, minlength=num_clusters).astype(np.int64, copy=False)

    sample_indices = np.repeat(np.arange(num_samples, dtype=np.int32), SAMPLE_LENGTH)
    order = np.lexsort((sample_indices, cluster_ids))
    sorted_clusters = cluster_ids[order]
    sorted_samples = sample_indices[order]

    pair_starts_mask = np.empty(sorted_clusters.shape[0], dtype=bool)
    pair_starts_mask[0] = True
    pair_starts_mask[1:] = (
            (sorted_clusters[1:] != sorted_clusters[:-1])
            | (sorted_samples[1:] != sorted_samples[:-1])
    )
    pair_starts = np.flatnonzero(pair_starts_mask)

    pair_clusters = sorted_clusters[pair_starts]
    pair_samples = sorted_samples[pair_starts].astype(np.int32, copy=False)
    pair_counts = np.diff(np.append(pair_starts, sorted_clusters.shape[0])).astype(np.uint8,
                                                                                   copy=False)

    cluster_pair_counts = np.bincount(pair_clusters, minlength=num_clusters).astype(np.int64,
                                                                                    copy=False)
    cluster_offsets = np.zeros(num_clusters + 1, dtype=np.int64)
    cluster_offsets[1:] = np.cumsum(cluster_pair_counts, dtype=np.int64)

    return {
        "usage": usage,
        "pair_samples": pair_samples,
        "pair_counts": pair_counts,
        "cluster_offsets": cluster_offsets,
        "num_samples": np.array([num_samples], dtype=np.int64),
    }


def _coverage_curve(selected_ids: np.ndarray, split_profile: Dict[str, np.ndarray]) -> List[
    Dict[str, float]]:
    num_samples = int(split_profile["num_samples"][0])
    pair_samples = split_profile["pair_samples"]
    pair_counts = split_profile["pair_counts"]
    offsets = split_profile["cluster_offsets"]

    covered = np.zeros(num_samples, dtype=np.uint8)
    total_covered_timesteps = 0
    fully_covered = 0
    covered_90 = 0
    curve: List[Dict[str, float]] = []

    for step, cluster_id in enumerate(selected_ids, start=1):
        start = int(offsets[cluster_id])
        end = int(offsets[cluster_id + 1])
        if end > start:
            sample_idx = pair_samples[start:end]
            inc = pair_counts[start:end].astype(np.uint8, copy=False)
            old = covered[sample_idx]
            new = old + inc
            covered[sample_idx] = new

            total_covered_timesteps += int(inc.sum())
            fully_covered += int(np.count_nonzero((old < SAMPLE_LENGTH) & (new >= SAMPLE_LENGTH)))
            covered_90 += int(
                np.count_nonzero((old < int(np.ceil(0.9 * SAMPLE_LENGTH))) & (
                            new >= int(np.ceil(0.9 * SAMPLE_LENGTH))))
            )

        avg_timesteps = float(total_covered_timesteps) / float(num_samples)
        curve.append(
            {
                "k": int(step),
                "fully_covered_samples": int(fully_covered),
                "covered_90_or_more_samples": int(covered_90),
                "avg_covered_timesteps_per_sample": avg_timesteps,
                "avg_covered_fraction_per_sample": avg_timesteps / float(SAMPLE_LENGTH),
            }
        )
    return curve


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _check_num_samples(selected_ids, cluster_map):
    """
    A sanity check that the selected_ids will actually generate a number of usable samples

    Args:
        selected_ids:
        split_profile:

    Returns:

    """
    num_samples_usable = 0
    num_samples = cluster_map.shape[0] // SAMPLE_LENGTH
    for sample_idx in range(num_samples):
        sample_clusters = cluster_map[sample_idx * SAMPLE_LENGTH: (sample_idx + 1) * SAMPLE_LENGTH]
        # Only valid if all clusters in the sample are selected
        if np.all(np.isin(sample_clusters, selected_ids)):
            num_samples_usable += 1
    return num_samples_usable


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select top-K clusters by greedy sample-level coverage gain and emit selection artifacts."
    )
    parser.add_argument("--top-k", type=int, required=True,
                        help="Number of cluster centers to select.")
    parser.add_argument("--train-cluster-map", type=Path, required=True,
                        help="Path to train cluster map file.")
    parser.add_argument("--val-cluster-map", type=Path, required=True,
                        help="Path to val cluster map file.")
    parser.add_argument("--test-cluster-map", type=Path, required=True,
                        help="Path to test cluster map file.")
    parser.add_argument(
        "--num-clusters",
        type=int,
        default=None,
        help="Total number of original clusters. If omitted, inferred from max ID across splits.",
    )
    parser.add_argument(
        "--cluster-map-dtype",
        choices=["uint16", "uint32"],
        default=None,
        help="Override cluster map dtype if auto-inference is wrong.",
    )
    parser.add_argument(
        "--weighting",
        choices=["by_samples", "equal_splits"],
        default="by_samples",
        help="How to weight splits when computing greedy coverage gains.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./process_parameters/kmeans"),
        help="Output directory for selection artifacts.",
    )
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0.")

    split_paths = {
        "train": args.train_cluster_map,
        "val": args.val_cluster_map,
        "test": args.test_cluster_map,
    }
    for split_name, split_path in split_paths.items():
        if not split_path.exists():
            raise FileNotFoundError(f"{split_name} map not found: {split_path}")

    split_dtype = _infer_dtype(
        map_path=args.train_cluster_map,
        num_clusters=args.num_clusters,
        explicit_dtype=args.cluster_map_dtype,
    )

    split_maps: Dict[str, np.ndarray] = {}
    split_max_ids: Dict[str, int] = {}
    split_num_samples: Dict[str, int] = {}
    for split_name, split_path in split_paths.items():
        cluster_map = _load_cluster_map(split_path, split_dtype)
        split_maps[split_name] = cluster_map
        split_max_ids[split_name] = int(cluster_map.max())
        split_num_samples[split_name] = int(cluster_map.shape[0] // SAMPLE_LENGTH)

    inferred_num_clusters = max(split_max_ids.values()) + 1
    num_clusters = int(
        args.num_clusters) if args.num_clusters is not None else inferred_num_clusters
    if num_clusters < inferred_num_clusters:
        raise ValueError(
            f"--num-clusters ({num_clusters}) is smaller than observed cluster IDs "
            f"(max observed ID is {inferred_num_clusters - 1})."
        )

    split_profiles: Dict[str, Dict[str, np.ndarray]] = {}
    total_usage = np.zeros(num_clusters, dtype=np.int64)
    normalized_gains = np.zeros(num_clusters, dtype=np.float64)

    total_samples_all_splits = sum(split_num_samples.values())
    for split_name, cluster_map in split_maps.items():
        profile = _build_split_profile(cluster_map_flat=cluster_map, num_clusters=num_clusters)
        split_profiles[split_name] = profile
        usage = profile["usage"]
        total_usage += usage

        split_norm = usage.astype(np.float64) / float(SAMPLE_LENGTH * split_num_samples[split_name])
        if args.weighting == "by_samples":
            weight = float(split_num_samples[split_name]) / float(total_samples_all_splits)
        else:
            weight = 1.0 / float(len(split_maps))
        normalized_gains += weight * split_norm

    top_k = min(args.top_k, num_clusters)
    selected_cluster_ids: List[int] = []
    greedy_scores = normalized_gains.copy()
    for _ in range(top_k):
        next_id = int(np.argmax(greedy_scores))
        if greedy_scores[next_id] <= 0.0:
            break
        selected_cluster_ids.append(next_id)
        greedy_scores[next_id] = -np.inf

    selected_cluster_ids_arr = np.array(selected_cluster_ids, dtype=np.int64)
    compact_map = np.full((num_clusters,), fill_value=-1, dtype=np.int32)
    compact_map[selected_cluster_ids_arr] = np.arange(selected_cluster_ids_arr.shape[0],
                                                      dtype=np.int32)

    # Baseline: top frequency by raw timestep count across all provided splits.
    baseline_ids = np.argsort(total_usage)[::-1][: selected_cluster_ids_arr.shape[0]].astype(
        np.int64)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "top_k_requested": int(args.top_k),
            "top_k_selected": int(selected_cluster_ids_arr.shape[0]),
            "num_clusters": int(num_clusters),
            "sample_length": SAMPLE_LENGTH,
            "cluster_map_dtype": str(split_dtype),
            "weighting": args.weighting,
            "split_paths": {name: str(path.resolve()) for name, path in split_paths.items()},
        },
        "selection_method": "greedy_sample_fraction_gain",
        "artifacts": {
            "selected_cluster_ids_npy": "selected_cluster_ids.npy",
            "selected_id_to_compact_id_npy": "selected_id_to_compact_id.npy",
            "selection_report_json": "selection_report.json",
        },
        "splits": {},
        "baseline_top_frequency": {"splits": {}},
    }

    for split_name, profile in split_profiles.items():
        curve = _coverage_curve(selected_cluster_ids_arr, profile)
        report["splits"][split_name] = {
            "num_samples": split_num_samples[split_name],
            "coverage_curve": curve,
            "final_metrics": curve[-1] if curve else {
                "k": 0,
                "fully_covered_samples": 0,
                "covered_90_or_more_samples": 0,
                "avg_covered_timesteps_per_sample": 0.0,
                "avg_covered_fraction_per_sample": 0.0,
            },
        }

        baseline_curve = _coverage_curve(baseline_ids, profile)
        report["baseline_top_frequency"]["splits"][split_name] = {
            "num_samples": split_num_samples[split_name],
            "coverage_curve": baseline_curve,
            "final_metrics": baseline_curve[-1] if baseline_curve else {
                "k": 0,
                "fully_covered_samples": 0,
                "covered_90_or_more_samples": 0,
                "avg_covered_timesteps_per_sample": 0.0,
                "avg_covered_fraction_per_sample": 0.0,
            },
        }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_ids_path = output_dir / "selected_cluster_ids.npy"
    compact_map_path = output_dir / "selected_id_to_compact_id.npy"
    report_path = output_dir / "selection_report.json"

    np.save(selected_ids_path, selected_cluster_ids_arr)
    np.save(compact_map_path, compact_map)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(report), f, indent=2)

    print(f"Wrote: {selected_ids_path}")
    print(f"Wrote: {compact_map_path}")
    print(f"Wrote: {report_path}")

    # Sanity check: verify that the selected cluster IDs actually yield usable samples.
    for split_name, cluster_map in split_maps.items():
        num_usable = _check_num_samples(selected_cluster_ids_arr, cluster_map)
        total_samples = split_num_samples[split_name]
        print(f"Sanity check for split '{split_name}': {num_usable} usable samples out of "
              f"{total_samples} total samples ({num_usable / total_samples * 100:.1f}%).")


if __name__ == "__main__":
    main()
