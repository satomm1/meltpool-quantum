import argparse
import itertools
from pathlib import Path

import numpy as np


def _load_counts_memmap(path: str, num_clusters: int, num_qubits: int):
    return np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
        shape=(num_clusters, 3, 2 ** num_qubits),
    )


def verify_shot_totals(counts_memmap, expected_shots: int):
    """
    Verify that every (cluster, basis) count vector sums to expected_shots.
    Returns summary + mismatch indices.
    """
    # shape: (num_clusters, 3)
    basis_sums = counts_memmap.sum(axis=2, dtype=np.int64)
    mismatches = basis_sums != int(expected_shots)

    num_total = basis_sums.size
    num_bad = int(np.count_nonzero(mismatches))
    frac_bad = (num_bad / num_total) if num_total else 0.0

    summary = {
        "expected_shots": int(expected_shots),
        "num_cluster_basis_rows": int(num_total),
        "num_mismatches": int(num_bad),
        "fraction_mismatches": float(frac_bad),
        "min_sum": int(basis_sums.min()),
        "max_sum": int(basis_sums.max()),
        "mean_sum": float(basis_sums.mean()),
    }

    bad_cluster_idx, bad_basis_idx = np.where(mismatches)
    mismatch_rows = list(zip(bad_cluster_idx.tolist(), bad_basis_idx.tolist()))
    return summary, mismatch_rows


def _normalize_counts(counts):
    totals = counts.sum(axis=-1, keepdims=True, dtype=np.float64)
    safe_totals = np.where(totals == 0.0, 1.0, totals)
    return counts.astype(np.float64, copy=False) / safe_totals


def compare_shot_files(
        counts_a,
        counts_b,
        sample_cluster_indices,
        top_k=10,
):
    """
    Compare two count files on selected clusters.
    Uses total variation distance between normalized distributions.
    """
    sampled_a = counts_a[sample_cluster_indices]  # (m, 3, states)
    sampled_b = counts_b[sample_cluster_indices]  # (m, 3, states)

    probs_a = _normalize_counts(sampled_a)
    probs_b = _normalize_counts(sampled_b)

    # TV distance per (cluster, basis): 0.5 * ||p-q||_1
    tv = 0.5 * np.abs(probs_a - probs_b).sum(axis=2)  # (m, 3)

    summary = {
        "mean_tv": float(tv.mean()),
        "median_tv": float(np.median(tv)),
        "p90_tv": float(np.percentile(tv, 90)),
        "p95_tv": float(np.percentile(tv, 95)),
        "max_tv": float(tv.max()),
    }

    # Flatten to pick most-different (cluster, basis) rows
    m = tv.shape[0]
    flat_idx = np.argpartition(tv.ravel(), -min(top_k, tv.size))[-min(top_k, tv.size):]
    flat_idx = flat_idx[np.argsort(tv.ravel()[flat_idx])[::-1]]
    top_rows = []
    for fi in flat_idx:
        local_cluster_i = fi // 3
        basis_i = fi % 3
        cluster_i = int(sample_cluster_indices[local_cluster_i])
        top_rows.append(
            {
                "cluster_idx": cluster_i,
                "basis_idx": int(basis_i),  # 0:X, 1:Y, 2:Z
                "tv": float(tv[local_cluster_i, basis_i]),
            }
        )

    return summary, top_rows


def inspect_cluster_count_files(
        encoded_count_files,
        shot_values,
        num_clusters: int,
        num_qubits: int,
        sample_clusters: int = 2000,
        seed: int = 42,
        top_k: int = 10,
):
    if len(encoded_count_files) != len(shot_values):
        raise ValueError("encoded_count_files and shot_values must have the same length.")
    if len(encoded_count_files) < 2:
        raise ValueError("Provide at least 2 files to compare across shots.")

    paths = [str(Path(p).resolve()) for p in encoded_count_files]
    for p in paths:
        if not Path(p).exists():
            raise FileNotFoundError(f"Count file not found: {p}")

    counts_by_shot = []
    for p in paths:
        counts_by_shot.append(
            _load_counts_memmap(p, num_clusters=num_clusters, num_qubits=num_qubits))

    print("\n=== Shot Total Verification ===")
    for p, shots, counts in zip(paths, shot_values, counts_by_shot):
        summary, mismatches = verify_shot_totals(counts, expected_shots=shots)
        print(f"\nFile: {p}")
        print(
            f"  Expected shots: {summary['expected_shots']}, "
            f"mismatches: {summary['num_mismatches']}/{summary['num_cluster_basis_rows']} "
            f"({100.0 * summary['fraction_mismatches']:.4f}%)"
        )
        print(
            f"  Sum stats -> min: {summary['min_sum']}, "
            f"max: {summary['max_sum']}, mean: {summary['mean_sum']:.3f}"
        )
        if mismatches:
            preview = mismatches[: min(5, len(mismatches))]
            print(f"  First mismatches (cluster_idx, basis_idx): {preview}")

    rng = np.random.default_rng(seed)
    m = min(sample_clusters, num_clusters)
    sample_idx = rng.choice(num_clusters, size=m, replace=False)

    print("\n=== Cross-Shot Distribution Comparison (TV distance) ===")
    for (i, j) in itertools.combinations(range(len(paths)), 2):
        shots_i = int(shot_values[i])
        shots_j = int(shot_values[j])
        summary, top_rows = compare_shot_files(
            counts_by_shot[i],
            counts_by_shot[j],
            sample_cluster_indices=sample_idx,
            top_k=top_k,
        )
        print(f"\nShots {shots_i} vs {shots_j}")
        print(
            f"  mean TV: {summary['mean_tv']:.6f}, "
            f"median: {summary['median_tv']:.6f}, "
            f"p90: {summary['p90_tv']:.6f}, "
            f"p95: {summary['p95_tv']:.6f}, "
            f"max: {summary['max_tv']:.6f}"
        )
        print("  Top differing (cluster_idx, basis_idx, tv):")
        for row in top_rows:
            print(f"    ({row['cluster_idx']}, {row['basis_idx']}, {row['tv']:.6f})")

    print(
        "\nNote: TV distances should generally shrink as shots increase. "
        "High TV on low-shot pairs can be normal due to sampling noise."
    )


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Inspect cluster-center count memmaps: verify total shots and compare distributions "
            "across shot settings."
        )
    )
    parser.add_argument("--encoded-count-files", nargs="+", required=True)
    parser.add_argument("--shot-values", nargs="+", type=int, required=True)
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--sample-clusters", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    inspect_cluster_count_files(
        encoded_count_files=args.encoded_count_files,
        shot_values=args.shot_values,
        num_clusters=args.num_clusters,
        num_qubits=args.num_qubits,
        sample_clusters=args.sample_clusters,
        seed=args.seed,
        top_k=args.top_k,
    )
