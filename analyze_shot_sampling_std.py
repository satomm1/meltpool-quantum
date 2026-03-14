import argparse
from pathlib import Path

import numpy as np

from utils import compute_all_expectation_values, get_observables


def _format_feature_name(observable) -> str:
    return observable.paulis[0].to_label()


def _summarize_std(stds: np.ndarray, labels, top_k: int = 10):
    order = np.argsort(stds)[::-1]
    top_k = min(top_k, stds.size)
    top_rows = []
    for i in range(top_k):
        idx = int(order[i])
        top_rows.append((labels[idx], float(stds[idx])))
    return {
        "mean_std": float(np.mean(stds)),
        "median_std": float(np.median(stds)),
        "p90_std": float(np.percentile(stds, 90)),
        "p95_std": float(np.percentile(stds, 95)),
        "max_std": float(np.max(stds)),
        "top_features": top_rows,
    }


def analyze_sampling_std(
        encoded_counts_location: str,
        cluster_idx: int,
        num_clusters: int,
        num_qubits: int,
        full_shots: int,
        compare_shots,
        num_trials: int,
        seed: int,
        top_k: int,
):
    if num_trials <= 1:
        raise ValueError("num_trials must be > 1 to compute standard deviation.")
    if any(s <= 0 for s in compare_shots):
        raise ValueError("All compare_shots values must be > 0.")
    if any(s > full_shots for s in compare_shots):
        raise ValueError("All compare_shots values must be <= full_shots.")

    encoded = np.memmap(
        encoded_counts_location,
        dtype=np.uint16,
        mode="r",
        shape=(num_clusters, 3, 2 ** num_qubits),
    )
    if cluster_idx < 0 or cluster_idx >= num_clusters:
        raise ValueError(f"cluster_idx must be in [0, {num_clusters - 1}]")

    # Shape expected by compute_all_expectation_values: (t, 3, 2^num_qubits)
    counts_one = encoded[cluster_idx:cluster_idx + 1]
    observables = get_observables(num_qubits)
    labels = [_format_feature_name(obs) for obs in observables]

    baseline = compute_all_expectation_values(counts_one, observables, full_shots)[0]

    print("=== Baseline (full shots) ===")
    print(f"Counts file: {Path(encoded_counts_location).resolve()}")
    print(f"Cluster index: {cluster_idx}")
    print(f"Full shots: {full_shots}")
    print(f"Num observables: {len(observables)}")
    print()

    rng = np.random.default_rng(seed)

    for shots in compare_shots:
        trials = np.empty((num_trials, baseline.size), dtype=np.float64)
        for i in range(num_trials):
            trials[i] = compute_all_expectation_values(
                counts_one, observables, int(shots), rng=rng
            )[0]

        stds = np.std(trials, axis=0)
        means = np.mean(trials, axis=0)
        abs_bias_vs_baseline = np.abs(means - baseline)

        summary = _summarize_std(stds, labels=labels, top_k=top_k)

        print(f"=== Shot comparison: {shots} ===")
        print(
            f"Mean std: {summary['mean_std']:.6f}, "
            f"Median std: {summary['median_std']:.6f}, "
            f"P90 std: {summary['p90_std']:.6f}, "
            f"P95 std: {summary['p95_std']:.6f}, "
            f"Max std: {summary['max_std']:.6f}"
        )
        print(
            f"Mean |trial_mean - baseline| across observables: "
            f"{float(np.mean(abs_bias_vs_baseline)):.6f}"
        )
        print("Top observables by std:")
        for name, val in summary["top_features"]:
            print(f"  {name}: {val:.6f}")
        print()


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze expectation-value variability from repeated without-replacement "
            "resampling at different shot counts from a full-shot cluster count vector."
        )
    )
    parser.add_argument("--encoded-counts-location", required=True)
    parser.add_argument("--cluster-idx", type=int, required=True)
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--full-shots", type=int, default=4096)
    parser.add_argument(
        "--compare-shots",
        type=int,
        nargs="+",
        default=[256, 1024],
        help="Shot counts to compare against the full-shot baseline.",
    )
    parser.add_argument("--num-trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    analyze_sampling_std(
        encoded_counts_location=args.encoded_counts_location,
        cluster_idx=args.cluster_idx,
        num_clusters=args.num_clusters,
        num_qubits=args.num_qubits,
        full_shots=args.full_shots,
        compare_shots=args.compare_shots,
        num_trials=args.num_trials,
        seed=args.seed,
        top_k=args.top_k,
    )
