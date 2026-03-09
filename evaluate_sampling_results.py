import torch
from torch.utils.data import DataLoader
import argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
import tqdm
import os
import json
import re

from autoencoder import ConvAutoencoder
from torch_meltpool_datasets import KMeansMultiShotMeltpoolDataset, \
    KMeansStochasticShotMeltpoolDataset
from meltpool_predictor import MeltpoolLSTM
from utils import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 512  # Must match the latent_vec_dim used during training
PLOT_COLORS = {
    "mse": "#4C78A8",
    "encoding_noise": "#F58518",
    "pred_std": "#54A24B",
    "multi_model_cycle": ["#4C78A8", "#72B7B2", "#E45756", "#54A24B", "#B279A2", "#FF9DA6"],
}


def _infer_noiseless_path_from_multishot_metadata(multishot_ev_metadata_location):
    if not multishot_ev_metadata_location:
        return None, None
    metadata_path = Path(multishot_ev_metadata_location)
    if not metadata_path.exists():
        return None, None
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    encoded_files = metadata.get("encoded_clusters_files", [])
    if not encoded_files:
        return None, None
    sampled_path = str(encoded_files[0])
    suffix = "_sampled_"
    if suffix not in sampled_path or not sampled_path.endswith("shots.mmap"):
        return None, sampled_path
    prefix, _ = sampled_path.split(suffix, maxsplit=1)
    candidate = Path(prefix + ".npy")
    return (candidate if candidate.exists() else None), sampled_path


def _load_noiseless_encodings_with_checks(
        requested_path,
        multishot_ev_metadata_location,
        expected_feature_dim,
        expected_num_clusters,
):
    default_path = "process_parameters/kmeans/encoded_50000clusters_mb_iso10.npy"
    resolved_path = Path(requested_path)
    if (
            str(requested_path) == default_path
            and multishot_ev_metadata_location is not None
    ):
        inferred, sampled_source = _infer_noiseless_path_from_multishot_metadata(
            multishot_ev_metadata_location
        )
        if inferred is not None:
            resolved_path = inferred
            print(
                "Using noiseless baseline inferred from multishot metadata for better alignment: "
                f"{resolved_path.resolve()}"
            )
            if sampled_source is not None:
                print(f"  sampled source from metadata: {Path(sampled_source).resolve()}")
        else:
            raise ValueError(
                "Could not infer an aligned noiseless baseline from multishot metadata while "
                f"using default --noiseless-encodings-location ({default_path}). "
                "Please set --noiseless-encodings-location explicitly to the matching "
                "noiseless file (typically sharing the same prefix as the sampled mmap)."
            )

    noiseless_encodings = np.load(str(resolved_path), mmap_mode="r")
    if noiseless_encodings.ndim != 2:
        raise ValueError(
            f"Noiseless encodings must be 2D, got shape {tuple(noiseless_encodings.shape)}."
        )
    if noiseless_encodings.shape[1] < int(expected_feature_dim):
        raise ValueError(
            "Noiseless encoding feature dimension is too small: "
            f"got {noiseless_encodings.shape[1]}, expected at least {int(expected_feature_dim)}."
        )
    if noiseless_encodings.shape[0] < int(expected_num_clusters):
        raise ValueError(
            "Noiseless encoding cluster count is too small: "
            f"got {noiseless_encodings.shape[0]}, expected at least {int(expected_num_clusters)}."
        )
    return noiseless_encodings, resolved_path


def _quick_validate_noiseless_alignment(dataset, noiseless_encodings, num_probe_clusters=2048):
    """
    Quick diagnostic: compare highest-shot cache EVs against noiseless EVs on random clusters.
    Large values strongly suggest mismatched baseline artifacts.
    """
    if not hasattr(dataset, "precomputed_cluster_evs") or not hasattr(dataset,
                                                                      "_cache_shot_indices"):
        return
    cache_shot_indices = getattr(dataset, "_cache_shot_indices", None)
    if not cache_shot_indices:
        return
    max_shot_cache_idx = int(cache_shot_indices[-1])
    num_clusters = int(getattr(dataset, "num_clusters", 0))
    base_feature_dim = int(getattr(dataset, "base_feature_dim", noiseless_encodings.shape[1]))
    if num_clusters <= 0:
        return
    probe = min(int(num_probe_clusters), num_clusters)
    rng = np.random.default_rng(1234)
    probe_indices = rng.choice(num_clusters, size=probe, replace=False)
    sampled = np.asarray(
        dataset.precomputed_cluster_evs[max_shot_cache_idx, probe_indices, :base_feature_dim],
        dtype=np.float64,
    )
    noiseless = np.asarray(noiseless_encodings[probe_indices, :base_feature_dim], dtype=np.float64)
    probe_mae = float(np.mean(np.abs(sampled - noiseless)))
    print(f"[encoding-noise sanity] cluster-level MAE at highest shot: {probe_mae:.6f}")
    if probe_mae > 0.12:
        print(
            "[encoding-noise sanity] WARNING: unusually high cluster-level MAE; "
            "baseline file is likely mismatched to the sampled cache source."
        )


def _build_observable_labels(num_qubits=11):
    labels = []
    for qubit in range(int(num_qubits)):
        labels.extend([f"X_q{qubit}", f"Y_q{qubit}", f"Z_q{qubit}"])
    return labels


def _build_feature_labels(num_parameters, num_qubits=11, include_shot_feature=False):
    base_labels = _build_observable_labels(num_qubits=num_qubits)
    expected_base = len(base_labels)
    if include_shot_feature:
        if num_parameters != expected_base + 1:
            raise ValueError(
                f"Expected {expected_base + 1} features (including shot feature), "
                f"got {num_parameters}."
            )
        return base_labels + ["shot_feature"]
    if num_parameters != expected_base:
        raise ValueError(
            f"Expected {expected_base} observable features for num_qubits={num_qubits}, "
            f"got {num_parameters}."
        )
    return base_labels


def run_permutation_feature_importance(
        model,
        dataloader,
        feature_labels,
        eval_name,
        pfi_repeats=3,
        pfi_max_batches=None,
        pfi_seed=0,
):
    """
    Compute permutation feature importance using latent-space MSE increase.

    We permute one feature across samples in each batch, keeping temporal structure intact
    (the full [time] trace for that feature is shuffled between samples).
    """
    if pfi_repeats <= 0:
        raise ValueError("pfi_repeats must be > 0.")
    if pfi_max_batches is not None and pfi_max_batches <= 0:
        raise ValueError("pfi_max_batches must be > 0 when provided.")

    model.eval()
    rng = np.random.default_rng(int(pfi_seed))

    num_features = len(feature_labels)
    delta_values_by_feature = [[] for _ in range(num_features)]
    baseline_mse_values = []
    num_samples = 0
    num_batches_processed = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(
                tqdm.tqdm(dataloader, desc="Permutation feature importance")):
            if pfi_max_batches is not None and batch_idx >= pfi_max_batches:
                break

            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            if pp.ndim != 3:
                raise ValueError(f"Expected pp shape (B, T, F), got {tuple(pp.shape)}")
            if pp.shape[2] != num_features:
                raise ValueError(
                    f"Feature count mismatch: pp has {pp.shape[2]} features, "
                    f"but label list has {num_features}."
                )

            pred = model(pp)
            baseline_mse = torch.mean((pred - target) ** 2, dim=1)
            baseline_np = baseline_mse.detach().cpu().numpy().astype(np.float64)
            baseline_mse_values.extend(baseline_np.tolist())
            num_samples += int(pp.shape[0])
            num_batches_processed += 1

            for feature_idx in range(num_features):
                for _ in range(pfi_repeats):
                    perm_indices = torch.as_tensor(
                        rng.permutation(pp.shape[0]),
                        device=pp.device,
                        dtype=torch.long,
                    )
                    pp_permuted = pp.clone()
                    pp_permuted[:, :, feature_idx] = pp[perm_indices, :, feature_idx]

                    pred_permuted = model(pp_permuted)
                    permuted_mse = torch.mean((pred_permuted - target) ** 2, dim=1)
                    delta_np = (permuted_mse - baseline_mse).detach().cpu().numpy().astype(
                        np.float64
                    )
                    delta_values_by_feature[feature_idx].extend(delta_np.tolist())

    if not baseline_mse_values:
        raise RuntimeError("No samples processed for PFI.")

    rows = []
    for feature_idx, label in enumerate(feature_labels):
        deltas = np.asarray(delta_values_by_feature[feature_idx], dtype=np.float64)
        rows.append(
            {
                "feature_index": int(feature_idx),
                "label": str(label),
                "mean_delta_mse": float(np.mean(deltas)),
                "std_delta_mse": float(np.std(deltas)),
                "num_delta_samples": int(deltas.size),
            }
        )
    rows_sorted = sorted(rows, key=lambda x: x["mean_delta_mse"], reverse=True)
    for rank, row in enumerate(rows_sorted, start=1):
        row["rank"] = int(rank)

    payload = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_name": str(eval_name),
        "metric": "latent_mse_delta",
        "num_features": int(num_features),
        "num_samples": int(num_samples),
        "num_batches_processed": int(num_batches_processed),
        "pfi_repeats": int(pfi_repeats),
        "pfi_seed": int(pfi_seed),
        "pfi_max_batches": None if pfi_max_batches is None else int(pfi_max_batches),
        "baseline_mse_mean": float(np.mean(np.asarray(baseline_mse_values, dtype=np.float64))),
        "baseline_mse_std": float(np.std(np.asarray(baseline_mse_values, dtype=np.float64))),
        "features_sorted": rows_sorted,
    }

    os.makedirs("evaluation_results", exist_ok=True)
    out_json = Path("evaluation_results") / f"{eval_name}_pfi.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved PFI JSON to: {out_json.resolve()}")

    out_png = Path("evaluation_results") / f"{eval_name}_pfi.png"
    _plot_pfi_payload(payload=payload, out_png=out_png)
    print(f"Saved PFI plot to: {out_png.resolve()}")

    return payload


def _plot_pfi_payload(payload, out_png: Path):
    rows_sorted = payload["features_sorted"][:10]
    labels = [
        _format_pfi_label_latex(row.get("feature_index"), row.get("label", "feature"))
        for row in rows_sorted
    ]
    means = np.asarray([row["mean_delta_mse"] for row in rows_sorted], dtype=np.float64)
    means_normalized = means / np.max(np.abs(means))
    y_pos = np.arange(len(labels))

    fig_h = max(8.0, 0.35 * len(labels))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(y_pos, means_normalized, color="tab:blue", alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Permutation Importance", fontsize=14)
    ax.set_ylabel("Observable", fontsize=14)
    ax.set_title("Permutation Feature Importance (Top 10)", fontsize=16)
    ax.tick_params(axis='x', which='major', labelsize=12)
    ax.tick_params(axis='y', which='major', labelsize=14)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.show()
    plt.close(fig)


def _format_pfi_label_latex(feature_index, fallback_label):
    if isinstance(fallback_label, str) and fallback_label == "shot_feature":
        return fallback_label

    if feature_index is not None:
        idx = int(feature_index)
        if idx >= 0:
            qubit = idx // 3
            axis = "xyz"[idx % 3]
            return rf"$\sigma_{{{qubit}}}^{{{axis}}}$"

    if isinstance(fallback_label, str):
        match = re.fullmatch(r"([XYZ])_q(\d+)", fallback_label)
        if match:
            axis = match.group(1).lower()
            qubit = int(match.group(2))
            return rf"$\sigma_{{{qubit}}}^{{{axis}}}$"

    return str(fallback_label)


def _load_pfi_plot_data(load_pfi_json_path):
    input_path = Path(load_pfi_json_path)
    with open(input_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("metric") != "latent_mse_delta":
        raise ValueError(
            f"Unsupported PFI payload in {input_path}: metric={payload.get('metric')}"
        )
    if "features_sorted" not in payload:
        raise ValueError(
            f"Invalid PFI payload in {input_path}; missing features_sorted."
        )
    return payload


def _decode_shots_from_feature(pp, min_shots, max_shots):
    """
    Decode the normalized shot feature back to integer shot counts.

    The dataset encodes shots as:
        norm = (log(shots) - log(min_shots)) / (log(max_shots) - log(min_shots))
    """
    norm_num_shots = pp[:, 0, -1].detach().cpu().numpy()
    log_min = np.log(float(min_shots))
    log_max = np.log(float(max_shots))
    log_num_shots = norm_num_shots * (log_max - log_min) + log_min
    return np.round(np.exp(log_num_shots)).astype(int)


def _resolve_batch_shots(
        pp,
        batch_start_idx,
        batch_size,
        shot_values,
        include_shot_feature,
        single_shot_value,
        dataset,
):
    """
    Resolve shot count for each sample in a batch.

    - If the dataset includes a shot feature, decode from input tensor.
    - If not, use single_shot_value (or a single shot value in shot_values).
    """
    if include_shot_feature:
        min_shots = getattr(dataset, "min_shots", min(shot_values))
        max_shots = getattr(dataset, "max_shots", max(shot_values))
        return _decode_shots_from_feature(pp, min_shots=min_shots, max_shots=max_shots)

    if single_shot_value is not None:
        return np.full((batch_size,), int(single_shot_value), dtype=int)

    if hasattr(dataset, "num_samples") and hasattr(dataset, "shot_values"):
        # KMeansMultiShotMeltpoolDataset and KMeansStochasticShotMeltpoolDataset expand data as:
        #   expanded_idx = shot_idx * num_samples + original_sample_idx
        # so we can recover shot ID from contiguous dataset index ranges.
        num_samples = int(dataset.num_samples)
        all_shots = [int(s) for s in dataset.shot_values]
        expanded_indices = np.arange(batch_start_idx, batch_start_idx + batch_size, dtype=np.int64)
        shot_indices = expanded_indices // num_samples
        if np.any(shot_indices < 0) or np.any(shot_indices >= len(all_shots)):
            raise ValueError("Recovered shot indices are out of range for dataset shot_values.")
        return np.asarray([all_shots[int(i)] for i in shot_indices], dtype=int)

    raise ValueError(
        "Cannot infer shots without shot feature. Use --single-shot-value, or evaluate on an "
        "expanded dataset that exposes num_samples + shot_values ordering."
    )


def _compute_encoding_noise_overlay_from_dataset(dataset, noiseless_encodings):
    """
    Compute mean/std of |sampled EV - noiseless EV| per shot directly from dataset artifacts.

    This is model-free and can be used when re-plotting from saved JSON to avoid rerunning
    network inference.
    """
    required_attrs = (
        "shot_values",
        "num_samples",
        "prev_time_steps",
        "base_feature_dim",
        "cluster_map",
        "_cache_shot_indices",
        "precomputed_cluster_evs",
    )
    if not all(hasattr(dataset, attr) for attr in required_attrs):
        missing = [attr for attr in required_attrs if not hasattr(dataset, attr)]
        raise ValueError(
            "Dataset missing required attributes for encoding-noise overlay computation: "
            f"{missing}"
        )

    base_feature_dim = int(dataset.base_feature_dim)
    num_samples = int(dataset.num_samples)
    prev_time_steps = int(dataset.prev_time_steps)
    shot_values = [int(s) for s in dataset.shot_values]
    cache_shot_indices = [int(i) for i in dataset._cache_shot_indices]

    if noiseless_encodings.ndim != 2:
        raise ValueError(
            f"Noiseless encodings must be 2D, got shape {tuple(noiseless_encodings.shape)}."
        )
    if noiseless_encodings.shape[1] < base_feature_dim:
        raise ValueError(
            "Noiseless encoding feature dimension is too small: "
            f"got {noiseless_encodings.shape[1]}, expected at least {base_feature_dim}."
        )

    diffs_by_shot = {int(s): [] for s in shot_values}
    for shot_i, shot in enumerate(shot_values):
        cache_shot_idx = cache_shot_indices[shot_i]
        for sample_idx in tqdm.tqdm(
                range(num_samples), desc=f"Computing encoding-noise overlay for {shot} shots"
        ):
            start = 50 * (int(sample_idx) + 1) - prev_time_steps
            end = 50 * (int(sample_idx) + 1)
            cluster_indices = np.asarray(dataset.cluster_map[start:end], dtype=np.int64)
            sampled_pp = np.asarray(
                dataset.precomputed_cluster_evs[cache_shot_idx, cluster_indices, :base_feature_dim],
                dtype=np.float64,
            )
            noiseless_pp = np.asarray(
                noiseless_encodings[cluster_indices, :base_feature_dim], dtype=np.float64
            )
            diffs_by_shot[int(shot)].append(float(np.mean(np.abs(sampled_pp - noiseless_pp))))

    sorted_shots = np.array(sorted(diffs_by_shot.keys()), dtype=np.int64)
    return {
        "sorted_shots": [int(s) for s in sorted_shots],
        "mean_encoding_abs_diff": [
            float(np.mean(np.asarray(diffs_by_shot[int(s)], dtype=np.float64))) for s in
            sorted_shots
        ],
        "std_encoding_abs_diff": [
            float(np.std(np.asarray(diffs_by_shot[int(s)], dtype=np.float64))) for s in sorted_shots
        ],
    }


def evaluate_sampling_results(
        model,
        autoencoder,
        dataloader,
        name,
        shot_values,
        include_shot_feature,
        has_variance_head,
        fine_tune_eval=False,
        single_shot_value=None,
        compute_encoding_abs_diff=False,
        noiseless_encodings=None,
):
    """
    This function evaluates the sampling results of the model on the given dataloader. Specifically,
    it computes MSE between predicted and true values and (optionally) predicted std if the model
    has a variance head. We keep per-shot metrics and plot results over shot count.

    Args:
        model:  the trained model to evaluate
        dataloader: the dataloader containing the test data

    Returns:
        None, but plots the data
    """
    stats = evaluate_model_by_shot(
        model=model,
        autoencoder=autoencoder,
        dataloader=dataloader,
        shot_values=shot_values,
        include_shot_feature=include_shot_feature,
        has_variance_head=has_variance_head,
        fine_tune_eval=fine_tune_eval,
        single_shot_value=single_shot_value,
        compute_encoding_abs_diff=compute_encoding_abs_diff,
        noiseless_encodings=noiseless_encodings,
    )

    sorted_shots = stats["sorted_shots"]
    mean_mse = stats["mean_mse"]

    if has_variance_head:
        mean_std = stats["mean_pred_std"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5), sharex=True)
        axes = [ax]

    axes[0].plot(
        sorted_shots,
        mean_mse,
        '-o',
        linewidth=2,
        color=PLOT_COLORS["mse"],
        label='mean(MSE)',
    )
    axes[0].set_title("Average MSE vs Number of Shots")
    axes[0].set_xlabel("Number of shots")
    axes[0].set_ylabel("MSE")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(sorted_shots)
    axes[0].set_xticklabels([str(int(s)) for s in sorted_shots])
    axes[0].grid(True, alpha=0.3)
    encoding_noise_ax = None
    if "mean_encoding_abs_diff" in stats:
        mean_encoding_abs_diff = stats["mean_encoding_abs_diff"]
        encoding_noise_ax = axes[0].twinx()
        encoding_noise_ax.plot(
            sorted_shots,
            mean_encoding_abs_diff,
            '--s',
            linewidth=2,
            color=PLOT_COLORS["encoding_noise"],
            label='mean(|sampled EV - noiseless EV|)',
        )
        encoding_noise_ax.set_ylabel(
            "Mean absolute encoding diff", color=PLOT_COLORS["encoding_noise"]
        )
        encoding_noise_ax.tick_params(axis='y', labelcolor=PLOT_COLORS["encoding_noise"])

    handles0, labels0 = axes[0].get_legend_handles_labels()
    if encoding_noise_ax is not None:
        handles1, labels1 = encoding_noise_ax.get_legend_handles_labels()
        axes[0].legend(handles0 + handles1, labels0 + labels1, loc="best")
    else:
        axes[0].legend(loc="best")

    if has_variance_head:
        axes[1].plot(
            sorted_shots,
            mean_std,
            marker='o',
            linewidth=2,
            color=PLOT_COLORS["pred_std"],
        )
        axes[1].set_title("Average Predicted Std vs Number of Shots")
        axes[1].set_xlabel("Number of shots")
        axes[1].set_ylabel("Predicted std")
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(sorted_shots)
        axes[1].set_xticklabels([str(int(s)) for s in sorted_shots])
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    os.makedirs("evaluation_results", exist_ok=True)
    fig.savefig(f"evaluation_results/{name}.png")


def evaluate_model_by_shot(
        model,
        autoencoder,
        dataloader,
        shot_values,
        include_shot_feature,
        has_variance_head,
        fine_tune_eval=False,
        single_shot_value=None,
        compute_encoding_abs_diff=False,
        noiseless_encodings=None,
):
    """Compute per-shot MSE statistics (and predicted std stats when available)."""
    # Keep per-shot metrics so we can average across all examples at each shot count.
    mse_by_shots = {}
    std_by_shots = {} if has_variance_head else None
    encoding_abs_diff_by_shots = {} if compute_encoding_abs_diff else None
    warned_overlay_unavailable = False

    model.eval()
    if fine_tune_eval:
        if autoencoder is None:
            raise ValueError("fine_tune_eval=True requires a loaded autoencoder.")
        autoencoder.eval()
    num_seen = 0
    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Evaluating sampling results"):
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)

            if has_variance_head:
                mean = outputs[:, :model.latent_dim]
                log_var = outputs[:, model.latent_dim:]
                var = torch.exp(log_var)
                std = torch.sqrt(var).mean(dim=1).cpu().numpy()
            else:
                mean = outputs
            if fine_tune_eval:
                decoded = autoencoder.decode(mean)
                mse = torch.mean((decoded - target) ** 2, dim=(1, 2, 3)).cpu().numpy()
            else:
                mse = torch.mean((mean - target) ** 2, dim=1).cpu().numpy()

            batch_start_idx = num_seen
            num_shots = _resolve_batch_shots(
                pp=pp,
                batch_start_idx=batch_start_idx,
                batch_size=pp.shape[0],
                shot_values=shot_values,
                include_shot_feature=include_shot_feature,
                single_shot_value=single_shot_value,
                dataset=dataloader.dataset,
            )
            encoding_abs_diff = None
            if encoding_abs_diff_by_shots is not None:
                dataset = dataloader.dataset
                required_attrs = ("num_samples", "cluster_map", "prev_time_steps",
                                  "base_feature_dim")
                if not all(hasattr(dataset, attr) for attr in required_attrs):
                    if not warned_overlay_unavailable:
                        print(
                            "Encoding-noise overlay disabled: dataset does not expose "
                            "num_samples/cluster_map/prev_time_steps/base_feature_dim."
                        )
                        warned_overlay_unavailable = True
                    encoding_abs_diff_by_shots = None
                elif noiseless_encodings is None:
                    if not warned_overlay_unavailable:
                        print(
                            "Encoding-noise overlay disabled: noiseless encodings were not loaded."
                        )
                        warned_overlay_unavailable = True
                    encoding_abs_diff_by_shots = None
                else:
                    base_feature_dim = int(dataset.base_feature_dim)
                    pp_base = pp[:, :, :base_feature_dim].detach().cpu().numpy().astype(
                        np.float64, copy=False
                    )
                    batch_size = int(pp.shape[0])
                    expanded_indices = np.arange(
                        batch_start_idx, batch_start_idx + batch_size, dtype=np.int64
                    )
                    original_sample_indices = expanded_indices % int(dataset.num_samples)
                    prev_time_steps = int(dataset.prev_time_steps)
                    if pp_base.shape[1] != prev_time_steps:
                        raise ValueError(
                            f"Sequence length mismatch: pp has {pp_base.shape[1]} timesteps, "
                            f"dataset expects prev_time_steps={prev_time_steps}."
                        )
                    encoding_abs_diff = np.empty((batch_size,), dtype=np.float64)
                    for local_i, sample_idx in enumerate(original_sample_indices):
                        start = 50 * (int(sample_idx) + 1) - prev_time_steps
                        end = 50 * (int(sample_idx) + 1)
                        cluster_indices = np.asarray(dataset.cluster_map[start:end], dtype=np.int64)
                        noiseless_pp = np.asarray(
                            noiseless_encodings[cluster_indices, :base_feature_dim],
                            dtype=np.float64
                        )
                        encoding_abs_diff[local_i] = float(
                            np.mean(np.abs(pp_base[local_i] - noiseless_pp))
                        )
            num_seen += pp.shape[0]

            if has_variance_head:
                iterator = zip(num_shots, mse, std)
            else:
                iterator = ((s, m, None) for s, m in zip(num_shots, mse))

            for sample_i, (shots_i, mse_i, std_i) in enumerate(iterator):
                shots_i = int(shots_i)
                mse_by_shots.setdefault(shots_i, []).append(float(mse_i))
                if has_variance_head:
                    std_by_shots.setdefault(shots_i, []).append(float(std_i))
                if encoding_abs_diff_by_shots is not None and encoding_abs_diff is not None:
                    encoding_abs_diff_by_shots.setdefault(shots_i, []).append(
                        float(encoding_abs_diff[sample_i])
                    )

    if not mse_by_shots:
        raise RuntimeError("No samples found in dataloader.")

    sorted_shots = np.array(sorted(mse_by_shots.keys()))
    mean_mse = np.array([np.mean(mse_by_shots[s]) for s in sorted_shots])
    std_mse = np.array([np.std(mse_by_shots[s]) for s in sorted_shots])

    result = {
        "sorted_shots": sorted_shots,
        "mean_mse": mean_mse,
        "std_mse": std_mse,
    }
    if has_variance_head:
        result["mean_pred_std"] = np.array([np.mean(std_by_shots[s]) for s in sorted_shots])
        result["std_pred_std"] = np.array([np.std(std_by_shots[s]) for s in sorted_shots])
    if encoding_abs_diff_by_shots is not None:
        result["mean_encoding_abs_diff"] = np.array(
            [np.mean(encoding_abs_diff_by_shots[s]) for s in sorted_shots]
        )
        result["std_encoding_abs_diff"] = np.array(
            [np.std(encoding_abs_diff_by_shots[s]) for s in sorted_shots]
        )
    return result


def evaluate_multiple_models_sampling_results(
        models_with_labels,
        dataloader,
        name,
        shot_values,
        include_shot_feature,
        has_variance_head,
        fine_tune_eval=False,
        single_shot_value=None,
        save_plot_data_path=None,
        compute_encoding_abs_diff=False,
        noiseless_encodings=None,
):
    """
    Evaluate multiple models and overlay MSE error-bar curves on one plot.
    """
    os.makedirs("evaluation_results", exist_ok=True)
    model_curves = []
    encoding_noise_overlay = None

    for model, autoencoder, label in models_with_labels:
        stats = evaluate_model_by_shot(
            model=model,
            autoencoder=autoencoder,
            dataloader=dataloader,
            shot_values=shot_values,
            include_shot_feature=include_shot_feature,
            has_variance_head=has_variance_head,
            fine_tune_eval=fine_tune_eval,
            single_shot_value=single_shot_value,
            compute_encoding_abs_diff=compute_encoding_abs_diff,
            noiseless_encodings=noiseless_encodings,
        )
        curve_row = {
            "label": str(label),
            "sorted_shots": [int(s) for s in stats["sorted_shots"]],
            "mean_mse": [float(v) for v in stats["mean_mse"]],
            "std_mse": [float(v) for v in stats["std_mse"]],
        }
        if has_variance_head:
            curve_row["mean_pred_std"] = [float(v) for v in stats["mean_pred_std"]]
            curve_row["std_pred_std"] = [float(v) for v in stats["std_pred_std"]]
        model_curves.append(curve_row)
        if "mean_encoding_abs_diff" in stats and encoding_noise_overlay is None:
            encoding_noise_overlay = {
                "sorted_shots": [int(s) for s in stats["sorted_shots"]],
                "mean_encoding_abs_diff": [float(v) for v in stats["mean_encoding_abs_diff"]],
                "std_encoding_abs_diff": [float(v) for v in stats["std_encoding_abs_diff"]],
            }

    _plot_multiple_model_curves(
        model_curves=model_curves,
        name=name,
        shot_values=shot_values,
        encoding_noise_overlay=encoding_noise_overlay,
    )

    if save_plot_data_path is not None:
        _save_multi_model_plot_data(
            save_plot_data_path=save_plot_data_path,
            eval_name=name,
            shot_values=shot_values,
            has_variance_head=bool(has_variance_head),
            include_shot_feature=bool(include_shot_feature),
            fine_tune_eval=bool(fine_tune_eval),
            model_curves=model_curves,
            encoding_noise_overlay=encoding_noise_overlay,
        )


def _plot_multiple_model_curves(model_curves, name, shot_values, encoding_noise_overlay=None):
    os.makedirs("evaluation_results", exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), sharex=True)
    ax.set_prop_cycle(color=PLOT_COLORS["multi_model_cycle"])
    for curve in model_curves:
        ax.plot(
            np.asarray(curve["sorted_shots"], dtype=np.int64),
            np.asarray(curve["mean_mse"], dtype=np.float64),
            '-o',
            linewidth=2,
            label=curve["label"],
        )

    all_shots = np.array(sorted(set(int(s) for s in shot_values)))
    ax.set_title("Average MSE vs Number of Shots", fontsize=16)
    ax.set_xlabel("Evaluation Measurement Shots", fontsize=14)
    ax.set_ylabel("Latent Vector Mean Squared Error", fontsize=14)
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_shots)
    ax.set_xticklabels([str(int(s)) for s in all_shots])
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, alpha=0.3)
    encoding_noise_ax = None
    if encoding_noise_overlay is not None:
        overlay_shots = np.asarray(
            encoding_noise_overlay.get("sorted_shots", []), dtype=np.int64
        )
        overlay_mean = np.asarray(
            encoding_noise_overlay.get("mean_encoding_abs_diff", []), dtype=np.float64
        )
        if overlay_shots.size > 0 and overlay_mean.size == overlay_shots.size:
            encoding_noise_ax = ax.twinx()
            encoding_noise_ax.plot(
                overlay_shots,
                overlay_mean,
                '--s',
                linewidth=2,
                color=PLOT_COLORS["encoding_noise"],
                label='mean(|sampled EV - noiseless EV|)',
            )
            encoding_noise_ax.set_ylabel(
                "Mean Absolute Encoding Error",
                color=PLOT_COLORS["encoding_noise"],
                fontsize=14,
            )
            encoding_noise_ax.tick_params(
                axis='y', labelsize=12, labelcolor=PLOT_COLORS["encoding_noise"]
            )

    handles0, labels0 = ax.get_legend_handles_labels()
    if encoding_noise_ax is not None:
        handles1, labels1 = encoding_noise_ax.get_legend_handles_labels()
        legend_handles = handles0 + handles1
        legend_labels = labels0 + labels1
    else:
        legend_handles = handles0
        legend_labels = labels0
    ax.legend(
        legend_handles,
        legend_labels,
        title="Training Measurement Shots",
        loc="best",
        fontsize=12,
        title_fontsize=14,
    )

    plt.tight_layout()
    plt.show()
    fig.savefig(f"evaluation_results/{name}.png", dpi=400)


def _save_multi_model_plot_data(
        save_plot_data_path,
        eval_name,
        shot_values,
        has_variance_head,
        include_shot_feature,
        fine_tune_eval,
        model_curves,
        encoding_noise_overlay=None,
):
    payload = {
        "version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plot_type": "multi_model_mse_vs_shots",
        "eval_name": str(eval_name),
        "shot_values": [int(s) for s in shot_values],
        "has_variance_head": bool(has_variance_head),
        "include_shot_feature": bool(include_shot_feature),
        "fine_tune_eval": bool(fine_tune_eval),
        "model_curves": model_curves,
        "encoding_noise_overlay": encoding_noise_overlay,
    }
    output_path = Path(save_plot_data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved plot data to: {output_path.resolve()}")


def _load_multi_model_plot_data(load_plot_data_path):
    input_path = Path(load_plot_data_path)
    with open(input_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("plot_type") != "multi_model_mse_vs_shots":
        raise ValueError(
            f"Unsupported plot_type in {input_path}: {payload.get('plot_type')}"
        )
    if "model_curves" not in payload or "shot_values" not in payload:
        raise ValueError(
            f"Invalid plot-data payload in {input_path}; missing model_curves/shot_values."
        )
    return payload


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate fixed-shot KMeans multi-shot model performance by shot count."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/lstm_quantum_kmeans_curriculum_shots_frozen_best.pth",
    )
    parser.add_argument(
        "--model-paths",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of model checkpoints to compare on the same plot.",
    )
    parser.add_argument(
        "--model-labels",
        type=str,
        nargs="+",
        default=None,
        help="Optional labels corresponding to --model-paths (same length).",
    )
    parser.add_argument(
        "--fine-tune-eval",
        action="store_true",
        help=(
            "Evaluate in image space by decoding model outputs with a fine-tuned autoencoder "
            "and comparing against target meltpool images."
        ),
    )
    parser.add_argument(
        "--autoencoder-model-path",
        type=str,
        default=None,
        help=(
            "Autoencoder checkpoint path for fine-tune eval. If omitted, inferred as "
            "<model-path>_autoencoder.pth."
        ),
    )
    parser.add_argument(
        "--autoencoder-model-paths",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional list of autoencoder checkpoints aligned with --model-paths for "
            "multi-model fine-tune evaluation."
        ),
    )
    parser.add_argument(
        "--multishot-ev-metadata-location",
        type=str,
        default=None,
        help="Path to precomputed multi-shot cluster EV metadata JSON.",
    )
    parser.add_argument(
        "--multishot-ev-data-location",
        type=str,
        default=None,
        help="Optional override path to the precomputed EV data memmap.",
    )
    parser.add_argument("--shot-values", type=int, nargs="+", default=None)
    parser.add_argument(
        "--target-latent-vectors-location",
        type=str,
        default="./process_parameters/test_latent_vectors.pt",
    )
    parser.add_argument(
        "--layer-img-map-location",
        type=str,
        default="./process_parameters/test_layer_img_map_subsetiso10.pkl",
        help="Required for --fine-tune-eval so dataset can load target images.",
    )
    parser.add_argument(
        "--meltpool-dir",
        type=str,
        default="../processed_images",
        help="Root meltpool image directory used when --fine-tune-eval is set.",
    )
    parser.add_argument(
        "--index-location",
        type=str,
        default="./process_parameters/test_data_index_map.pkl",
    )
    parser.add_argument(
        "--cluster-map-location",
        type=str,
        default="./process_parameters/kmeans/test_50000cluster_mapping.npy",
    )
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--prev-time-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument(
        "--include-shot-feature",
        action="store_true",
        help="Set if dataset inputs include normalized shot feature as last channel.",
    )
    parser.add_argument(
        "--has-variance-head",
        action="store_true",
        help="Set if model outputs mean+logvar (2*latent_dim).",
    )
    parser.add_argument(
        "--single-shot-value",
        type=int,
        default=None,
        help="Required when include-shot-feature is false and evaluating a single-shot model.",
    )
    parser.add_argument(
        "--num-parameters",
        type=int,
        default=None,
        help="Optional explicit input feature count for MeltpoolLSTM; default infers 33 or 34.",
    )
    parser.add_argument("--eval-name", type=str, default="sampling_evaluation")
    parser.add_argument(
        "--save-plot-data-path",
        type=str,
        default=None,
        help=(
            "Optional JSON path to save per-model per-shot evaluation statistics used for plotting. "
            "Useful to regenerate figures without rerunning model inference."
        ),
    )
    parser.add_argument(
        "--load-plot-data-path",
        type=str,
        default=None,
        help=(
            "Optional JSON path previously saved via --save-plot-data-path. "
            "When set, skips model evaluation and only recreates the figure."
        ),
    )
    parser.add_argument(
        "--load-pfi-json",
        type=str,
        default=None,
        help=(
            "Optional PFI JSON path previously saved via --run-pfi. "
            "When set, skips model evaluation and only recreates the PFI figure."
        ),
    )
    parser.add_argument(
        "--run-pfi",
        action="store_true",
        help=(
            "Run permutation feature importance instead of shot-curve plotting. "
            "Currently supported for single-shot latent-MSE evaluation "
            "(no shot feature, no variance head, no fine-tune eval)."
        ),
    )
    parser.add_argument(
        "--pfi-repeats",
        type=int,
        default=3,
        help="Number of random permutations per feature per batch.",
    )
    parser.add_argument(
        "--pfi-max-batches",
        type=int,
        default=None,
        help="Optional cap on number of evaluation batches for faster PFI runs.",
    )
    parser.add_argument(
        "--pfi-seed",
        type=int,
        default=0,
        help="Random seed used for permutation sampling.",
    )
    parser.add_argument(
        "--pfi-output-prefix",
        type=str,
        default=None,
        help="Optional output name prefix; defaults to <eval-name>.",
    )
    parser.add_argument(
        "--noiseless-encodings-location",
        type=str,
        default="process_parameters/kmeans/encoded_50000clusters_mb_iso10.npy",
        help=(
            "Path to noiseless cluster encodings (num_clusters x 3*num_qubits) used as the "
            "baseline for encoding-noise overlay."
        ),
    )
    parser.add_argument(
        "--disable-encoding-noise-overlay",
        action="store_true",
        help="Disable overlay of mean absolute encoding difference vs noiseless baseline.",
    )
    return parser


if __name__ == '__main__':
    args = _build_arg_parser().parse_args()

    if args.load_plot_data_path is not None and args.load_pfi_json is not None:
        raise ValueError("Use only one of --load-plot-data-path or --load-pfi-json.")

    if args.load_pfi_json is not None:
        payload = _load_pfi_plot_data(args.load_pfi_json)
        pfi_name = args.eval_name if args.eval_name else payload.get("eval_name",
                                                                     "sampling_evaluation")
        out_png = Path("evaluation_results") / f"{pfi_name}_pfi.png"
        _plot_pfi_payload(payload=payload, out_png=out_png)
        print(f"Saved PFI plot to: {out_png.resolve()}")
        raise SystemExit(0)

    if args.load_plot_data_path is not None:
        payload = _load_multi_model_plot_data(args.load_plot_data_path)
        plot_name = args.eval_name if args.eval_name else payload.get("eval_name",
                                                                      "sampling_evaluation")
        recomputed_overlay = None
        if not bool(args.disable_encoding_noise_overlay):
            if args.multishot_ev_metadata_location is None:
                raise ValueError(
                    "--multishot-ev-metadata-location is required with --load-plot-data-path "
                    "to recompute encoding-noise overlay."
                )

            payload_shots = [int(s) for s in payload.get("shot_values", [])]
            if args.shot_values:
                overlay_shots = [int(s) for s in args.shot_values]
            else:
                overlay_shots = payload_shots
            if not overlay_shots:
                raise ValueError(
                    "Cannot recompute encoding-noise overlay because no shot values are available."
                )

            overlay_dataset = KMeansMultiShotMeltpoolDataset(
                shot_values=overlay_shots,
                target_latent_vectors_location=args.target_latent_vectors_location,
                index_location=args.index_location,
                cluster_map_location=args.cluster_map_location,
                precomputed_cluster_ev_metadata_location=args.multishot_ev_metadata_location,
                precomputed_cluster_ev_data_location=args.multishot_ev_data_location,
                include_shot_feature=False,
                target_image=False,
                prev_time_steps=args.prev_time_steps,
                num_qubits=args.num_qubits,
                num_clusters=args.num_clusters,
            )
            noiseless_encodings, _ = _load_noiseless_encodings_with_checks(
                requested_path=args.noiseless_encodings_location,
                multishot_ev_metadata_location=args.multishot_ev_metadata_location,
                expected_feature_dim=int(overlay_dataset.base_feature_dim),
                expected_num_clusters=int(args.num_clusters),
            )
            _quick_validate_noiseless_alignment(
                dataset=overlay_dataset,
                noiseless_encodings=noiseless_encodings,
            )
            recomputed_overlay = _compute_encoding_noise_overlay_from_dataset(
                dataset=overlay_dataset,
                noiseless_encodings=noiseless_encodings,
            )

        _plot_multiple_model_curves(
            model_curves=payload["model_curves"],
            name=plot_name,
            shot_values=payload["shot_values"],
            encoding_noise_overlay=recomputed_overlay,
        )
        raise SystemExit(0)

    if not args.fine_tune_eval and (
            args.autoencoder_model_path is not None or args.autoencoder_model_paths is not None
    ):
        raise ValueError(
            "--autoencoder-model-path/--autoencoder-model-paths require --fine-tune-eval."
        )
    if args.include_shot_feature and args.single_shot_value is not None:
        raise ValueError(
            "--single-shot-value should not be set when --include-shot-feature is enabled."
        )

    inferred_num_parameters = 34 if args.include_shot_feature else 33
    num_parameters = int(
        args.num_parameters) if args.num_parameters is not None else inferred_num_parameters
    shot_conditioned_mse_mode = bool(args.include_shot_feature) and (
        not bool(args.has_variance_head))
    if shot_conditioned_mse_mode and num_parameters != 34:
        raise ValueError(
            "Shot-conditioned MSE evaluation expects 34 input features "
            "(33 base + 1 normalized shot feature)."
        )
    if shot_conditioned_mse_mode:
        print("Evaluation mode: shot-conditioned MSE (single latent head, shot feature enabled).")

    if args.multishot_ev_metadata_location is None:
        raise ValueError(
            "--multishot-ev-metadata-location is required unless --load-plot-data-path or "
            "--load-pfi-json is used."
        )
    if not args.shot_values:
        raise ValueError(
            "--shot-values is required unless --load-plot-data-path or --load-pfi-json is used."
        )

    dataset = KMeansMultiShotMeltpoolDataset(
        shot_values=args.shot_values,
        target_latent_vectors_location=args.target_latent_vectors_location,
        index_location=args.index_location,
        cluster_map_location=args.cluster_map_location,
        precomputed_cluster_ev_metadata_location=args.multishot_ev_metadata_location,
        precomputed_cluster_ev_data_location=args.multishot_ev_data_location,
        include_shot_feature=bool(args.include_shot_feature),
        target_image=bool(args.fine_tune_eval),
        layer_img_num_file=args.layer_img_map_location if args.fine_tune_eval else None,
        meltpool_dir=args.meltpool_dir if args.fine_tune_eval else None,
        prev_time_steps=args.prev_time_steps,
        num_qubits=args.num_qubits,
        num_clusters=args.num_clusters,
    )

    # dataset = KMeansStochasticShotMeltpoolDataset(
    #     target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
    #     index_location="process_parameters/test_data_index_map.pkl",
    #     cluster_map_location=f"process_parameters/kmeans/test_{args.num_clusters}cluster_mapping.npy",
    #     layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
    #     encoded_clusters_location="process_parameters/kmeans/encoded_50000clusters_mb_iso10_1blocks_sampled_4096shots.mmap",
    #     full_shots=int(4096),
    #     shot_values=args.shot_values,
    #     meltpool_dir="../processed_images",
    #     prev_time_steps=args.prev_time_steps,
    #     num_qubits=11,
    #     num_clusters=args.num_clusters
    # )

    compute_encoding_abs_diff = (not bool(args.disable_encoding_noise_overlay)) and (
        not bool(args.run_pfi)
    )
    noiseless_encodings = None
    if compute_encoding_abs_diff:
        noiseless_encodings, resolved_noiseless_path = _load_noiseless_encodings_with_checks(
            requested_path=args.noiseless_encodings_location,
            multishot_ev_metadata_location=args.multishot_ev_metadata_location,
            expected_feature_dim=int(getattr(dataset, "base_feature_dim", 0)),
            expected_num_clusters=int(args.num_clusters),
        )
        _quick_validate_noiseless_alignment(
            dataset=dataset,
            noiseless_encodings=noiseless_encodings,
        )
        print(
            "Encoding-noise overlay enabled with noiseless baseline: "
            f"{Path(resolved_noiseless_path).resolve()}"
        )

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    shot_values = [int(s) for s in args.shot_values]

    model_paths = args.model_paths if args.model_paths else [args.model_path]
    model_labels = args.model_labels
    if model_labels is not None and len(model_labels) != len(model_paths):
        raise ValueError("--model-labels length must match --model-paths length.")
    if model_labels is None:
        model_labels = [Path(p).stem for p in model_paths]
    if args.autoencoder_model_paths is not None and len(args.autoencoder_model_paths) != len(
            model_paths):
        raise ValueError("--autoencoder-model-paths length must match --model-paths length.")

    models_with_labels = []
    for i, (path, label) in enumerate(zip(model_paths, model_labels)):
        model_i = MeltpoolLSTM(
            num_parameters=num_parameters,
            latent_vec_dim=args.latent_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            uncertainty_estimation=bool(args.has_variance_head),
            precomputed_data=False,
        )
        load_model(model_i, path)
        model_i.to(DEVICE)
        autoencoder_i = None
        if args.fine_tune_eval:
            autoencoder_i = ConvAutoencoder(in_channels=1, latent_dim=args.latent_dim)
            if args.autoencoder_model_paths is not None:
                auto_path = args.autoencoder_model_paths[i]
            elif args.autoencoder_model_path is not None:
                auto_path = args.autoencoder_model_path
            else:
                auto_path = path.replace(".pth", "_autoencoder.pth")
            load_model(autoencoder_i, auto_path)
            autoencoder_i.to(DEVICE)
        models_with_labels.append((model_i, autoencoder_i, label))

    if len(models_with_labels) == 1:
        if args.run_pfi:
            if args.include_shot_feature:
                raise ValueError(
                    "--run-pfi currently supports only single-shot inputs (33 features).")
            if args.has_variance_head:
                raise ValueError("--run-pfi currently does not support variance-head models.")
            if args.fine_tune_eval:
                raise ValueError("--run-pfi currently supports latent-space MSE only.")
            feature_labels = _build_feature_labels(
                num_parameters=num_parameters,
                num_qubits=args.num_qubits,
                include_shot_feature=False,
            )
            out_prefix = args.pfi_output_prefix if args.pfi_output_prefix else args.eval_name
            run_permutation_feature_importance(
                model=models_with_labels[0][0],
                dataloader=dataloader,
                feature_labels=feature_labels,
                eval_name=out_prefix,
                pfi_repeats=args.pfi_repeats,
                pfi_max_batches=args.pfi_max_batches,
                pfi_seed=args.pfi_seed,
            )
            raise SystemExit(0)

        evaluate_sampling_results(
            model=models_with_labels[0][0],
            dataloader=dataloader,
            name=args.eval_name,
            shot_values=shot_values,
            include_shot_feature=bool(args.include_shot_feature),
            has_variance_head=bool(args.has_variance_head),
            fine_tune_eval=bool(args.fine_tune_eval),
            autoencoder=models_with_labels[0][1],
            single_shot_value=args.single_shot_value,
            compute_encoding_abs_diff=compute_encoding_abs_diff,
            noiseless_encodings=noiseless_encodings,
        )
    else:
        resolved_save_path = args.save_plot_data_path
        if resolved_save_path is None:
            resolved_save_path = f"evaluation_results/{args.eval_name}_plot_data.json"
        evaluate_multiple_models_sampling_results(
            models_with_labels=models_with_labels,
            dataloader=dataloader,
            name=args.eval_name,
            shot_values=shot_values,
            include_shot_feature=bool(args.include_shot_feature),
            has_variance_head=bool(args.has_variance_head),
            fine_tune_eval=bool(args.fine_tune_eval),
            single_shot_value=args.single_shot_value,
            save_plot_data_path=resolved_save_path,
            compute_encoding_abs_diff=compute_encoding_abs_diff,
            noiseless_encodings=noiseless_encodings,
        )
