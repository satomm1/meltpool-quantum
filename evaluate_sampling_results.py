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

from autoencoder import ConvAutoencoder
from torch_meltpool_datasets import KMeansMultiShotMeltpoolDataset, \
    KMeansStochasticShotMeltpoolDataset
from meltpool_predictor import MeltpoolLSTM
from utils import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 512  # Must match the latent_vec_dim used during training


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
    )

    sorted_shots = stats["sorted_shots"]
    mean_mse = stats["mean_mse"]
    std_mse = stats["std_mse"]

    if has_variance_head:
        mean_std = stats["mean_pred_std"]
        std_std = stats["std_pred_std"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5), sharex=True)
        axes = [ax]

    axes[0].errorbar(
        sorted_shots,
        mean_mse,
        yerr=std_mse,
        fmt='-o',
        linewidth=2,
        capsize=4,
        elinewidth=1.5,
        label='mean(MSE) ± std(MSE)',
    )
    axes[0].set_title("Average MSE vs Number of Shots")
    axes[0].set_xlabel("Number of shots")
    axes[0].set_ylabel("MSE")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(sorted_shots)
    axes[0].set_xticklabels([str(int(s)) for s in sorted_shots])
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    if has_variance_head:
        axes[1].plot(sorted_shots, mean_std, marker='o', linewidth=2, color='tab:orange')
        axes[1].fill_between(sorted_shots, mean_std - std_std, mean_std + std_std,
                             alpha=0.2, color='tab:orange')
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
):
    """Compute per-shot MSE statistics (and predicted std stats when available)."""
    # Keep per-shot metrics so we can average across all examples at each shot count.
    mse_by_shots = {}
    std_by_shots = {} if has_variance_head else None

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

            num_shots = _resolve_batch_shots(
                pp=pp,
                batch_start_idx=num_seen,
                batch_size=pp.shape[0],
                shot_values=shot_values,
                include_shot_feature=include_shot_feature,
                single_shot_value=single_shot_value,
                dataset=dataloader.dataset,
            )
            num_seen += pp.shape[0]

            if has_variance_head:
                iterator = zip(num_shots, mse, std)
            else:
                iterator = ((s, m, None) for s, m in zip(num_shots, mse))

            for shots_i, mse_i, std_i in iterator:
                shots_i = int(shots_i)
                mse_by_shots.setdefault(shots_i, []).append(float(mse_i))
                if has_variance_head:
                    std_by_shots.setdefault(shots_i, []).append(float(std_i))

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
):
    """
    Evaluate multiple models and overlay MSE error-bar curves on one plot.
    """
    os.makedirs("evaluation_results", exist_ok=True)
    model_curves = []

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

    _plot_multiple_model_curves(
        model_curves=model_curves,
        name=name,
        shot_values=shot_values,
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
        )


def _plot_multiple_model_curves(model_curves, name, shot_values):
    os.makedirs("evaluation_results", exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), sharex=True)
    for curve in model_curves:
        ax.plot(
            np.asarray(curve["sorted_shots"], dtype=np.int64),
            np.asarray(curve["mean_mse"], dtype=np.float64),
            '-o',
            linewidth=2,
            label=curve["label"],
        )

    all_shots = np.array(sorted(set(int(s) for s in shot_values)))
    ax.set_title("Average MSE vs Number of Shots", fontsize=14)
    ax.set_xlabel("Evaluation Measurement Shots", fontsize=12)
    ax.set_ylabel("Latent Vector Mean Squared Error", fontsize=12)
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_shots)
    ax.set_xticklabels([str(int(s)) for s in all_shots])
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(
        title="Training Measurement Shots",
        loc="best",
        fontsize=12,
        title_fontsize=12,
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
):
    payload = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plot_type": "multi_model_mse_vs_shots",
        "eval_name": str(eval_name),
        "shot_values": [int(s) for s in shot_values],
        "has_variance_head": bool(has_variance_head),
        "include_shot_feature": bool(include_shot_feature),
        "fine_tune_eval": bool(fine_tune_eval),
        "model_curves": model_curves,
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
    return parser


if __name__ == '__main__':
    args = _build_arg_parser().parse_args()

    if args.load_plot_data_path is not None:
        payload = _load_multi_model_plot_data(args.load_plot_data_path)
        plot_name = args.eval_name if args.eval_name else payload.get("eval_name",
                                                                      "sampling_evaluation")
        _plot_multiple_model_curves(
            model_curves=payload["model_curves"],
            name=plot_name,
            shot_values=payload["shot_values"],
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
            "--multishot-ev-metadata-location is required unless --load-plot-data-path is used."
        )
    if not args.shot_values:
        raise ValueError(
            "--shot-values is required unless --load-plot-data-path is used."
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
        )
