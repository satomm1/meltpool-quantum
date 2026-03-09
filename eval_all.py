import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.utils.data import Subset
from tqdm import tqdm

from autoencoder import ConvAutoencoder
from meltpool_predictor import MeltpoolLSTM, MeltpoolNN
from torch_meltpool_datasets import (
    KMeansMeltpoolDataset,
    KMeansRealQuantumSubsetDataset,
    MeltpoolDataset,
)
from utils import load_model

LEGACY_CONFIG = {
    "decoder_model_path": "models/autoencoder_best_BCE512.pth",
}

REAL_QC_SUBSET_CONFIG = {
    "decoder_model_path": "models/autoencoder_best_BCE512.pth",
    "batch_size": 64,
    # Set this to your real-QC model checkpoint.
    "real_qc_model_path": "models/lstm_quantum_kmeans_50000_4layers256_0.001_1blocks_realqc_subset_best.pth",
    "q_kmeans_model_path": "models/lstm_quantum_kmeans_50000_4layers256_0.001_1blocks_subset_best.pth",
    "classical_model_path": "models/lstm_classical_4layers256_0.001_subset_best.pth",
    "real_qc_encoded_clusters_location": "./process_parameters/quantum_data/quantum_encoded_clusters.mmap",
    "real_qc_precomputed_ev_data_location": "./process_parameters/quantum_data/cluster_ev_cache.mmap",
    "real_qc_precomputed_ev_metadata_location": "./process_parameters/quantum_data/cluster_ev_cache_metadata.json",
    "real_qc_num_selected_clusters": None,
    "real_qc_num_qubits": 11,
    "real_qc_num_shots": 4096,
    "real_qc_test_usable_indices_location": "./process_parameters/quantum_data/usable_sample_indices_test.npy",
    "real_qc_test_compact_cluster_map_location": "./process_parameters/quantum_data/compact_cluster_map_test.mmap",
    "real_qc_target_latent_vectors_location": "./process_parameters/test_latent_vectors.pt",
    "real_qc_layer_img_map_location": "./process_parameters/test_layer_img_map_subsetiso10.pkl",
    "real_qc_meltpool_dir": "../processed_images",
    "real_qc_prev_time_steps": 50,
    "real_qc_num_parameters": 33,
    "real_qc_hidden_size": 256,
    "real_qc_num_layers": 4,
    "real_qc_drop_prob": 0.2,
    "q_kmeans_encoded_clusters_location": "process_parameters/kmeans/encoded_50000clusters_mb_iso10.npy",
    "q_kmeans_target_latent_vectors_location": "process_parameters/test_latent_vectors.pt",
    "q_kmeans_index_location": "process_parameters/test_data_index_map.pkl",
    "q_kmeans_cluster_map_location": "process_parameters/kmeans/test_50000cluster_mapping.npy",
    "q_kmeans_layer_img_map_location": "./process_parameters/test_layer_img_map_subsetiso10.pkl",
    "q_kmeans_meltpool_dir": "../processed_images",
    "q_kmeans_prev_time_steps": 50,
    "q_kmeans_num_qubits": 11,
    "q_kmeans_num_clusters": 50000,
    "q_kmeans_num_parameters": 33,
    "q_kmeans_hidden_size": 256,
    "q_kmeans_num_layers": 4,
    "q_kmeans_drop_prob": 0.2,
    "classical_data_location": "./process_parameters/test_data.mmap",
    "classical_target_latent_vectors_location": "./process_parameters/test_latent_vectors.pt",
    "classical_index_location": "./process_parameters/test_data_index_map.pkl",
    "classical_layer_img_map_location": "./process_parameters/test_layer_img_map_classical.pkl",
    "classical_meltpool_dir": "../processed_images",
    "classical_prev_time_steps": 50,
    "classical_num_parameters": 10,
    "classical_hidden_size": 256,
    "classical_num_layers": 4,
    "classical_drop_prob": 0.2,
    "subset_metrics_txt": "evaluation_results/metrics_real_qc_subset.txt",
    "subset_metrics_json": "evaluation_results/metrics_real_qc_subset.json",
}


def evaluate_model(model, dataloader, decoder):
    """
    Evaluate the model on the test dataset and compute metrics.
    Args:
        model: The trained model to evaluate
        dataloader: DataLoader for the test dataset
        decoder: the decoder to convert latent vectors back to images
    Returns:
        A dictionary containing the computed metrics (MSE, PSNR, SSIM)
    """
    model.eval()
    mse_total = 0
    psnr_total = 0
    ssim_total = 0
    num_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs, targets = batch
            latent = model(inputs)
            outputs = decoder.decode(latent)

            # Remove channel dim (for grayscale images)
            # now outputs and targets should be in shape (batch_size, height, width)
            outputs = outputs.squeeze(1)
            targets = targets.squeeze(1)

            # Compute metrics for the batch
            mse_batch = compute_mse(outputs, targets)
            psnr_batch = compute_psnr(outputs, targets, mse_batch)
            ssim_batch = compute_ssim(outputs, targets)

            mse_total += torch.sum(mse_batch).item()  # Sum MSE over the batch
            psnr_total += torch.sum(psnr_batch).item()  # Sum PSNR over the batch
            ssim_total += torch.sum(ssim_batch).item()  # Sum SSIM over the batch
            num_samples += inputs.size(0)

    # Average metrics over all samples
    metrics = {
        'MSE': mse_total / num_samples,
        'PSNR': psnr_total / num_samples,
        'SSIM': ssim_total / num_samples
    }
    return metrics


def compute_mse(outputs, targets):
    # Compute MSE using torch to handle batches
    mse = torch.mean((outputs - targets) ** 2, dim=[1, 2])
    return mse


def compute_psnr(outputs, targets, mse):
    # Compute PSNR using torch to handle batches
    psnr = 10 * torch.log10(1.0 / mse)  # Assuming pixel values are in the range [0, 1]
    return psnr


def compute_ssim(outputs, targets):
    # Compute SSIM using SKImage's structural_similarity function
    # Go one by one through the batch since structural_similarity does not support batches
    ssim = torch.zeros(outputs.size(0))
    for i in range(outputs.size(0)):
        ssim[i] = structural_similarity(targets[i].cpu().numpy(), outputs[i].cpu().numpy(),
                                        data_range=1.0)
    return ssim


def _load_decoder(decoder_model_path):
    decoder = ConvAutoencoder(in_channels=1, latent_dim=512)
    load_model(decoder, decoder_model_path)
    return decoder


def _load_subset_indices(indices_path):
    indices = np.load(indices_path)
    if indices.ndim != 1:
        raise ValueError(f"Subset indices must be 1D, got shape {indices.shape}.")
    if indices.size == 0:
        raise ValueError("Subset indices are empty.")
    indices = indices.astype(np.int64, copy=False)
    if int(indices.min()) < 0:
        raise ValueError("Subset indices contain negative values.")
    if np.unique(indices).size != indices.size:
        raise ValueError("Subset indices contain duplicates; expected unique sample IDs.")
    return indices


def _validate_subset_indices(indices, dataset, dataset_name):
    if int(indices.max()) >= len(dataset):
        raise ValueError(
            f"Subset index out of bounds for {dataset_name}: "
            f"max_index={int(indices.max())}, dataset_len={len(dataset)}"
        )


def _print_metrics_table(metrics_rows):
    print("Evaluation Results:")
    print("Model\tMSE\tPSNR\tSSIM")
    for row in metrics_rows:
        print(
            f"{row['model']}\t{row['MSE']:.8f}\t{row['PSNR']:.4f}\t{row['SSIM']:.4f}"
        )


def _write_metrics_txt(metrics_rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Model\tMSE\tPSNR\tSSIM\n")
        for row in metrics_rows:
            f.write(
                f"{row['model']}\t{row['MSE']:.8f}\t{row['PSNR']:.4f}\t{row['SSIM']:.4f}\n"
            )


def _write_metrics_json(metrics_rows, output_path, extra=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": metrics_rows,
    }
    if extra is not None:
        payload["metadata"] = extra
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_legacy_evaluation():
    """
    This script is used to evaluate the test set of all model against the ground truth image.
    While other scripts evaluate against the latent vector, this final evaluation is against
    the actual image. We evaluate using several metrics: 
    - MSE (Mean Squared Error)
    - PSNR (Peak Signal-to-Noise Ratio)
    - SSIM (Structural Similarity Index Measure)
    """
    trained_decoder = _load_decoder(LEGACY_CONFIG["decoder_model_path"])

    # ----- 1. Classical LSTM -----
    test_dataset = MeltpoolDataset(
        data_location="./process_parameters/test_data.mmap",
        target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
        index_location="./process_parameters/test_data_index_map.pkl",
        data_type='classical',
        merged=False,
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_classical.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    c_lstm_model = MeltpoolLSTM(
        num_parameters=10,
        latent_vec_dim=512,
        hidden_size=512,
        num_layers=4,
        drop_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(c_lstm_model, "models/lstm_classical_4layers512_0.001_best.pth")
    c_lstm_metrics = evaluate_model(c_lstm_model, test_dataloader, trained_decoder)

    # ----- 2. Classical FCNN -----
    test_dataset = MeltpoolDataset(
        data_location="./process_parameters/test_data.mmap",
        target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
        index_location="./process_parameters/test_data_index_map.pkl",
        data_type='classical',
        merged=True,
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_classical.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    c_fcnn_model = MeltpoolNN(
        input_size=350,
        latent_vec_dim=512,
        num_layers=4,
        hidden_size=1024,
        drop_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(c_fcnn_model, "models/nn_classical_4layers1024_0.0001_best.pth")
    c_fcnn_metrics = evaluate_model(c_fcnn_model, test_dataloader, trained_decoder)

    # ----- 3. Quantum LSTM -----
    test_dataset = MeltpoolDataset(
        data_location="./process_parameters/test_data_quantum_subsetiso10.mmap",
        target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
        index_location="./process_parameters/test_data_index_map_subsetiso10.pkl",
        data_type='quantum',
        merged=False,
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    q_lstm_model = MeltpoolLSTM(
        num_parameters=33,
        latent_vec_dim=512,
        hidden_size=256,
        num_layers=4,
        drop_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(q_lstm_model, "models/lstm_quantum_4layers256_0.001_1blocks_best.pth")
    q_lstm_metrics = evaluate_model(q_lstm_model, test_dataloader, trained_decoder)

    # ----- 4. Quantum LSTM with K-Means -----
    test_dataset = KMeansMeltpoolDataset(
        encoded_clusters_location=f"process_parameters/kmeans/encoded"
                                  f"_{50000}clusters_mb_iso10_1blocks.npy",
        target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
        index_location="process_parameters/test_data_index_map.pkl",
        cluster_map_location=f"process_parameters/kmeans/test_"
                             f"50000cluster_mapping.npy",
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_classical.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    load_model(q_lstm_model,
               "models/lstm_quantum_kmeans_50000_4layers256_0.001_1blocks_best.pth")
    q_lstm_kmeans_metrics = evaluate_model(q_lstm_model, test_dataloader, trained_decoder)

    # ----- 4. Quantum FCNN -----
    test_dataset = MeltpoolDataset(
        data_location="./process_parameters/test_data_quantum_subset7_50.npy",
        target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
        index_location="./process_parameters/test_data_index_map_subset7_50.pkl",
        data_type='quantum',
        merged=True,
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_subset7_50.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    q_fcnn_model = MeltpoolNN(
        input_size=354,
        latent_vec_dim=512,
        num_layers=4,
        hidden_size=2048,
        drop_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(q_fcnn_model, "models/nn_quantum_4layers2048_0.0001_1blocks_best.pth")
    q_fcnn_metrics = evaluate_model(q_fcnn_model, test_dataloader, trained_decoder)

    # Print results
    print("Evaluation Results:")
    print("Model\tMSE\tPSNR\tSSIM")
    print(
        f"Classical LSTM\t{c_lstm_metrics['MSE']:.8f}\t{c_lstm_metrics['PSNR']:.4f}\t"
        f"{c_lstm_metrics['SSIM']:.4f}")
    print(
        f"Classical FCNN\t{c_fcnn_metrics['MSE']:.8f}\t{c_fcnn_metrics['PSNR']:.4f}\
        t{c_fcnn_metrics['SSIM']:.4f}")
    print(
        f"Quantum LSTM\t{q_lstm_metrics['MSE']:.8f}\t{q_lstm_metrics['PSNR']:.4f}\
        t{q_lstm_metrics['SSIM']:.4f}")
    print(
        f"Quantum LSTM with K-Means\t{q_lstm_kmeans_metrics['MSE']:.8f}\
        t{q_lstm_kmeans_metrics['PSNR']:.4f}\t{q_lstm_kmeans_metrics['SSIM']:.4f}")
    print(
        f"Quantum FCNN\t{q_fcnn_metrics['MSE']:.8f}\t{q_fcnn_metrics['PSNR']:.4f}\
        t{q_fcnn_metrics['SSIM']:.4f}")

    metrics_rows = [
        {"model": "Classical LSTM", **c_lstm_metrics},
        {"model": "Classical FCNN", **c_fcnn_metrics},
        {"model": "Quantum LSTM", **q_lstm_metrics},
        {"model": "Quantum LSTM with K-Means", **q_lstm_kmeans_metrics},
        {"model": "Quantum FCNN", **q_fcnn_metrics},
    ]

    os.makedirs("evaluation_results", exist_ok=True)
    _write_metrics_txt(metrics_rows, "evaluation_results/metrics.txt")


def run_real_qc_subset_evaluation():
    cfg = REAL_QC_SUBSET_CONFIG
    if not cfg["real_qc_model_path"]:
        raise ValueError(
            "Set REAL_QC_SUBSET_CONFIG['real_qc_model_path'] before running --mode real_qc_subset."
        )

    trained_decoder = _load_decoder(cfg["decoder_model_path"])
    subset_indices = _load_subset_indices(cfg["real_qc_test_usable_indices_location"])

    # 1) Real-QC model on real-QC subset dataset
    real_qc_dataset = KMeansRealQuantumSubsetDataset(
        encoded_clusters_location=cfg["real_qc_encoded_clusters_location"],
        precomputed_cluster_ev_data_location=cfg["real_qc_precomputed_ev_data_location"],
        precomputed_cluster_ev_metadata_location=cfg["real_qc_precomputed_ev_metadata_location"],
        usable_sample_indices_location=cfg["real_qc_test_usable_indices_location"],
        compact_cluster_map_location=cfg["real_qc_test_compact_cluster_map_location"],
        target_latent_vectors_location=cfg["real_qc_target_latent_vectors_location"],
        num_selected_clusters=cfg["real_qc_num_selected_clusters"],
        num_qubits=cfg["real_qc_num_qubits"],
        num_shots=cfg["real_qc_num_shots"],
        prev_time_steps=cfg["real_qc_prev_time_steps"],
        include_shot_feature=False,
        target_image=True,
        layer_img_num_file=cfg["real_qc_layer_img_map_location"],
        meltpool_dir=cfg["real_qc_meltpool_dir"],
    )
    real_qc_loader = torch.utils.data.DataLoader(
        real_qc_dataset, batch_size=cfg["batch_size"], shuffle=False
    )
    real_qc_model = MeltpoolLSTM(
        num_parameters=cfg["real_qc_num_parameters"],
        latent_vec_dim=512,
        hidden_size=cfg["real_qc_hidden_size"],
        num_layers=cfg["real_qc_num_layers"],
        drop_prob=cfg["real_qc_drop_prob"],
        uncertainty_estimation=False,
    )
    load_model(real_qc_model, cfg["real_qc_model_path"])
    real_qc_metrics = evaluate_model(real_qc_model, real_qc_loader, trained_decoder)

    # 2) Quantum KMeans baseline filtered to identical subset sample IDs
    q_kmeans_full_dataset = KMeansMeltpoolDataset(
        encoded_clusters_location=cfg["q_kmeans_encoded_clusters_location"],
        target_latent_vectors_location=cfg["q_kmeans_target_latent_vectors_location"],
        index_location=cfg["q_kmeans_index_location"],
        cluster_map_location=cfg["q_kmeans_cluster_map_location"],
        target_image=True,
        layer_img_num_file=cfg["q_kmeans_layer_img_map_location"],
        meltpool_dir=cfg["q_kmeans_meltpool_dir"],
        prev_time_steps=cfg["q_kmeans_prev_time_steps"],
        sampled=False,
        num_qubits=cfg["q_kmeans_num_qubits"],
        num_clusters=cfg["q_kmeans_num_clusters"],
    )
    _validate_subset_indices(subset_indices, q_kmeans_full_dataset, "Quantum KMeans baseline")
    q_kmeans_dataset = Subset(q_kmeans_full_dataset, subset_indices.tolist())
    q_kmeans_loader = torch.utils.data.DataLoader(
        q_kmeans_dataset, batch_size=cfg["batch_size"], shuffle=False
    )
    q_kmeans_model = MeltpoolLSTM(
        num_parameters=cfg["q_kmeans_num_parameters"],
        latent_vec_dim=512,
        hidden_size=cfg["q_kmeans_hidden_size"],
        num_layers=cfg["q_kmeans_num_layers"],
        drop_prob=cfg["q_kmeans_drop_prob"],
        uncertainty_estimation=False,
    )
    load_model(q_kmeans_model, cfg["q_kmeans_model_path"])
    q_kmeans_metrics = evaluate_model(q_kmeans_model, q_kmeans_loader, trained_decoder)

    # 3) Classical LSTM baseline filtered to identical subset sample IDs
    c_lstm_full_dataset = MeltpoolDataset(
        data_location=cfg["classical_data_location"],
        target_latent_vectors_location=cfg["classical_target_latent_vectors_location"],
        index_location=cfg["classical_index_location"],
        data_type="classical",
        merged=False,
        target_image=True,
        layer_img_num_file=cfg["classical_layer_img_map_location"],
        meltpool_dir=cfg["classical_meltpool_dir"],
        prev_time_steps=cfg["classical_prev_time_steps"],
    )
    _validate_subset_indices(subset_indices, c_lstm_full_dataset, "Classical LSTM baseline")
    c_lstm_dataset = Subset(c_lstm_full_dataset, subset_indices.tolist())
    c_lstm_loader = torch.utils.data.DataLoader(
        c_lstm_dataset, batch_size=cfg["batch_size"], shuffle=False
    )
    c_lstm_model = MeltpoolLSTM(
        num_parameters=cfg["classical_num_parameters"],
        latent_vec_dim=512,
        hidden_size=cfg["classical_hidden_size"],
        num_layers=cfg["classical_num_layers"],
        drop_prob=cfg["classical_drop_prob"],
        uncertainty_estimation=False,
    )
    load_model(c_lstm_model, cfg["classical_model_path"])
    c_lstm_metrics = evaluate_model(c_lstm_model, c_lstm_loader, trained_decoder)

    # Safety check: all evaluations must run over the same number of samples.
    expected_num_samples = len(subset_indices)
    if len(real_qc_dataset) != expected_num_samples:
        raise ValueError(
            f"Real-QC dataset size mismatch: {len(real_qc_dataset)} vs {expected_num_samples}."
        )
    if len(q_kmeans_dataset) != expected_num_samples:
        raise ValueError(
            f"Quantum KMeans subset size mismatch: {len(q_kmeans_dataset)} vs {expected_num_samples}."
        )
    if len(c_lstm_dataset) != expected_num_samples:
        raise ValueError(
            f"Classical subset size mismatch: {len(c_lstm_dataset)} vs {expected_num_samples}."
        )

    metrics_rows = [
        {"model": "Real-QC LSTM", **real_qc_metrics},
        {"model": "Quantum LSTM with K-Means (subset-matched)", **q_kmeans_metrics},
        {"model": "Classical LSTM (subset-matched)", **c_lstm_metrics},
    ]
    _print_metrics_table(metrics_rows)

    _write_metrics_txt(metrics_rows, cfg["subset_metrics_txt"])
    _write_metrics_json(
        metrics_rows,
        cfg["subset_metrics_json"],
        extra={
            "mode": "real_qc_subset",
            "num_samples_evaluated": int(expected_num_samples),
            "subset_indices_path": str(Path(cfg["real_qc_test_usable_indices_location"]).resolve()),
        },
    )


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate meltpool predictors in legacy mode or real-QC subset-matched mode."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="legacy",
        choices=["legacy", "real_qc_subset"],
        help=(
            "legacy: preserve current eval_all behavior. "
            "real_qc_subset: evaluate only real-QC LSTM + requested baselines on the same subset."
        ),
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()

    if args.mode == "legacy":
        run_legacy_evaluation()
    else:
        run_real_qc_subset_evaluation()
