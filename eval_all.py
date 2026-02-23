import torch
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

import os

from torch_meltpool_datasets import MeltpoolDataset
from meltpool_predictor import MeltpoolLSTM, MeltpoolNN
from autoencoder import ConvAutoencoder
from utils import load_model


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

            outputs = outputs.squeeze()  # Remove channel dimension if present
            targets = targets.squeeze()  # Remove channel dimension if present
            # Compute metrics for the batch
            mse_batch = compute_mse(outputs, targets)
            psnr_batch = compute_psnr(outputs, targets)
            ssim_batch = compute_ssim(outputs, targets)

            mse_total += mse_batch * inputs.size(0)
            psnr_total += psnr_batch * inputs.size(0)
            ssim_total += ssim_batch * inputs.size(0)
            num_samples += inputs.size(0)

    # Average metrics over all samples
    metrics = {
        'MSE': mse_total / num_samples,
        'PSNR': psnr_total / num_samples,
        'SSIM': ssim_total / num_samples
    }
    return metrics


def compute_mse(outputs, targets):
    # Compute MSE using SKImage's mean_squared_error function
    mse = mean_squared_error(targets.cpu().numpy(), outputs.cpu().numpy())
    return mse


def compute_psnr(outputs, targets):
    # Compute PSNR using SKImage's peak_signal_noise_ratio function
    psnr = peak_signal_noise_ratio(targets.cpu().numpy(), outputs.cpu().numpy(), data_range=1.0)
    return psnr


def compute_ssim(outputs, targets):
    # Compute SSIM using SKImage's structural_similarity function
    ssim = structural_similarity(targets.cpu().numpy(), outputs.cpu().numpy(), data_range=1.0)
    return ssim


if __name__ == "__main__":
    """
    This script is used to evaluate the test set of all model against the ground truth image.
    While other scripts evaluate against the latent vector, this final evaluation is against
    the actual image. We evaluate using several metrics: 
    - MSE (Mean Squared Error)
    - PSNR (Peak Signal-to-Noise Ratio)
    - SSIM (Structural Similarity Index Measure)
    """
    trained_decoder = ConvAutoencoder(in_channels=1, latent_dim=512)
    load_model(trained_decoder, "models/autoencoder_best_BCE512.pth")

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
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
    c_lstm_model = MeltpoolLSTM(
        num_parameters=10,
        latent_dim=512,
        lstm_hidden_size=512,
        lstm_num_layers=4,
        dropout_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(c_lstm_model, "models/c_lstm_model.pth")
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
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
    c_fcnn_model = MeltpoolNN(
        input_size=350,
        latent_dim=512,
        num_layers=4,
        hidden_size=1024,
        dropout_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(c_fcnn_model, "models/c_fcnn_model.pth")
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
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
    q_lstm_model = MeltpoolLSTM(
        num_parameters=33,
        latent_dim=512,
        lstm_hidden_size=512,
        lstm_num_layers=2,
        dropout_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(q_lstm_model, "models/q_lstm_model.pth")
    q_lstm_metrics = evaluate_model(q_lstm_model, test_dataloader, trained_decoder)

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
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
    q_fcnn_model = MeltpoolNN(
        input_size=354,
        latent_dim=512,
        num_layers=4,
        hidden_size=2048,
        dropout_prob=0.2,
        uncertainty_estimation=False
    )
    load_model(q_fcnn_model, "models/q_fcnn_model.pth")
    q_fcnn_metrics = evaluate_model(q_fcnn_model, test_dataloader, trained_decoder)

    # Print results
    print("Evaluation Results:")
    print("Model\tMSE\tPSNR\tSSIM")
    print(
        f"Classical LSTM\t{c_lstm_metrics['MSE']:.4f}\t{c_lstm_metrics['PSNR']:.4f}\t{c_lstm_metrics['SSIM']:.4f}")
    print(
        f"Classical FCNN\t{c_fcnn_metrics['MSE']:.4f}\t{c_fcnn_metrics['PSNR']:.4f}\t{c_fcnn_metrics['SSIM']:.4f}")
    print(
        f"Quantum LSTM\t{q_lstm_metrics['MSE']:.4f}\t{q_lstm_metrics['PSNR']:.4f}\t{q_lstm_metrics['SSIM']:.4f}")
    print(
        f"Quantum FCNN\t{q_fcnn_metrics['MSE']:.4f}\t{q_fcnn_metrics['PSNR']:.4f}\t{q_fcnn_metrics['SSIM']:.4f}")

    # Save results to a file
    os.makedirs("evaluation_results", exist_ok=True)
    with open("evaluation_results/metrics.txt", "w") as f:
        f.write("Model\tMSE\tPSNR\tSSIM\n")
        f.write(
            f"Classical LSTM\t{c_lstm_metrics['MSE']:.4f}\t{c_lstm_metrics['PSNR']:.4f}\t{c_lstm_metrics['SSIM']:.4f}\n")
        f.write(
            f"Classical FCNN\t{c_fcnn_metrics['MSE']:.4f}\t{c_fcnn_metrics['PSNR']:.4f}\t{c_fcnn_metrics['SSIM']:.4f}\n")
        f.write(
            f"Quantum LSTM\t{q_lstm_metrics['MSE']:.4f}\t{q_lstm_metrics['PSNR']:.4f}\t{q_lstm_metrics['SSIM']:.4f}\n")
        f.write(
            f"Quantum FCNN\t{q_fcnn_metrics['MSE']:.4f}\t{q_fcnn_metrics['PSNR']:.4f}\t{q_fcnn_metrics['SSIM']:.4f}\n")
