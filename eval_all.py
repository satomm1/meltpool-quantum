import torch
from skimage.metrics import structural_similarity
from tqdm import tqdm

import os

from torch_meltpool_datasets import MeltpoolDataset, KMeansMeltpoolDataset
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
    load_model(c_lstm_model, "models/lstm_classical_4layers512_0.001_best_ft.pth")
    load_model(trained_decoder,
               "models/lstm_classical_4layers512_0.001_best_ft_autoencoder.pth")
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
    load_model(c_fcnn_model, "models/nn_classical_4layers1024_0.0001_ft_best.pth")
    load_model(trained_decoder,
               "models/nn_classical_4layers1024_0.0001_ft_best_autoencoder.pth")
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
    load_model(q_lstm_model, "models/lstm_quantum_4layers256_0.001_1blocks_best_ft.pth")
    load_model(trained_decoder,
               "models/lstm_quantum_4layers256_0.001_1blocks_best_ft_autoencoder.pth")
    q_lstm_metrics = evaluate_model(q_lstm_model, test_dataloader, trained_decoder)

    # ----- 4. Quantum LSTM with K-Means -----
    test_dataset = KMeansMeltpoolDataset(
        encoded_clusters_location=f"process_parameters/kmeans/encoded"
                                  f"_{50000}clusters_mb_iso10.npy",
        target_latent_vectors_location="process_parameters/test_latent_vectors.pt",
        index_location="process_parameters/test_data_index_map.pkl",
        cluster_map_location=f"process_parameters/kmeans/test_"
                             f"50000cluster_mapping.npy",
        target_image=True,
        layer_img_num_file="./process_parameters/test_layer_img_map_subsetiso10.pkl",
        meltpool_dir="../processed_images"
    )
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    load_model(q_lstm_model,
               "models/lstm_quantum_kmeans_50000_4layers256_0.001_1blocks_ft_best.pth")
    load_model(trained_decoder,
               "models/lstm_quantum_kmeans_50000_4layers256_0.001_1blocks_ft_best_autoencoder.pth")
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
    load_model(q_fcnn_model, "models/nn_quantum_4layers2048_0.0001_1blocks_ft_best.pth")
    load_model(trained_decoder,
               "models/nn_quantum_4layers2048_0.0001_1blocks_ft_best_autoencoder.pth")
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

    # Save results to a file
    os.makedirs("evaluation_results", exist_ok=True)
    with open("evaluation_results/metrics.txt", "w") as f:
        f.write("Model\tMSE\tPSNR\tSSIM\n")
        f.write(
            f"Classical LSTM\t{c_lstm_metrics['MSE']:.8f}\t{c_lstm_metrics['PSNR']:.4f}\
            t{c_lstm_metrics['SSIM']:.4f}\n")
        f.write(
            f"Classical FCNN\t{c_fcnn_metrics['MSE']:.8f}\t{c_fcnn_metrics['PSNR']:.4f}\
            t{c_fcnn_metrics['SSIM']:.4f}\n")
        f.write(
            f"Quantum LSTM\t{q_lstm_metrics['MSE']:.8f}\t{q_lstm_metrics['PSNR']:.4f}\
            t{q_lstm_metrics['SSIM']:.4f}\n")
        f.write(
            f"Quantum LSTM with K-Means\t{q_lstm_kmeans_metrics['MSE']:.8f}\
            t{q_lstm_kmeans_metrics['PSNR']:.4f}\t{q_lstm_kmeans_metrics['SSIM']:.4f}\n")
        f.write(
            f"Quantum FCNN\t{q_fcnn_metrics['MSE']:.8f}\t{q_fcnn_metrics['PSNR']:.4f}\
            t{q_fcnn_metrics['SSIM']:.4f}\n")
