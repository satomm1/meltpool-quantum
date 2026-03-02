import torch
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt
import tqdm

from torch_meltpool_datasets import KMeansPrecomputedDataset
from meltpool_predictor import MeltpoolLSTM
from utils import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 512  # Must match the latent_vec_dim used during training


def evaluate_sampling_results(model, dataloader):
    """
    This function evaluates the sampling results of the model on the given dataloader. Specifically,
    it computes the MSE error between predicted and true values and the predicted standard
    deviation. We keep track of the results for different number of shots, and plot the results
    over the number of shots.

    Args:
        model:  the trained model to evaluate
        dataloader: the dataloader containing the test data

    Returns:
        None, but plots the data
    """

    # Keep per-shot metrics so we can average across all examples at each shot count.
    mse_by_shots = {}
    std_by_shots = {}

    model.eval()
    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Evaluating sampling results"):
            pp, target = batch
            pp = pp.to(DEVICE)
            target = target.to(DEVICE)
            outputs = model(pp)

            mean = outputs[:, :model.latent_dim]
            mse = torch.mean((mean - target) ** 2, dim=1).cpu().numpy()

            log_var = outputs[:, model.latent_dim:]
            var = torch.exp(log_var)
            std = torch.sqrt(var).mean(dim=1).cpu().numpy()

            # The last feature is 1/sqrt(shots), so invert it back to shots.
            num_shots = pp[:, 0, -1]
            num_shots = torch.round(1.0 / (num_shots ** 2)).long().cpu().numpy()

            for shots_i, mse_i, std_i in zip(num_shots, mse, std):
                shots_i = int(shots_i)
                mse_by_shots.setdefault(shots_i, []).append(float(mse_i))
                std_by_shots.setdefault(shots_i, []).append(float(std_i))

    if not mse_by_shots:
        print("No samples found in dataloader.")
        return

    sorted_shots = np.array(sorted(mse_by_shots.keys()))
    mean_mse = np.array([np.mean(mse_by_shots[s]) for s in sorted_shots])
    mean_std = np.array([np.mean(std_by_shots[s]) for s in sorted_shots])
    std_mse = np.array([np.std(mse_by_shots[s]) for s in sorted_shots])
    std_std = np.array([np.std(std_by_shots[s]) for s in sorted_shots])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    axes[0].plot(sorted_shots, mean_mse, marker='o', linewidth=2)
    axes[0].fill_between(sorted_shots, mean_mse - std_mse, mean_mse + std_mse, alpha=0.2)
    axes[0].set_title("Average MSE vs Number of Shots")
    axes[0].set_xlabel("Number of shots")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(sorted_shots, mean_std, marker='o', linewidth=2, color='tab:orange')
    axes[1].fill_between(sorted_shots, mean_std - std_std, mean_std + std_std,
                         alpha=0.2, color='tab:orange')
    axes[1].set_title("Average Predicted Std vs Number of Shots")
    axes[1].set_xlabel("Number of shots")
    axes[1].set_ylabel("Predicted std")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # Load the model and dataloader
    model = MeltpoolLSTM(num_parameters=34, latent_vec_dim=512, hidden_size=256, num_layers=4,
                         uncertainty_estimation=False, precomputed_data=True)
    load_model(model, "./models/lstm_quantum_4layers256_0.001_1blocks_precomputed_sampled_best.pth")
    model.to(DEVICE)

    dataset = KMeansPrecomputedDataset(
        metadata_location="./process_parameters/sampled_data"
                          "/test_precomputed_sampled_50000clusters_5shots_256-4096_metadata.json",
        target_latent_vectors_location="./process_parameters/test_latent_vectors.pt",
        expanded_index_location="./process_parameters/sampled_data"
                                "/test_precomputed_sampled_50000clusters_5shots_256-4096_expanded_index.mmap",
        data_location="./process_parameters/sampled_data"
                      "/test_precomputed_sampled_50000clusters_5shots_256-4096_data"
                      ".mmap"
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    # Evaluate the sampling results
    evaluate_sampling_results(model, dataloader)
