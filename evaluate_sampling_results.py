import torch
from torch.utils.data import DataLoader
import argparse

import numpy as np
import matplotlib.pyplot as plt
import tqdm
import os

from torch_meltpool_datasets import KMeansMultiShotMeltpoolDataset, \
    KMeansStochasticShotMeltpoolDataset
from meltpool_predictor import MeltpoolLSTM
from utils import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 512  # Must match the latent_vec_dim used during training


def evaluate_sampling_results(model, dataloader, name):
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

            # The last feature is log(num_shots) and then normalized between [0,1],
            # Now we unnormalize it back to the original shot counts, then invert to get the number of shots.
            norm_num_shots = pp[:, 0, -1]
            log_num_shots = norm_num_shots * (torch.log(
                torch.tensor(max(args.shot_values), dtype=torch.float32)) - torch.log(
                torch.tensor(min(args.shot_values), dtype=torch.float32))) + torch.log(
                torch.tensor(min(args.shot_values), dtype=torch.float32))
            num_shots = torch.exp(log_num_shots).cpu().numpy()
            num_shots = np.round(num_shots).astype(int)  # Round to nearest integer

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

    os.makedirs("evaluation_results", exist_ok=True)
    fig.savefig(f"evaluation_results/{name}.png")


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
        "--multishot-ev-metadata-location",
        type=str,
        required=True,
        help="Path to precomputed multi-shot cluster EV metadata JSON.",
    )
    parser.add_argument(
        "--multishot-ev-data-location",
        type=str,
        default=None,
        help="Optional override path to the precomputed EV data memmap.",
    )
    parser.add_argument("--shot-values", type=int, nargs="+", required=True)
    parser.add_argument(
        "--target-latent-vectors-location",
        type=str,
        default="./process_parameters/test_latent_vectors.pt",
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
    parser.add_argument("--eval-name", type=str, default="sampling_evaluation")
    return parser


if __name__ == '__main__':
    args = _build_arg_parser().parse_args()

    # 3 * (10 pp + 1) + 1 shot feature = 34
    model = MeltpoolLSTM(
        num_parameters=34,
        latent_vec_dim=args.latent_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        uncertainty_estimation=True,
        precomputed_data=False,
    )
    load_model(model, args.model_path)
    model.to(DEVICE)

    dataset = KMeansMultiShotMeltpoolDataset(
        shot_values=args.shot_values,
        target_latent_vectors_location=args.target_latent_vectors_location,
        index_location=args.index_location,
        cluster_map_location=args.cluster_map_location,
        precomputed_cluster_ev_metadata_location=args.multishot_ev_metadata_location,
        precomputed_cluster_ev_data_location=args.multishot_ev_data_location,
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

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    evaluate_sampling_results(model, dataloader, args.eval_name)
