import argparse

import torch
import torch.nn as nn

from meltpool_predictor import DEVICE, build_dataloader, get_model, train_network
from torch_meltpool_datasets import KMeansMultiShotMeltpoolDataset
from utils import load_model


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Train one LSTM per shot value using precomputed KMeans cluster EV cache."
    )
    parser.add_argument("--shot-values", type=int, nargs="+", required=True)
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--prev-time-steps", type=int, default=50)

    parser.add_argument("--multishot-ev-metadata-location", type=str, required=True)
    parser.add_argument("--multishot-ev-data-location", type=str, default=None)

    parser.add_argument(
        "--train-target-latent-vectors-location",
        type=str,
        default="process_parameters/train_latent_vectors.pt",
    )
    parser.add_argument(
        "--val-target-latent-vectors-location",
        type=str,
        default="process_parameters/val_latent_vectors.pt",
    )
    parser.add_argument(
        "--test-target-latent-vectors-location",
        type=str,
        default="process_parameters/test_latent_vectors.pt",
    )
    parser.add_argument("--train-index-location", type=str,
                        default="process_parameters/train_data_index_map.pkl")
    parser.add_argument("--val-index-location", type=str,
                        default="process_parameters/val_data_index_map.pkl")
    parser.add_argument("--test-index-location", type=str,
                        default="process_parameters/test_data_index_map.pkl")
    parser.add_argument(
        "--train-cluster-map-location",
        type=str,
        default="process_parameters/kmeans/train_50000cluster_mapping.npy",
    )
    parser.add_argument(
        "--val-cluster-map-location",
        type=str,
        default="process_parameters/kmeans/val_50000cluster_mapping.npy",
    )
    parser.add_argument(
        "--test-cluster-map-location",
        type=str,
        default="process_parameters/kmeans/test_50000cluster_mapping.npy",
    )

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--run-prefix", type=str, default="lstm_quantum_kmeans_single_shot")
    parser.add_argument(
        "--start-from-model",
        type=str,
        default=None,
        help="Optional path to initialize each shot model from existing weights.",
    )
    return parser


def _make_dataset(
        shot_value: int,
        target_latent_vectors_location: str,
        index_location: str,
        cluster_map_location: str,
        args,
):
    return KMeansMultiShotMeltpoolDataset(
        shot_values=[int(shot_value)],
        target_latent_vectors_location=target_latent_vectors_location,
        index_location=index_location,
        cluster_map_location=cluster_map_location,
        precomputed_cluster_ev_metadata_location=args.multishot_ev_metadata_location,
        precomputed_cluster_ev_data_location=args.multishot_ev_data_location,
        include_shot_feature=False,
        prev_time_steps=args.prev_time_steps,
        num_qubits=args.num_qubits,
        num_clusters=args.num_clusters,
    )


def main():
    args = _build_arg_parser().parse_args()
    torch.manual_seed(42)

    for shot in args.shot_values:
        shot = int(shot)
        if shot <= 0:
            raise ValueError(f"Invalid shot value: {shot}")
        print(f"\n=== Training single-shot model for {shot} shots ===")

        train_dataset = _make_dataset(
            shot_value=shot,
            target_latent_vectors_location=args.train_target_latent_vectors_location,
            index_location=args.train_index_location,
            cluster_map_location=args.train_cluster_map_location,
            args=args,
        )
        val_dataset = _make_dataset(
            shot_value=shot,
            target_latent_vectors_location=args.val_target_latent_vectors_location,
            index_location=args.val_index_location,
            cluster_map_location=args.val_cluster_map_location,
            args=args,
        )
        test_dataset = _make_dataset(
            shot_value=shot,
            target_latent_vectors_location=args.test_target_latent_vectors_location,
            index_location=args.test_index_location,
            cluster_map_location=args.test_cluster_map_location,
            args=args,
        )

        train_loader = build_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory,
            prefetch_factor=args.prefetch_factor,
        )
        val_loader = build_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory,
            prefetch_factor=args.prefetch_factor,
        )
        test_loader = build_dataloader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory,
            prefetch_factor=args.prefetch_factor,
        )

        # No uncertainty input; no shot feature included -> 3*(10+1)=33.
        model, _ = get_model(
            nn_type="lstm",
            num_parameters=33,
            latent_dim=args.latent_dim,
            hidden_size=args.hidden_dim,
            num_layers=args.num_layers,
            drop_prob=0.2,
            uncertainty=False,
            fine_tune=False,
            model_name=f"{args.run_prefix}_{shot}shots",
            precomputed_data=False,
        )
        if args.start_from_model:
            load_model(model, args.start_from_model)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.MSELoss()

        best_model_path = f"models/{args.run_prefix}_{shot}shots_best.pth"
        checkpoint_path = f"checkpoints/{args.run_prefix}_{shot}shots_checkpoint.pth"
        interim_path = f"models/{args.run_prefix}_{shot}shots_interim.pth"

        train_network(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.num_epochs,
            start_from_checkpoint=args.resume,
            checkpoint_path=checkpoint_path,
            best_model_path=best_model_path,
            log_dir=f"runs/{args.run_prefix}_{shot}shots",
            uncertainty=False,
            fine_tune=False,
            autoencoder=None,
            precomputed_data=False,
            save_every_steps=args.save_every_steps,
            interim_model_path=interim_path,
        )

        # Quick final test print
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for pp, target in test_loader:
                pp = pp.to(DEVICE)
                target = target.to(DEVICE)
                pred = model(pp)
                test_loss += criterion(pred, target).item()
        test_loss /= max(1, len(test_loader))
        print(f"[{shot} shots] test MSE: {test_loss:.6f}")


if __name__ == "__main__":
    main()
