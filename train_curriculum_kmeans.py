import argparse

import torch
import torch.nn as nn

from meltpool_predictor import (
    DEVICE,
    build_dataloader,
    get_datasets,
    get_model,
    train_network,
)


def _parse_curriculum_stages(stages_text: str):
    """
    Parse stage spec like:
      "4096;1024,2048,4096;256,512,1024,2048,4096"
    """
    stages = []
    for stage_str in stages_text.split(";"):
        stage_str = stage_str.strip()
        if not stage_str:
            continue
        shot_values = [int(x.strip()) for x in stage_str.split(",") if x.strip()]
        if not shot_values:
            raise ValueError(f"Invalid empty stage in curriculum spec: {stages_text}")
        if any(s <= 0 for s in shot_values):
            raise ValueError(f"All shot values must be > 0. Got stage: {shot_values}")
        if len(set(shot_values)) != len(shot_values):
            raise ValueError(f"Duplicate shots in stage: {shot_values}")
        stages.append(shot_values)
    if not stages:
        raise ValueError("No curriculum stages were parsed.")
    return stages


def _resolve_stage_epochs(stage_epochs, num_stages: int):
    if len(stage_epochs) == 1:
        return [int(stage_epochs[0])] * num_stages
    if len(stage_epochs) != num_stages:
        raise ValueError(
            f"--stage-epochs must have length 1 or {num_stages}, got {len(stage_epochs)}."
        )
    return [int(e) for e in stage_epochs]


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Curriculum training for KMeans multi-shot predictor."
    )
    parser.add_argument("--dataset", type=str, default="quantum", choices=["quantum"])
    parser.add_argument("--nn_type", type=str, default="lstm", choices=["lstm"])
    parser.add_argument("--kmeans", action="store_true", default=True)
    parser.add_argument("--uncertainty", action="store_true", default=True)
    parser.add_argument("--precomputed", action="store_true", default=False)
    parser.add_argument("--num-clusters", type=int, default=50000)
    parser.add_argument("--num-blocks", type=int, default=1)
    parser.add_argument("--minibatch", action="store_true")
    parser.add_argument("--prev-time-steps", type=int, default=50)

    parser.add_argument(
        "--curriculum-stages",
        type=str,
        default="4096;1024,2048,4096;256,512,1024,2048,4096",
        help="Semicolon-separated shot groups; each group is comma-separated shot values.",
    )
    parser.add_argument(
        "--stage-epochs",
        type=int,
        nargs="+",
        default=[15, 10, 10],
        help="Epochs per curriculum stage (either one value or one per stage).",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=3,
        help="Early stopping patience (per stage). 0 disables.",
    )

    parser.add_argument(
        "--multishot-ev-metadata-location",
        type=str,
        required=True,
        help="Precomputed multi-shot cluster EV metadata JSON.",
    )
    parser.add_argument(
        "--multishot-ev-data-location",
        type=str,
        default=None,
        help="Optional override path for multi-shot cluster EV memmap.",
    )

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--no-pin-memory", action="store_true")

    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--interim-model-path", type=str, default=None)
    parser.add_argument(
        "--run-name",
        type=str,
        default="lstm_quantum_kmeans_curriculum",
        help="Prefix for model/checkpoint/log output names.",
    )
    return parser


def main():
    args = _build_arg_parser().parse_args()
    torch.manual_seed(42)

    stages = _parse_curriculum_stages(args.curriculum_stages)
    stage_epochs = _resolve_stage_epochs(args.stage_epochs, len(stages))

    # LSTM quantum features: 3*(10+1)=33, plus 1/sqrt(shots) feature => 34
    n_parameters = 34

    model, autoencoder = get_model(
        nn_type=args.nn_type,
        num_parameters=n_parameters,
        latent_dim=args.latent_dim,
        hidden_size=args.hidden_dim,
        num_layers=args.num_layers,
        drop_prob=0.2,
        uncertainty=True,
        fine_tune=False,
        model_name=args.run_name,
        precomputed_data=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_function = nn.GaussianNLLLoss()

    best_model_path = f"models/{args.run_name}_best.pth"
    interim_model_path = args.interim_model_path or f"models/{args.run_name}_interim.pth"

    for stage_idx, (shot_values, num_epochs_stage) in enumerate(zip(stages, stage_epochs), start=1):
        print(
            f"\n=== Curriculum Stage {stage_idx}/{len(stages)} | "
            f"shots={shot_values} | epochs={num_epochs_stage} ==="
        )

        # After stage 1, freeze sequence encoder and only train output heads.
        if stage_idx == 2:
            print("Freezing LSTM parameters after Stage 1. Training only output heads.")
            for param in model.lstm.parameters():
                param.requires_grad = False
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

        train_dataset, val_dataset, _ = get_datasets(
            dataset_type=args.dataset,
            nn_type=args.nn_type,
            kmeans=True,
            num_clusters=args.num_clusters,
            num_blocks=args.num_blocks,
            minibatch=args.minibatch,
            uncertainty=True,
            fine_tune=False,
            prev_t=args.prev_time_steps,
            precomputed=False,
            shot_values=shot_values,
            multishot_ev_metadata_location=args.multishot_ev_metadata_location,
            multishot_ev_data_location=args.multishot_ev_data_location,
            stochastic_resample=False,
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

        stage_tag = f"stage{stage_idx}"
        model = train_network(
            model=model,
            criterion=loss_function,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs_stage,
            start_from_checkpoint=False,
            checkpoint_path=f"checkpoints/{args.run_name}_{stage_tag}.pth",
            best_model_path=best_model_path,
            log_dir=f"runs/{args.run_name}_{stage_tag}",
            uncertainty=True,
            fine_tune=False,
            autoencoder=autoencoder,
            precomputed_data=False,
            save_every_steps=args.save_every_steps,
            interim_model_path=interim_model_path,
            early_stop_patience=args.early_stop_patience,
        )

        # Continue next stage from best-so-far model.
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

    print(f"\nCurriculum training complete. Best model: {best_model_path}")


if __name__ == "__main__":
    main()
