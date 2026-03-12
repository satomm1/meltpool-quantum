import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TITLE_FONT_SIZE = 20
AXIS_LABEL_FONT_SIZE = 18
TICK_FONT_SIZE = 14
SUBPLOT_TITLE_FONT_SIZE = 12


def _resolve_data_path(path_str: str, metadata_path: Path) -> Path:
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate.resolve()
    return (metadata_path.parent / candidate).resolve()


def _load_metadata(metadata_path: Path) -> dict:
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_ev_data_path(metadata: dict, metadata_path: Path) -> Path:
    for key in ("cluster_ev_data_path", "output_ev_data_path"):
        value = metadata.get(key)
        if value:
            resolved = _resolve_data_path(str(value), metadata_path)
            if resolved.exists():
                return resolved
            raise FileNotFoundError(f"EV data file does not exist: {resolved}")
    raise KeyError(
        "Could not locate EV data path in metadata. Expected one of keys: "
        "cluster_ev_data_path, output_ev_data_path."
    )


def _extract_shape(metadata: dict) -> tuple:
    shape = metadata.get("shape")
    if not shape:
        raise KeyError("Metadata is missing required key: shape")
    shape = tuple(int(x) for x in shape)
    if len(shape) not in (2, 3):
        raise ValueError(f"Expected EV shape rank 2 or 3, got shape={shape}")
    return shape


def _observable_labels(num_features: int, num_qubits: int = None) -> list:
    if num_qubits is None:
        if num_features % 3 == 0:
            num_qubits = num_features // 3
        else:
            return [f"obs_{i}" for i in range(num_features)]

    expected = num_qubits * 3
    if expected != num_features:
        raise ValueError(
            f"Feature mismatch: num_qubits={num_qubits} implies {expected} features, "
            f"but metadata indicates {num_features}."
        )

    labels = []
    for qubit in range(num_qubits):
        labels.extend([f"X_q{qubit}", f"Y_q{qubit}", f"Z_q{qubit}"])
    return labels


def _observable_label_latex(label: str) -> str:
    parts = label.split("_q")
    if len(parts) == 2 and parts[0] in ("X", "Y", "Z") and parts[1].isdigit():
        axis = parts[0].lower()
        qubit = int(parts[1])
        return rf"$\sigma_{{{qubit}}}^{{{axis}}}$"
    return label


def _load_cluster_feature_matrix(metadata_path: Path, shot_index: int):
    metadata = _load_metadata(metadata_path)
    ev_data_path = _extract_ev_data_path(metadata, metadata_path)
    shape = _extract_shape(metadata)

    ev_memmap = np.memmap(
        str(ev_data_path),
        dtype=np.float32,
        mode="r",
        shape=shape,
    )

    shot_label = "single"
    if len(shape) == 3:
        num_shots, num_clusters, num_features = shape
        if shot_index < 0 or shot_index >= num_shots:
            raise ValueError(
                f"shot_index out of range: got {shot_index}, expected [0, {num_shots - 1}]"
            )
        matrix = ev_memmap[shot_index]
        shot_values = metadata.get("shot_values")
        if isinstance(shot_values, list) and len(shot_values) == num_shots:
            shot_label = f"shots{int(shot_values[shot_index])}"
        else:
            shot_label = f"shotidx{shot_index}"
    else:
        num_clusters, num_features = shape
        matrix = ev_memmap

    num_qubits = metadata.get("num_qubits")
    labels = _observable_labels(num_features, int(num_qubits) if num_qubits is not None else None)
    return matrix, labels, shot_label, metadata_path.stem


def _select_clusters(matrix: np.ndarray, max_clusters: int = None) -> np.ndarray:
    if max_clusters is None:
        return matrix
    if max_clusters <= 0:
        raise ValueError("max_clusters must be > 0 when provided.")
    if max_clusters >= matrix.shape[0]:
        return matrix
    idx = np.linspace(0, matrix.shape[0] - 1, max_clusters, dtype=np.int64)
    return matrix[idx]


def _plot_hist_grid(matrix: np.ndarray, labels: list, bins: int, out_path: Path, title: str):
    num_features = matrix.shape[1]
    cols = int(np.ceil(np.sqrt(num_features)))
    rows = int(np.ceil(num_features / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for i in range(num_features):
        ax = axes_flat[i]
        ax.hist(matrix[:, i], bins=bins, range=(-1.0, 1.0), color="tab:blue", alpha=0.8)
        ax.set_title(_observable_label_latex(labels[i]), fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.set_xlim(-1.0, 1.0)
        ax.tick_params(axis="both", which="major", labelsize=TICK_FONT_SIZE)
        ax.grid(True, alpha=0.3)

    for i in range(num_features, len(axes_flat)):
        axes_flat[i].axis("off")

    fig.suptitle(title, fontsize=TITLE_FONT_SIZE)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_hist_per_observable(matrix: np.ndarray, labels: list, bins: int, output_dir: Path,
                              prefix: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, label in enumerate(labels):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(matrix[:, i], bins=bins, range=(-1.0, 1.0), color="tab:blue", alpha=0.8)
        ax.set_title(
            f"{_observable_label_latex(label)} Distribution Across Clusters",
            fontsize=TITLE_FONT_SIZE,
        )
        ax.set_xlabel("Expectation value", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Count", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", which="major", labelsize=TICK_FONT_SIZE)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(0, 12000)
        ax.grid(True, alpha=0.3)
        out_path = output_dir / f"{prefix}_{label}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=600)
        plt.close(fig)


def _build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Plot histogram distributions of cluster expectation values, one per observable. "
            "Supports both multishot (S,C,F) and single-shot real-QC (C,F) EV caches."
        )
    )
    parser.add_argument("--ev-metadata", type=str, required=True,
                        help="Path to EV cache metadata JSON.")
    parser.add_argument(
        "--shot-index",
        type=int,
        default=0,
        help="Shot index to visualize for multishot caches (ignored for single-shot caches).",
    )
    parser.add_argument("--bins", type=int, default=40, help="Number of histogram bins.")
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Optionally subsample to at most this many clusters for faster plotting.",
    )
    parser.add_argument(
        "--per-observable-files",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, save one PNG per observable instead of one subplot grid figure.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results/cluster_ev_histograms",
        help="Directory where output figure(s) are written.",
    )
    return parser


def main():
    args = _build_parser().parse_args()
    metadata_path = Path(args.ev_metadata).resolve()
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if args.bins <= 0:
        raise ValueError("bins must be > 0.")

    matrix, labels, shot_label, metadata_stem = _load_cluster_feature_matrix(
        metadata_path=metadata_path,
        shot_index=args.shot_index,
    )
    matrix = _select_clusters(matrix, max_clusters=args.max_clusters)

    output_dir = Path(args.output_dir).resolve()
    prefix = f"{metadata_stem}_{shot_label}_clusters{matrix.shape[0]}_bins{args.bins}"
    if args.per_observable_files:
        _plot_hist_per_observable(
            matrix=matrix,
            labels=labels,
            bins=args.bins,
            output_dir=output_dir,
            prefix=prefix,
        )
        print(f"Saved {len(labels)} histogram files to: {output_dir}")
    else:
        out_path = output_dir / f"{prefix}_grid.png"
        title = (
            f"Observable expectation-value distributions across clusters "
            f"(features={matrix.shape[1]}, clusters={matrix.shape[0]}, {shot_label})"
        )
        _plot_hist_grid(
            matrix=matrix,
            labels=labels,
            bins=args.bins,
            out_path=out_path,
            title=title,
        )
        print(f"Saved histogram grid to: {out_path}")


if __name__ == "__main__":
    main()
