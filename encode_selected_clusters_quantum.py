import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import tqdm

from encoder import QuantumComputerProcessParameterEncoder


def _count_dtype_for_shots(num_shots: int) -> np.dtype:
    if num_shots <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if num_shots <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if num_shots <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    raise ValueError("num_shots is too large to store in uint32.")


def _counts_to_array(
        counts_row: Dict[str, Dict[str, int]],
        num_qubits: int,
        dtype: np.dtype,
) -> np.ndarray:
    arr = np.zeros((3, 2 ** num_qubits), dtype=dtype)
    for axis_idx, key in enumerate(("x_counts", "y_counts", "z_counts")):
        for bitstring, count in counts_row[key].items():
            arr[axis_idx, int(bitstring, 2)] = count
    return arr


def encode_selected_clusters_on_quantum_computer(
        kmeans_path: Path,
        selected_cluster_ids_path: Path,
        output_memmap_path: Path,
        output_metadata_path: Path,
        num_qubits: int = 11,
        num_pps: int = 10,
        num_blocks: int = 1,
        alpha: float = 1.0,
        isotropic: bool = True,
        merge: bool = False,
        backend_name: str = "ibm_torino",
        api_key_file: str = "apikey.json",
        crn: str = None,
        save_directory: str = "quantum_results",
        shots: int = 4096,
        batch_size: int = 8,
        fake: bool = False,
        resume: bool = True,
) -> None:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    if shots <= 0:
        raise ValueError("shots must be > 0.")

    with open(kmeans_path, "rb") as f:
        kmeans = pickle.load(f)
    centers = kmeans.cluster_centers_

    selected_cluster_ids = np.load(selected_cluster_ids_path)
    selected_cluster_ids = np.asarray(selected_cluster_ids, dtype=np.int64)
    if selected_cluster_ids.ndim != 1:
        raise ValueError("selected_cluster_ids must be a 1D array.")
    if selected_cluster_ids.size == 0:
        raise ValueError("selected_cluster_ids is empty.")
    if int(selected_cluster_ids.max()) >= centers.shape[0] or int(selected_cluster_ids.min()) < 0:
        raise ValueError(
            "selected_cluster_ids contain out-of-range values for the loaded KMeans centers.")

    selected_centers = centers[selected_cluster_ids]
    if selected_centers.shape[1] != num_pps:
        raise ValueError(
            f"Selected center dimension ({selected_centers.shape[1]}) does not match --num-pps ({num_pps})."
        )

    output_memmap_path.parent.mkdir(parents=True, exist_ok=True)
    output_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_metadata_path.with_suffix(".progress.json")

    # Do full size to allow for more clusters later without changing memmap shape, but only write
    # selected clusters based on selected_cluster_ids.
    count_dtype = _count_dtype_for_shots(shots)
    memmap_shape = (centers.shape[0], 3, 2 ** num_qubits)
    encoded_clusters = np.memmap(
        output_memmap_path,
        dtype=count_dtype,
        mode="r+" if resume and output_memmap_path.exists() else "w+",
        shape=memmap_shape,
    )

    next_index = 0
    job_ids: List[str] = []
    if resume and progress_path.exists():
        with open(progress_path, "r", encoding="utf-8") as f:
            progress = json.load(f)
        next_index = int(progress.get("next_index", 0))
        job_ids = list(progress.get("job_ids", []))

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kmeans_path": str(kmeans_path.resolve()),
        "selected_cluster_ids_path": str(selected_cluster_ids_path.resolve()),
        "output_memmap_path": str(output_memmap_path.resolve()),
        "num_selected_clusters": int(selected_centers.shape[0]),
        "num_qubits": int(num_qubits),
        "num_pps": int(num_pps),
        "num_blocks": int(num_blocks),
        "alpha": float(alpha),
        "isotropic": bool(isotropic),
        "merge": bool(merge),
        "backend_name": backend_name,
        "shots": int(shots),
        "dtype": str(count_dtype),
        "shape": list(memmap_shape),
        "fake_backend": bool(fake),
        "status": "in_progress",
        "next_index": int(next_index),
        "job_ids": job_ids,
    }
    with open(output_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    encoder = QuantumComputerProcessParameterEncoder(
        num_qubits=num_qubits,
        num_pps=num_pps,
        num_blocks=num_blocks,
        alpha=alpha,
        isotropic=isotropic,
        merge=merge,
        processed_data_directory="process_parameters",
        save_directory=save_directory,
        api_key_file=api_key_file,
        crn=crn,
        backend_name=backend_name,
        fake=fake,
    )

    user_input = input(
        f"About to encode {selected_centers.shape[0] - next_index} selected cluster centers on "
        f"backend "
        f"'{encoder.backend.name}' with {shots} shots per basis circuit. Proceed? (y/n): "
    )
    if user_input.lower() != "y":
        print("Aborted by user.")
        return

    for start in tqdm.tqdm(range(next_index, selected_centers.shape[0], batch_size),
                           desc="Encoding selected centers"):
        end = min(start + batch_size, selected_centers.shape[0])
        batch = selected_centers[start:end]

        counts_batch = encoder.run_circuit(batch, shots=shots)
        for local_idx, counts_row in enumerate(counts_batch):
            global_idx = start + local_idx
            encoded_clusters[global_idx] = _counts_to_array(
                counts_row=counts_row,
                num_qubits=num_qubits,
                dtype=count_dtype,
            )

        encoded_clusters.flush()

        metadata["next_index"] = int(end)
        metadata["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "next_index": int(end),
                    "job_ids": metadata["job_ids"],
                    "updated_at_utc": metadata["updated_at_utc"],
                },
                f,
                indent=2,
            )
        with open(output_metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    metadata["status"] = "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["next_index"] = int(selected_centers.shape[0])
    with open(output_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if progress_path.exists():
        progress_path.unlink()

    print(f"Wrote encoded selected clusters to: {output_memmap_path}")
    print(f"Wrote metadata to: {output_metadata_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Encode selected KMeans cluster centers on real IBM quantum hardware using sampler counts."
    )
    parser.add_argument("--kmeans-path", type=Path, required=True)
    parser.add_argument("--selected-cluster-ids", type=Path, required=True)
    parser.add_argument("--output-memmap", type=Path, required=True)
    parser.add_argument("--output-metadata", type=Path, required=True)
    parser.add_argument("--num-qubits", type=int, default=11)
    parser.add_argument("--num-pps", type=int, default=10)
    parser.add_argument("--num-blocks", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--backend-name", type=str, default="ibm_torino")
    parser.add_argument("--api-key-file", type=str, default="apikey.json")
    parser.add_argument("--crn", type=str,
                        default="crn:v1:bluemix:public:quantum-computing:us-east:a/0d940a59b3684541bae050f33af15f99:98ac63b0-7a49-4808-9605-7245b2a0dae5::")
    parser.add_argument("--save-directory", type=str,
                        default="./process_parameters/quantum_data/individual_results/")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--anisotropic", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    encode_selected_clusters_on_quantum_computer(
        kmeans_path=args.kmeans_path,
        selected_cluster_ids_path=args.selected_cluster_ids,
        output_memmap_path=args.output_memmap,
        output_metadata_path=args.output_metadata,
        num_qubits=args.num_qubits,
        num_pps=args.num_pps,
        num_blocks=args.num_blocks,
        alpha=args.alpha,
        isotropic=not args.anisotropic,
        merge=args.merge,
        backend_name=args.backend_name,
        api_key_file=args.api_key_file,
        crn=args.crn,
        save_directory=args.save_directory,
        shots=args.shots,
        batch_size=args.batch_size,
        fake=args.fake,
        resume=not args.no_resume,
    )
