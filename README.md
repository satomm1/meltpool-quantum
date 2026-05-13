# LPBF Melt Pool Prediction with Quantum Encoding

This is the code repository for the paper:

> **A Hybrid Quantum-Classical Approach for Melt Pool Prediction in Laser Powder Bed Fusion**
>
> Presented at ASME 2026 IDETC/CIE in Houston, TX

**Authors:** Matthew M. Sato and Kincho H. Law  
Engineering Informatics Group, Stanford University

This project predicts melt pool behavior from LPBF process parameters using a hybrid workflow:
classical representation learning + quantum encoding + neural network regression.

This README highlights the pieces that were actually used in experiments.

## What was used

- **Autoencoder + autoencoder training** to learn compact latent representations of process
  parameters.
- **Quantum encoder + k-means clustering** to encode cluster centers instead of every raw sample.
- **Cluster selection for real hardware** to run only selected clusters on a real quantum computer.
- **Neural network training** on encoded features for melt pool prediction.
- **Training with different shot counts** to study prediction quality vs. sampling budget.
- **Feature-importance analysis** to identify which inputs matter most for model behavior.

## Setup

### Prerequisites

- Python 3.8+
- IBM Quantum account (for real-hardware runs): https://quantum.ibm.com/

### Installation

```bash
git clone https://github.com/satomm1/meltpool-quantum.git
cd meltpool-quantum
pip install -r requirements.txt
```

### IBM Quantum credentials (only for real-QC steps)

```python
from qiskit_ibm_runtime import QiskitRuntimeService

QiskitRuntimeService.save_account(token="YOUR_TOKEN_HERE")
```

## Core workflow

### 1) Preprocess Melt Pool Data

- 'process_pp_files.py' preprocesses raw process parameter files into a format suitable for
  training.
- 'process_images.py' preprocesses melt pool images for use as prediction targets.

### 2) Train the autoencoder

- `autoencoder.py` contains the autoencoder model used to compress process-parameter space.
- Use your training pipeline to produce latent embeddings that feed downstream clustering/encoding.

### 3) Cluster latent/process-parameter space and quantum-encode clusters

- `encoder.py` provides simulator and real-quantum-computer encoders.
- `encode_pps.py` encodes all process parameters using Estimator primitive
- `k_means.py` performs clustering, computes cluster centers, and encodes cluster centers using
  quantum simulator.
- `select_cluster_centers.py` selects cluster centers to be encoded and reused (only needed for
  real quantum encodings).
- `encode_selected_clusters_quantum.py` runs encoding only for selected clusters on real hardware.
- `precompute_multishot_cluster_expectations.py` and `precompute_sampled_expectations.py`
  and `precompute_real_qc_cluster_expectations.py` support multishot expectation generation.
- `build_real_qc_training_subset.py` builds training subsets based on real-QC cluster encodings.

### 4) Train neural predictors

- `meltpool_predictor.py` defines classical neural network prediction models and a training loop
  for learning neural network parameters.
- `torch_meltpool_datasets.py` provides melt pool dataset utilities.

### 5) Train/evaluate across different shot budgets

- `train_single_shot_models.py` trains models using simulator and different numbers of
  measurement shots.
- `analyze_shot_sampling_std.py` and `evaluate_sampling_results.py` analyze shot-dependent
  performance and uncertainty.

### 6) Analyze important features

- `eval_all.py` evaluates the simulated, classical, and real-QC results for MSE, PSNR, and SSIM
- `evaluate_sampling_results.py` used to evaluate models that use different numbers of
  measurement shots and compares the results
- `compute_classical_pp.py` and plotting/inspection utilities help compare classical parameters vs.
  encoded representations.
- 'plot_cluster_obervable_histograms.py' visualizes the distribution of cluster observable
  expectation values

## Useful scripts (at a glance)

- `autoencoder.py` - autoencoder definition for representation learning.
- `encoder.py` - simulator and real-hardware quantum encoding backends.
- `k_means.py` - clustering + cluster-center workflow.
- `select_cluster_centers.py` - choose representative clusters for QC encoding.
- `encode_selected_clusters_quantum.py` - encode selected clusters on real quantum hardware.
- `train_single_shot_models.py` - model training per shot count.
- `train_shot_conditioned_model.py` - shot-conditioned training.
- `evaluate_sampling_results.py` - aggregated evaluation/analysis (including feature importance
  workflows).

## Notes

- Real quantum hardware runs are optional; simulator-based paths are supported for local development
  and testing.
- The project includes additional utility scripts for preprocessing, diagnostics, and visualization.

## License

[MIT License](LICENSE)