# meltpool-quantum

- Encodes LPBF process parameters using quantum circuits.
- Uses quantum encoded process parameters with classical machine learning to predict melt pool shapes.
- Tests on a small dataset that uses a real quantum computer for inference.

## Prerequisites

- Python 3.8 or higher
- An IBM Quantum account (free at https://quantum.ibm.com/)

## Installation

1. Clone this repository:
```bash
git clone https://github.com/satomm1/meltpool-quantum.git
cd meltpool-quantum
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your IBM Quantum account:
   - Sign up for a free account at https://quantum.ibm.com/
   - Get your API token from the account settings
   - Save your account credentials:
   ```python
   from qiskit_ibm_runtime import QiskitRuntimeService
   QiskitRuntimeService.save_account(token='YOUR_TOKEN_HERE')
   ```

## Getting Started

### Running the Basic Example

The `quantum_hello_world.py` file contains a simple example that creates a Bell state (entangled quantum state) and runs it on a simulator:

```bash
python quantum_hello_world.py
```

This will:
1. Create a quantum circuit that generates a quantum state.
2. Run the circuit on a local simulator/fake backend/real quantum hardware (if enabled).
3. Display the measurement results

Make sure you have saved your IBM Quantum account credentials first!

## Quantum Encoding

`encoder.py`:
- Implements quantum encoding for LPBF process parameters (using Qiskit).
- Exposes a `SimulatorProcessParameterEncoder` class that encodes process parameters with a 
simulator
- Exposes a `QuantumComputerProcessParameterEncoder` class that encodes process parameters and runs 
on real quantum hardware.

`encode_pps.py`:
- Encode process parameters using the quantum simulator and saves the encoded data to a file.

`k_means.py`:
- Implements a simple k-means clustering algorithm to cluster the classical process parameters
- Finds the cluster centers and encodes these using the quantum encoder
- Creates a map that maps process parameters to their corresponding cluster centers and quantum 
encodings

`torch_meltpool_datasets.py`:
- Defines the PyTorch datasets for melt pool prediction, which can be used for training machine 
learning models.

`meltpool_predictor.py`:
- Implements a simple machine learning model that takes quantum encoded process parameters as input
and predicts melt pool shapes.
- Can use LSTM or Fully Connected layers.
- Can also use classical encoded process parameters for comparison.

`utils.py`:
- Contains utility functions for data loading, preprocessing, and visualization.


## Melt Pool Prediction


## License

[MIT License](LICENSE)