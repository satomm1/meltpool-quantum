# meltpool-quantum

A basic Qiskit project for running quantum algorithms on IBM's quantum computers.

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
1. Create a quantum circuit that generates an entangled Bell state
2. Run the circuit on a local simulator
3. Display the measurement results

### Running on Real Quantum Hardware

To run on actual IBM quantum computers, edit `quantum_hello_world.py` and uncomment these lines near the end of the `main()` function:

```python
# print("\n" + "=" * 60)
# ibm_results = run_on_ibm_quantum(circuit)
```

Make sure you have saved your IBM Quantum account credentials first!

## What's Included

- **quantum_hello_world.py**: A basic example demonstrating:
  - How to create a quantum circuit
  - How to run on a simulator
  - How to run on real IBM quantum hardware
  - Bell state creation (quantum entanglement demonstration)

- **requirements.txt**: Python dependencies including:
  - Qiskit: The main quantum computing SDK
  - qiskit-ibm-runtime: For accessing IBM quantum computers

## Next Steps

After running the basic example, you can:

1. Modify the circuit in `quantum_hello_world.py` to experiment with different quantum gates
2. Explore Qiskit's documentation: https://qiskit.org/documentation/
3. Try different quantum algorithms (Grover's, Shor's, VQE, etc.)
4. Access IBM's quantum tutorials: https://learning.quantum.ibm.com/

## Resources

- [Qiskit Documentation](https://qiskit.org/documentation/)
- [IBM Quantum Experience](https://quantum.ibm.com/)
- [Qiskit Textbook](https://qiskit.org/textbook/)
- [IBM Quantum Learning](https://learning.quantum.ibm.com/)

## License

See the LICENSE file for details.