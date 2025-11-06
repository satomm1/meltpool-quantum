"""
Basic Qiskit Example for IBM Quantum Computer
==============================================

This script demonstrates how to create a simple quantum circuit and run it
on IBM's quantum computers using Qiskit.

Before running this script:
1. Install dependencies: pip install -r requirements.txt
2. Set up your IBM Quantum account at https://quantum.ibm.com/
3. Get your API token from your IBM Quantum account
4. Save your token using: QiskitRuntimeService.save_account(token='YOUR_TOKEN')
"""

from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import Estimator
from matplotlib import pyplot as plt


def create_bell_state_circuit():
    """
    Create a simple Bell state (entangled state) quantum circuit.
    
    This circuit creates a maximally entangled state between two qubits,
    demonstrating quantum entanglement.
    
    Returns:
        QuantumCircuit: A quantum circuit that creates a Bell state
    """
    # Create a quantum circuit with 2 qubits and 2 classical bits
    qc = QuantumCircuit(2, 2)
    
    # Apply Hadamard gate to the first qubit
    qc.h(0)
    
    # Apply CNOT gate (controlled-NOT) with qubit 0 as control and qubit 1 as target
    qc.cx(0, 1)
    
    return qc


def run_on_simulator(circuit):
    """
    Run the quantum circuit on a local simulator.
    
    Args:
        circuit: The quantum circuit to run
    
    Returns:
        dict: Measurement results
    """
    print("Running on local simulator...")
    
    # Use the local simulator backend
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    backend = FakeManilaV2()
    estimator = Estimator(backend)
    
    # Transpile the circuit for the backend
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pm.run(circuit)

    observables_labels = ["IZ", "IX", "ZI", "XI", "ZZ", "XX"]
    observables = [SparsePauliOp(label) for label in observables_labels]
    mapped_observables = [
        observable.apply_layout(isa_circuit.layout) for observable in observables
    ]

    # Run the circuit using Estimator
    job = estimator.run([(isa_circuit, mapped_observables)])
    result = job.result()

    values = result[0].data.evs
    print("values:", values)

    errors = result[0].data.stds
    print("errors:", errors)

    # plotting graph
    plt.plot(observables_labels, values, "-o")
    plt.xlabel("Observables")
    plt.ylabel("Values")
    plt.show()

    # # Get the counts from the first (and only) pub result
    # counts = result[0].data.c.get_counts()
    
    # print(f"Results: {counts}")
    # return counts


def run_on_ibm_quantum(circuit, backend_name=None):
    """
    Run the quantum circuit on an IBM quantum computer.
    
    Args:
        circuit: The quantum circuit to run
        backend_name: Name of the IBM backend to use (optional)
                     If None, uses the least busy available backend
    
    Returns:
        dict: Measurement results
    """
    print("Connecting to IBM Quantum...")
    
    # Initialize the IBM Quantum service
    # Note: You need to save your account first using:
    # QiskitRuntimeService.save_account(token='YOUR_TOKEN')
    service = QiskitRuntimeService()
    
    # Get the backend
    if backend_name:
        backend = service.backend(backend_name)
    else:
        # Get the least busy backend
        backend = service.least_busy(operational=True, simulator=False)
    
    print(f"Using backend: {backend.name}")
    
    # Transpile the circuit for the backend
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pm.run(circuit)
    
    # Run the circuit using Sampler
    sampler = Sampler(backend)
    job = sampler.run([isa_circuit], shots=1000)
    
    print(f"Job ID: {job.job_id()}")
    print("Waiting for job to complete...")
    
    result = job.result()

    # Get the counts from the first (and only) pub result
    counts = result[0].data.meas.get_counts()
    
    print(f"Results: {counts}")
    return counts


def main():
    """Main function to demonstrate quantum circuit execution."""
    print("=" * 60)
    print("Qiskit Basic Example - Bell State Circuit")
    print("=" * 60)
    
    # Create the quantum circuit
    circuit = create_bell_state_circuit()
    
    # Print the circuit
    print("\nQuantum Circuit:")
    print(circuit)
    circuit.draw('mpl').show()
    
    # Run on simulator
    print("\n" + "=" * 60)
    simulator_results = run_on_simulator(circuit)
    
    # Uncomment the following lines to run on a real IBM quantum computer
    # Make sure you have saved your IBM Quantum account token first!
    
    # print("\n" + "=" * 60)
    # ibm_results = run_on_ibm_quantum(circuit)
    
    print("\n" + "=" * 60)
    print("Expected results: Approximately 50% '00' and 50% '11'")
    print("This demonstrates quantum entanglement!")
    print("=" * 60)


if __name__ == "__main__":
    main()
