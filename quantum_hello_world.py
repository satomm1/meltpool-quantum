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
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as RealSampler, EstimatorV2 as RealEstimator
from qiskit_ibm_runtime.fake_provider import FakeTorino
from qiskit_ibm_runtime.options import TwirlingOptions, SamplerOptions
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as Estimator, SamplerV2 as Sampler

from matplotlib import pyplot as plt

import random
from collections import Counter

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

def create_2qubit_circuit():
    """
    Creates a simple 2-qubit quantum circuit where pauli observables are not 0.
    Returns:
    """
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rx(0.3, 0)
    qc.ry(0.5, 1)
    qc.cx(1, 0)
    return qc

def run_estimator_on_simulator(circuit):
    """
    Run the quantum circuit on a local simulator.
    
    Args:
        circuit: The quantum circuit to run
    
    Returns:
        dict: Measurement results
    """
    print("Running on local simulator using Estimator...")
    
    # Use the local simulator backend
    run_options = {}
    backend_options = {"method": "matrix_product_state"}
    estimator = Estimator(options={
        "run_options": run_options,
        "backend_options": backend_options
    })
    observables = []
    for qubit in range(2):
        obs_x = SparsePauliOp.from_sparse_list([("X", [qubit], 1)], num_qubits=2)
        obs_y = SparsePauliOp.from_sparse_list([("Y", [qubit], 1)], num_qubits=2)
        obs_z = SparsePauliOp.from_sparse_list([("Z", [qubit], 1)], num_qubits=2)
        observables.extend([obs_x, obs_y, obs_z])
    # Run the circuit using Estimator
    result = estimator.run([(circuit, observables, [])]).result()

    values = result[0].data.evs
    print("values:", values)

    errors = result[0].data.stds
    print("errors:", errors)

    # # plotting graph
    # plt.plot(observables_labels, values, "-o")
    # plt.xlabel("Observables")
    # plt.ylabel("Values")
    # plt.show()

    return values

def run_sampler_on_simulator(circuit):
    """
    Run the quantum circuit on a local simulator using Sampler.

    Args:
        circuit: The quantum circuit to run

    Returns:
        counts: Measurement results
    """
    print("Running on local simulator using SamplerV2...")
    num_shots = 4096

    run_options = {}
    backend_options = {}
    sampler = Sampler(default_shots=num_shots,
                      options={
                        "run_options": run_options,
                        "backend_options": backend_options
                        }
                      )

    # ---- Z basis (no change) ----
    z_circuit = circuit.copy()
    z_circuit.measure_all()
    job = sampler.run([z_circuit])
    z_result = job.result()

    # ---- X basis ----
    x_circuit = circuit.copy()
    x_circuit.h([0, 1])  # Apply Hadamard to both qubits
    x_circuit.measure_all()
    job = sampler.run([x_circuit])
    x_result = job.result()

    # ---- Y basis ----
    y_circuit = circuit.copy()
    y_circuit.sdg([0, 1])  # Apply S-dagger to both qubits
    y_circuit.h([0, 1])    # Apply Hadamard to both qubits
    y_circuit.measure_all()
    job = sampler.run([y_circuit])
    y_result = job.result()

    x_counts = x_result[0].data.meas.get_counts()
    y_counts = y_result[0].data.meas.get_counts()
    z_counts = z_result[0].data.meas.get_counts()

    # Get random subset of counts to estimate expectation values
    subset_size = 2048

    # Get a random subset of counts for X basis (i.e. as if we had only run that many shots)
    x_subset_counts = create_subset_counts(x_counts, subset_size)
    y_subset_counts = create_subset_counts(y_counts, subset_size)
    z_subset_counts = create_subset_counts(z_counts, subset_size)

    # Now we can compute expectation values from counts
    observables_labels = ["XI", "YI", "ZI", "IX", "IY", "IZ"]
    observables = [SparsePauliOp(label) for label in observables_labels]
    results = []
    for i, observable in enumerate(observables):
        if observable.paulis[0].to_label().find('X') != -1:
            counts = x_subset_counts
        elif observable.paulis[0].to_label().find('Y') != -1:
            counts = y_subset_counts
        elif observable.paulis[0].to_label().find('Z') != -1:
            counts = z_subset_counts
        else:
            counts = {}

        if counts:
            ev = compute_expectation_value(counts, observable)
            results.append(ev)
            print(f"Expectation value for {observable.paulis[0].to_label()}: {ev}")
        else:
            results.append(0)
            print(f"No counts for {observable.paulis[0].to_label()}, setting expectation value to 0.")

    return results

def run_sampler_on_ibm_quantum_fake(circuit, max_time="2m", num_shots=4096):
    """
    Run the quantum circuit on a fake IBM quantum computer for testing.
    Ensures the code works without needing real quantum hardware.

    Args:
        circuit: The quantum circuit to run
    Returns:
        counts: Measurement results
    """
    print("Running on fake IBM Quantum backend (FakeTorino)...")

    # Use the fake backend
    backend = FakeTorino()
    print(f"Using backend: {backend.name}")

    twirling_options = TwirlingOptions(enable_gates=True)
    sampler_options = SamplerOptions(default_shots = num_shots)  # twirling=twirling_options  (optional)

    sampler = RealSampler(mode=backend, options=sampler_options)
    print("Sampler backend:", sampler.backend())
    print("Sampler options:", sampler.options)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)

    # ---- Z basis (no change) ----
    z_circuit = circuit.copy()
    z_circuit.measure_all()
    z_isa_circuit = pm.run(z_circuit)

    # ---- X basis ----
    x_circuit = circuit.copy()
    x_circuit.h([0, 1])  # Apply Hadamard to both qubits
    x_circuit.measure_all()
    x_isa_circuit = pm.run(x_circuit)

    # ---- Y basis ----
    y_circuit = circuit.copy()
    y_circuit.sdg([0, 1])  # Apply S-dagger to both qubits
    y_circuit.h([0, 1])  # Apply Hadamard to both qubits
    y_circuit.measure_all()
    y_isa_circuit = pm.run(y_circuit)

    # Try Merging jobs together
    job = sampler.run([z_isa_circuit, x_isa_circuit, y_isa_circuit])
    result = job.result()
    z_result = result[0]
    x_result = result[1]
    y_result = result[2]

    x_counts = x_result.data.meas.get_counts()
    y_counts = y_result.data.meas.get_counts()
    z_counts = z_result.data.meas.get_counts()

    subset_size = 2048
    # Get a random subset of counts for X basis (i.e. as if we had only run that many shots)
    x_subset_counts = create_subset_counts(x_counts, subset_size)
    y_subset_counts = create_subset_counts(y_counts, subset_size)
    z_subset_counts = create_subset_counts(z_counts, subset_size)

    # Now we can compute expectation values from counts
    observables_labels = ["XI", "YI", "ZI", "IX", "IY", "IZ"]
    observables = [SparsePauliOp(label) for label in observables_labels]
    results = []
    for i, observable in enumerate(observables):
        if observable.paulis[0].to_label().find('X') != -1:
            counts = x_subset_counts
        elif observable.paulis[0].to_label().find('Y') != -1:
            counts = y_subset_counts
        elif observable.paulis[0].to_label().find('Z') != -1:
            counts = z_subset_counts
        else:
            counts = {}

        if counts:
            ev = compute_expectation_value(counts, observable)
            results.append(ev)
            print(f"Expectation value for {observable.paulis[0].to_label()}: {ev}")
        else:
            results.append(0)
            print(f"No counts for {observable.paulis[0].to_label()}, setting expectation value to 0.")

    return results

def run_on_ibm_quantum(circuit, backend_name="ibm_torino", num_shots=4096):
    """
    Run the quantum circuit on an IBM quantum computer.
    
    Args:
        circuit: The quantum circuit to run
        backend_name: Name of the IBM backend to use (optional)
                     If None, uses the least busy available backend
    
    Returns:
        dict: Measurement results
    """
    print("Running on IBM Quantum backend...")
    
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

    twirling_options = TwirlingOptions(enable_gates=True)
    sampler_options = SamplerOptions(default_shots=num_shots, twirling=twirling_options)

    sampler = RealSampler(mode=backend, options=sampler_options)
    print("Sampler backend:", sampler.backend())
    print("Sampler options:", sampler.options)
    
    # Transpile the circuit for the backend
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)

    # ---- Z basis (no change) ----
    z_circuit = circuit.copy()
    z_circuit.measure_all()
    z_isa_circuit = pm.run(z_circuit)

    z_isa_circuit.draw(output='mpl', fold=150).show()

    # ---- X basis ----
    x_circuit = circuit.copy()
    x_circuit.h([0, 1])  # Apply Hadamard to both qubits
    x_circuit.measure_all()
    x_isa_circuit = pm.run(x_circuit)

    # ---- Y basis ----
    y_circuit = circuit.copy()
    y_circuit.sdg([0, 1])  # Apply S-dagger to both qubits
    y_circuit.h([0, 1])  # Apply Hadamard to both qubits
    y_circuit.measure_all()
    y_isa_circuit = pm.run(y_circuit)

    # job = sampler.run([z_isa_circuit, x_isa_circuit, y_isa_circuit])
    print("Job ID:", job.job_id())
    result = job.result()
    z_result = result[0]
    x_result = result[1]
    y_result = result[2]

    # Get the counts from the results
    x_counts = x_result.data.meas.get_counts()
    y_counts = y_result.data.meas.get_counts()
    z_counts = z_result.data.meas.get_counts()

    subset_size = 2048
    # Get a random subset of counts for X basis (i.e. as if we had only run that many shots)
    x_subset_counts = create_subset_counts(x_counts, subset_size)
    y_subset_counts = create_subset_counts(y_counts, subset_size)
    z_subset_counts = create_subset_counts(z_counts, subset_size)

    # Now we can compute expectation values from counts
    observables_labels = ["XI", "YI", "ZI", "IX", "IY", "IZ"]
    observables = [SparsePauliOp(label) for label in observables_labels]
    results = []
    for i, observable in enumerate(observables):
        if observable.paulis[0].to_label().find('X') != -1:
            counts = x_subset_counts
        elif observable.paulis[0].to_label().find('Y') != -1:
            counts = y_subset_counts
        elif observable.paulis[0].to_label().find('Z') != -1:
            counts = z_subset_counts
        else:
            counts = {}

        if counts:
            ev = compute_expectation_value(counts, observable)
            results.append(ev)
            print(f"Expectation value for {observable.paulis[0].to_label()}: {ev}")
        else:
            results.append(0)
            print(f"No counts for {observable.paulis[0].to_label()}, setting expectation value to 0.")

    return results

def create_subset_counts(original_counts, subset_size) -> dict:
    """
    Create a subsampled counts dictionary from the original counts.

    Args:
        original_counts: Original measurement counts as a dictionary
        subset_size: Number of shots to subsample
    Returns:
        dict: Subsampled counts dictionary
    """
    total_shots = sum(original_counts.values())
    if subset_size > total_shots:
        raise ValueError("Subsample size cannot be larger than the total number of original shots.")

    # Step 1: Unroll the original counts into a full list of outcomes
    full_shot_list = []
    for bitstring, num_occurrences in original_counts.items():
        full_shot_list.extend([bitstring] * num_occurrences)

    # Step 2: Randomly sample from the full list without replacement
    subsample_list = random.sample(full_shot_list, subset_size)

    # Step 3: Count the outcomes in the new subsample to create a new counts dict
    subsample_counts = Counter(subsample_list)

    return dict(subsample_counts)

def compute_expectation_value(counts, observable):
    """
    Compute the expectation value of a given observable from measurement counts.

    Args:
        counts: Measurement results as a dictionary
        observable: SparsePauliOp representing the observable
    Returns:
        float: Expectation value of the observable (0 to 1)
    """
    total_shots = sum(counts.values())
    expectation_value = 0.0

    for bitstring, count in counts.items():
        # Convert bitstring to +1/-1 eigenvalue
        eigenvalue = 1
        for qubit_index, pauli in enumerate(observable.paulis[0].to_label()):
            if pauli != 'I':  # Only consider non-identity Paulis
                if bitstring[len(bitstring) - 1 - qubit_index] == '1':
                    eigenvalue *= -1  # Flip sign for '1' measurement
        expectation_value += eigenvalue * (count / total_shots)

    return expectation_value


def main():
    """Main function to demonstrate quantum circuit execution."""
    print("=" * 60)
    print("Qiskit Basic Example - Bell State Circuit")
    print("=" * 60)
    
    # Create the quantum circuit
    circuit = create_2qubit_circuit()
    
    # Print the circuit
    print("\nQuantum Circuit:")
    print(circuit)
    circuit.draw('mpl').show()
    
    # Run on simulator using both Estimator and Sampler
    print("\n" + "=" * 60)
    estimator_results = run_estimator_on_simulator(circuit)

    print("\n" + "=" * 60)
    sampler_results = run_sampler_on_simulator(circuit)

    # Now let's verify the results are the same
    print("\nVerifying that Estimator and Sampler results are consistent...")
    # Print in decimal form for easier comparison (up to 6 decimal places)
    print("Estimator results  |  Sampler results  |  Abs. Difference")
    print("-" * 50)
    for est, samp in zip(estimator_results, sampler_results):
        print(f"{est:.6f}     {" " if est > 0 else ""}     |  {samp:.6f} {" " if samp > 0 else ""} |  {abs(est - samp):.6f}")

    # Run on fake IBM quantum backend
    print("\n" + "=" * 60)
    fake_ibm_results = run_sampler_on_ibm_quantum_fake(circuit)

    # Now let's verify the results are the same
    print("\nVerifying that Estimator and Fake Sampler results are consistent...")
    # Print in decimal form for easier comparison (up to 6 decimal places)
    print("Estimator results  |  Fake Sampler results  |  Abs. Difference")
    print("-" * 50)
    for est, samp in zip(estimator_results, fake_ibm_results):
        print(
            f"{est:.6f}     {" " if est > 0 else ""}     |  {samp:.6f} {" " if samp > 0 else ""} |  {abs(est - samp):.6f}")

    # Uncomment the following lines to run on a real IBM quantum computer
    # Make sure you have saved your IBM Quantum account token first!
    
    # print("\n" + "=" * 60)
    # ibm_results = run_on_ibm_quantum(circuit)


if __name__ == "__main__":
    main()
