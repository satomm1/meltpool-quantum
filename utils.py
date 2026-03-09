import torch
import torch.nn as nn

from qiskit.quantum_info import SparsePauliOp

import numpy as np
from functools import lru_cache

PP_TO_USE_10 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use
PP_TO_USE_7 = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'ED']  # Process parameters to use
dt = 0.00001  # Time step between each point in seconds, i.e., 10 microseconds

def save_model(model: nn.Module, path: str):
    torch.save(model.state_dict(), path)
    print(f"Model {model.__class__.__name__} saved to {path}")

def load_model(model: nn.Module, path: str):
    try:
        map_location = None if torch.cuda.is_available() else torch.device("cpu")
        model.load_state_dict(torch.load(path, map_location=map_location))
    except Exception as e:
        print("\033[91mError loading model:", e)
        print("Model will be initialized randomly.\033[0m")
        return
    print(f"Model {model.__class__.__name__} loaded from {path}")

def compute_all_pp(data):
    """
    Compute all relevant process parameters and the triggered indices

    Args:
        data:  a pd dataframe containing the XYPT data

    Returns:
        data:  a pd dataframe containing the computed process parameters
        triggered_indices:  a list of indices where the laser is triggered
    """
    # Compute the position change
    data['dX'] = data['X'].diff().fillna(0)
    data['dY'] = data['Y'].diff().fillna(0)

    # Compute the velocity components and magnitude at each time step
    data['VX'] = data['dX'] / dt
    data['VY'] = data['dY'] / dt
    data['V'] = np.sqrt(data['VX'] ** 2 + data['VY'] ** 2)

    # Compute the acceleration at each time step
    data['AX'] = data['VX'].diff().fillna(0) / dt
    data['AX'] = data['AX'].clip(lower=-1E6, upper=1E6)  # Clip AX values to [-1E6, 1E6]
    data['AY'] = data['VY'].diff().fillna(0) / dt
    data['AY'] = data['AY'].clip(lower=-1E6, upper=1E6)  # Clip AY values to [-1E6, 1E6]
    data['A'] = np.sqrt(data['AX'] ** 2 + data['AY'] ** 2)
    data['A'] = data['A'].clip(upper=1.5E6)  # Clip A values to [0, 1.5E6]

    # Compute the energy density at each time step (P/V)
    data['ED'] = data['P'] / data['V'].replace(0, np.nan)  # Avoid division by zero
    data['ED'] = data['ED'].fillna(0)  # Replace NaN values with 0
    # Clip ED values to [0, 0.65]
    data['ED'] = data['ED'].clip(upper=0.65)

    # Get the index of the triggered row for this image number
    triggered_indices = data.index[data['T'] > 0].tolist()

    return data, triggered_indices

def get_number_of_qubits(num_pps: int, is_isotropic: bool):
    if is_isotropic:
        print("Using isotropic encoding.")
        num_qubits = num_pps + 1
    else:
        print("Using anisotropic encoding.")
        num_qubits = np.ceil(num_pps / 3) + 1
    print("Number of qubits:", num_qubits)

    return int(num_qubits)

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
                if bitstring[qubit_index] == '1':
                    eigenvalue *= -1  # Flip sign for '1' measurement
        expectation_value += eigenvalue * (count / total_shots)

    return expectation_value


def compute_expectation_value_np(counts, observable):
    """
    Compute the expectation value of a given observable from measurement counts.

    Args:
        counts: Measurement results as a numpy array where index corresponds to bitstring and value is count
        observable: A SparsePauliOp representing the observable

    Returns:
        float: Expectation value of the observable (-1 to 1)
    """
    counts = np.asarray(counts, dtype=np.float64)
    total_shots = np.sum(counts)
    if total_shots == 0:
        return 0.0

    label = observable.paulis[0].to_label()
    mask = 0
    for qubit_index, pauli in enumerate(label):
        if pauli != 'I':
            mask |= (1 << qubit_index)

    eigenvalues = _get_eigenvalues_for_mask(counts.size, mask)
    return float(np.dot(eigenvalues, counts) / total_shots)


@lru_cache(maxsize=512)
def _get_eigenvalues_for_mask(num_states: int, mask: int):
    if mask == 0:
        return np.ones(num_states, dtype=np.float64)

    bitstrings = np.arange(num_states, dtype=np.uint64)
    masked = bitstrings & np.uint64(mask)

    if hasattr(np, "bit_count"):
        parity = np.bit_count(masked) & 1
    else:
        bytes_view = masked.view(np.uint8).reshape(masked.size, -1)
        parity = np.unpackbits(bytes_view, axis=1).sum(axis=1) & 1

    return 1.0 - 2.0 * parity


@lru_cache(maxsize=64)
def _get_observable_precompute(labels, num_states: int):
    num_observables = len(labels)
    masks = np.zeros(num_observables, dtype=np.uint64)
    bases = np.empty(num_observables, dtype=np.int8)

    for i, label in enumerate(labels):
        mask = 0
        non_identity_paulis = set()
        for qubit_index, pauli in enumerate(label):
            if pauli != 'I':
                mask |= (1 << qubit_index)
                non_identity_paulis.add(pauli)
        masks[i] = np.uint64(mask)

        if len(non_identity_paulis) != 1:
            raise ValueError("Each observable must use exactly one non-identity Pauli basis.")

        basis_pauli = next(iter(non_identity_paulis))
        if basis_pauli == 'X':
            bases[i] = 0
        elif basis_pauli == 'Y':
            bases[i] = 1
        elif basis_pauli == 'Z':
            bases[i] = 2
        else:
            raise ValueError("Observable must contain X, Y, or Z Pauli operators.")

    idx_x = np.where(bases == 0)[0]
    idx_y = np.where(bases == 1)[0]
    idx_z = np.where(bases == 2)[0]

    def build_eigenvalues(masks_subset):
        if masks_subset.size == 0:
            return None
        return np.column_stack([
            _get_eigenvalues_for_mask(num_states, int(mask))
            for mask in masks_subset
        ])

    eigen_x = build_eigenvalues(masks[idx_x])
    eigen_y = build_eigenvalues(masks[idx_y])
    eigen_z = build_eigenvalues(masks[idx_z])
    return idx_x, idx_y, idx_z, eigen_x, eigen_y, eigen_z


def _sample_counts_without_replacement(counts: np.ndarray, num_shots: int,
                                       rng: np.random.Generator):
    total_counts = int(np.sum(counts))
    if total_counts == 0:
        return np.zeros_like(counts)
    if num_shots > total_counts:
        raise ValueError(
            f"Cannot sample {num_shots} shots without replacement from only {total_counts} available shots."
        )
    if num_shots == total_counts:
        return counts.astype(np.int64, copy=True)

    # Robust path for older NumPy/SciPy stacks:
    # sample only over nonzero categories using sequential hypergeometric draws.
    # This avoids edge cases in older multivariate_hypergeom implementations.
    counts_i64 = counts.astype(np.int64, copy=False)
    nonzero_idx = np.flatnonzero(counts_i64)

    sampled = np.zeros_like(counts_i64, dtype=np.int64)
    if nonzero_idx.size == 1:
        sampled[nonzero_idx[0]] = int(num_shots)
        return sampled

    nz_counts = counts_i64[nonzero_idx]
    remaining_total = int(nz_counts.sum())
    remaining_draws = int(num_shots)

    # Sequentially allocate draws; final category gets remainder exactly.
    for i in range(nz_counts.size - 1):
        ngood = int(nz_counts[i])
        nbad = int(remaining_total - ngood)
        draw_i = int(rng.hypergeometric(ngood, nbad, remaining_draws))
        sampled[nonzero_idx[i]] = draw_i
        remaining_total -= ngood
        remaining_draws -= draw_i

    sampled[nonzero_idx[-1]] = remaining_draws
    return sampled


def compute_all_expectation_values(measurement_counts, observables, num_shots, rng=None):
    """
    Compute the expectation values for a list of observables.

    Args:
        measurement_counts: Measurement results as (t, 3, 2^num_qubits) array of counts for x/y/z
                            measurements
        observables: List of SparsePauliOp representing the observables
        num_shots: Number of shots to sample from counts (without replacement)
        rng: Optional numpy random Generator for reproducible sampling
    Returns:
        the expectation values for each observable as an array of floats: shape (t, num_observables)
    """
    if num_shots <= 0:
        raise ValueError("num_shots must be > 0.")
    if rng is None:
        rng = np.random.default_rng()

    num_times = measurement_counts.shape[0]
    num_observables = len(observables)
    evs = np.zeros((num_times, num_observables), dtype=np.float64)

    labels = tuple(observable.paulis[0].to_label() for observable in observables)
    idx_x, idx_y, idx_z, eigen_x, eigen_y, eigen_z = _get_observable_precompute(
        labels, measurement_counts.shape[2]
    )

    for t in range(num_times):
        x_counts = measurement_counts[t][0]
        y_counts = measurement_counts[t][1]
        z_counts = measurement_counts[t][2]

        x_sum = np.sum(x_counts)
        y_sum = np.sum(y_counts)
        z_sum = np.sum(z_counts)

        x_counts_sampled = (
            _sample_counts_without_replacement(x_counts, num_shots, rng)
        )
        y_counts_sampled = (
            _sample_counts_without_replacement(y_counts, num_shots, rng)
        )
        z_counts_sampled = (
            _sample_counts_without_replacement(z_counts, num_shots, rng)
        )

        if idx_x.size:
            evs[t, idx_x] = (eigen_x.T @ x_counts_sampled) / num_shots if x_sum else 0.0
        if idx_y.size:
            evs[t, idx_y] = (eigen_y.T @ y_counts_sampled) / num_shots if y_sum else 0.0
        if idx_z.size:
            evs[t, idx_z] = (eigen_z.T @ z_counts_sampled) / num_shots if z_sum else 0.0

    return evs


def get_observables(num_qubits: int):
    """
    Generates the list of observables (Pauli Operators) for each qubit. Order of observables is
    X1, Y1, Z1, X2, Y2, Z2, ..., Xn, Yn, Zn for n qubits.
    Returns:
        observables: A list of SparsePauliOp objects representing the Pauli X, Y, Z operators
                    for each qubit.
    """
    observables = []

    for qubit in range(num_qubits):
        # Compute the local Pauli X/Y/Z for each qubit
        obs_x = SparsePauliOp.from_sparse_list([("X", [qubit], 1)], num_qubits=num_qubits)
        obs_y = SparsePauliOp.from_sparse_list([("Y", [qubit], 1)], num_qubits=num_qubits)
        obs_z = SparsePauliOp.from_sparse_list([("Z", [qubit], 1)], num_qubits=num_qubits)
        observables.extend([obs_x, obs_y, obs_z])

    return observables
