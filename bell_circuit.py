import numpy as np 
from typing import Dict, List, Tuple, Iterable, Any
import os, json, time
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile 
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler 
from qiskit_ibm_runtime.fake_provider import FakeTorino 
from qiskit.quantum_info import Pauli, DensityMatrix, Statevector
from itertools import product
from qiskit_aer import AerSimulator 
from collections import Counter
from functools import reduce
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("IBM_QUANTUM_TOKEN")
USE_REAL_BACKEND = True
SHOTS_PER_CIRCUIT = 4096
# 98364 is an arbitrary number I chose for reproducability
TRANSPILE_SEED = 98364
backend_name = "ibm_fez"
PAULI_BASES = ["Z", "X", "Y"]
DEBUG = False

qubit_0 = 65
qubit_1 = 66

if USE_REAL_BACKEND:
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
    )
    backend = service.backend(backend_name)
    transpilation_backend = backend
    
    # updating qubits to the optimal ibm_fez qubits on 11/19/25 
    qubit_0 = 143
    qubit_1 = 144
else:
    transpilation_backend = FakeTorino()
    backend = AerSimulator.from_backend(transpilation_backend)
    backend_name = transpilation_backend.name

print(f"Transpilation backend: {backend_name}")

# Qiskit only measures in the Z basis, so rotations are needed for the Pauli X and Y bases
def basis_pre_rotation(circ: QuantumCircuit, qubit: int, axis: str) -> None:
    if axis == "X":
        # applies the Hadamard gate
        circ.h(qubit)
    elif axis == "Y":
        # applies the hermitian conjugate of the phase gate, S^dagger, then the Hadamard
        circ.sdg(qubit)
        circ.h(qubit)

_POVM_CACHE: Dict[Tuple[str, str], np.ndarray] = {}

# builds the single-qubit measurement projectors for measuring along the Pauli axes X, Y, and Z
def _one_qubit_projectors(axis: str) -> Tuple[np.ndarray, np.ndarray]:
    if axis == "Z":
        # |z;+/-> = (1/sqrt(2))(|0> +/- |1>)
        # |0><0|
        proj_0 = np.array([[1, 0], [0, 0]], dtype = complex)
        # |1><1|
        proj_1 = np.array([[0, 0], [0, 1]], dtype = complex)
    elif axis == "X":
        # |x;+/-> = (1/sqrt(2))(|z;+> +/- |z;->)
        # |+><+|
        proj_0 = 0.5 * np.array([[1, 1], [1, 1]], dtype = complex)
        # |-><-|
        proj_1 = 0.5 * np.array([[1, -1], [-1, 1]], dtype = complex)
    elif axis == "Y":
        # |y;+/-> = (1/sqrt(2))(|z;+> +/- i|z;->)
        # |i><i|
        proj_0 = 0.5 * np.array([[1, -1j], [1j, 1]], dtype = complex)
        # |-i><-i|
        proj_1 = 0.5 * np.array([[1, 1j], [-1j, 1]], dtype = complex)
    else:
        raise ValueError("the axis must be X, Y, or Z")
    return proj_0, proj_1

# builds a mulitple-qubit measurement operator for a given Pauli basis and a given measurment outcome bitstring
def _tensor_projector(basis: str, bitstring: str) -> np.ndarray:
    key = (basis, bitstring)
    if key in _POVM_CACHE:
        return _POVM_CACHE[key]
    
    single_qubit_projs = [_one_qubit_projectors(ax)[int(bt)] for ax, bt in zip(basis, bitstring)]
    proj = reduce(np.kron, reversed(single_qubit_projs))
    _POVM_CACHE[key] = proj

    return proj

def diluted_mle_algorithm(counts_by_basis: Dict[str, Dict[str, int]], 
                          max_iterations: int = 400, 
                          convergence_tolerance: float = 1e-7,
                          model_probability_floor: float = 1e-12, 
                          renormalize_trace_floor: float | None = None,
                          dilution: float = 1.0, 
                          debug: bool = DEBUG) -> DensityMatrix:
    if renormalize_trace_floor is None:
        renormalize_trace_floor = model_probability_floor

    # calculating hilbert space dimension from passed in number of qubits
    first_basis = next(iter(counts_by_basis))
    n_qubits = len(first_basis)
    dimension = 2 ** n_qubits
    # creates a list of the 2^d possible measurement outcome bitstrings {00, 01, 10, 11}
    outcomes = [''.join(bits) for bits in product('01', repeat = n_qubits)]

    # initializing initial variables
    rho = np.eye(dimension, dtype = complex) / dimension
    projectors: List[np.ndarray] = []
    shot_counts: List[int] = []
    total_shots = 0

    # this loops through every (b, m) pair to create the quantities needed for the iterative algorithm
    # let indices i and j represent qubit 0 and qubit 1
    # joint pauli basis b = b_{ij} = {XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ}
    # joint measurement outcome m = m_{ij} = {00, 01, 10, 11}
    # N = total_shots, f_j = n_shots, and projectors[outcome] = proj^{hat}_j 
    for basis_label, outcome_hist in counts_by_basis.items():
        for outcome in outcomes:
            n_shots = int(outcome_hist.get(outcome, 0))
            if n_shots == 0:
                continue
            projectors.append(_tensor_projector(basis_label, outcome))
            shot_counts.append(n_shots)
            total_shots += n_shots

    if total_shots == 0:
        return DensityMatrix(rho)
    
    # diluted iterative algorithm
    for iteration in range(1, max_iterations + 1):
        model_probabilities = np.array([float(np.real(np.trace(proj @ rho))) for proj in projectors], dtype = float)
        model_probabilities = np.clip(model_probabilities, model_probability_floor, None)

        # creates the state-dependent R operator for use in the iterative step (equation 4)
        R = np.zeros((dimension, dimension), dtype = complex)
        for n_j, p_j, proj in zip(shot_counts, model_probabilities, projectors):
            R = R + (n_j / p_j) * proj
        R = R / total_shots

        # defining the unity operator for the diluted iterative algorithm
        epsilon_ = dilution
        # d x d identity operator (2 x 2 in this case)
        I = np.eye(dimension, dtype = complex)
        # defining the diluted map generator
        G_eps = (I + epsilon_ * R) / (1.0 + epsilon_)
        # applying the non-linear update (equation 9)
        rho_updated_unnorm = G_eps @ rho @ G_eps

        # numerically enforcing hermiticity of G_eps
        rho_updated_unnorm = (rho_updated_unnorm + rho_updated_unnorm.conj().T) / 2

        # normalizing the denisty matrix
        trace_updated = float(np.trace(rho_updated_unnorm).real)

        if trace_updated <= renormalize_trace_floor:
            rho_updated = np.eye(dimension, dtype = complex) / dimension
        else:
            rho_updated = rho_updated_unnorm / trace_updated

        # applying the dilution to the state density matrix
        rho_next = rho_updated

        # checking convergence using the frobenius norm ||rho_(k + 1) - rho-k||
        change = np.linalg.norm(rho_next - rho, ord = 'fro')

        if debug:
            # for the current {f_j}, this calculates the negative of the paper's equation 2
            neg_log_likelihood = -1 * np.sum(np.array(shot_counts) * np.log(model_probabilities))
            print(f"MLE iteration {iteration:3d}: change = {change:3e}, neg log likelihood = {neg_log_likelihood:.3f}")
        
        rho = rho_next
        if change < convergence_tolerance:
            break

    # setting rho equal to its hermitian conjugate
    rho = (rho + rho.conj().T) / 2
    # normalizing the trace so that Tr(rho) = 1
    rho = rho / np.trace(rho)
    # spectral decomposition of rho: rho is hermitian, so this diagonalizes it to find its eigenvalues and eigenvectors
    eigenvals, eigenvects = np.linalg.eigh(rho)
    # positive semi-definite condition: clipping negative values
    eigenvals = np.clip(eigenvals, 0, None)
    # reconstructing the eigenspectrum into a density matrix
    rho = eigenvects @ np.diag(eigenvals) @ eigenvects.conj().T
    # normalizing the trace Tr(rho) again
    rho = rho / np.trace(rho)

    print(f"Performed Diluted MLE Quantum Tomography on the Bell State with N = {total_shots} measurements with qubits {qubit_0}, {qubit_1}")
    return DensityMatrix(rho)

# helper function that separates a bitstring by its classical bit indices for Qiskit's little-endian format
def select_cbits_from_key(bitstring: str, indices: Iterable[int], total_bits: int) -> str:
    s = bitstring.replace(' ', '')
    return ''.join(s[total_bits - 1 - i] for i in indices)

def marginalize_counts_by_indices(counts: Dict[str, int],
                                  system_bit_indices: Iterable[int],
                                  total_classical_bits: int) -> Dict[str, int]:
    result = Counter()
    for key, count in counts.items():
        sys_bits = select_cbits_from_key(key, system_bit_indices, total_classical_bits)
        result[sys_bits] = result[sys_bits] + count
    
    return result

# Bell State Helper Functions
# prepares the bell state |Omega_0> = (1/sqrt(2))(|00> + |11>) from passed in quantum circuit
def prepare_bell_state(circ: QuantumCircuit, qubit0: int = 0, qubit1: int = 1) -> None:
    circ.h(qubit0)
    circ.cx(qubit0, qubit1)

# returns a list of all 9 possible two-qubit Pauli settings: XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ
def two_qubit_pauli_settings() -> List[str]:
    return [''.join(bs) for bs in product(PAULI_BASES, repeat = 2)]

# This function
#   1. prepares the bell state |Omega_0> = (1/sqrt(2))(|00> + |11>)
#   2. applies basis pre-rotation
#   3. measures the qubits and stores the readout into 2 classical bits
#   4. adds results to program's metadata as {"basis": basis_label, "sys_index": [0, 1]}
def build_bell_tomography_circuit(basis_label: str) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2, name = f"bell_{basis_label}")
    prepare_bell_state(qc, 0, 1)
    basis_pre_rotation(qc, 0, basis_label[0])
    basis_pre_rotation(qc, 1, basis_label[1])

    # measuring 
    qc.measure([0, 1], [0, 1])
    qc.metadata = {"basis": basis_label, "sys_index": [0, 1]}

    return qc

# returns a list of tomography circuits for each possible Pauli basis pair
def build_bell_tomography_circuits() -> List[QuantumCircuit]:
    return [build_bell_tomography_circuit(basis) for basis in two_qubit_pauli_settings()]

def run_bell_tomography(backend: Any, initial_layout: List[int], shots: int, optimization_level: int = 3) -> Tuple[List[QuantumCircuit], List[Dict[str, int]]]:
    circuits = build_bell_tomography_circuits()

    transpiled_circuits = transpile(
        circuits,
        backend = backend,
        initial_layout = initial_layout,
        optimization_level = optimization_level,
        seed_transpiler = TRANSPILE_SEED
    )

    if USE_REAL_BACKEND:
        sampler = Sampler(mode = backend)
        job = sampler.run(transpiled_circuits, shots = shots)
        result = job.result()
        counts_per_circuit = [res.join_data().get_counts() for res in result]
    else:
        job = backend.run(transpiled_circuits, shots = shots)
        result = job.result()
        counts_per_circuit = [result.get_counts(i) for i in range(len(transpiled_circuits))]

    return transpiled_circuits, counts_per_circuit

# This function creates a map of each basis label and its 4-valued histogram of measurement outcomes
def counts_grouped_by_basis(transpiled_circuits: List[QuantumCircuit],
                            counts_per_circuit: List[Dict[str, int]]) -> Dict[str, Dict[str, int]]:
    basis_counts: Dict[str, Dict[str, int]] = {}
    for qc, count in zip(transpiled_circuits, counts_per_circuit):
        basis_label = qc.metadata["basis"]
        system_indices = qc.metadata["sys_index"]
        system_counts = marginalize_counts_by_indices(count, system_indices, qc.num_clbits)
        basis_counts[basis_label] = system_counts

    return basis_counts

# returns |Omega> as a Statevector on two qubits
def bell_statevector() -> Statevector:
    vect = np.zeros(4, dtype = complex)
    vect[0] = 1 / np.sqrt(2)
    vect[3] = 1 / np.sqrt(2)

    return Statevector(vect)

# returns the expectation value for measuring denisty matrix rho in a specified two-qubit Pauli basis 
def pauli_expectation_value(rho: DensityMatrix, label: str) -> float:
    pauli_gate = Pauli(label).to_matrix()

    # born probability of a given density matrix rho (equation 1 in Diluted maximum-likelihood algorithm for QT paper)
    exp_value = float(np.real(np.trace(pauli_gate @ rho.data)))

    return exp_value

if __name__ == "__main__":
    initial_layout = [qubit_0, qubit_1]
    
    tomography_circuits, counts_list = run_bell_tomography(
        backend = backend,
        initial_layout = initial_layout,
        shots = SHOTS_PER_CIRCUIT,
        optimization_level = 3
    )

    basis_counts = counts_grouped_by_basis(tomography_circuits, counts_list)
    rho_estimate = diluted_mle_algorithm(basis_counts, debug = DEBUG)

    bell_state = bell_statevector()
    # calculating the fidelity to the true bell state as Fidelity = <Omega|rho|Omega>
    bell_state_fidelity = float((bell_state.data.conj().T @ rho_estimate.data @ bell_state.data).real)

    joint_bases_expectation_values = {
        "XX": pauli_expectation_value(rho_estimate, "XX"),
        "XY": pauli_expectation_value(rho_estimate, "XY"),
        "XZ": pauli_expectation_value(rho_estimate, "XZ"),
        "YX": pauli_expectation_value(rho_estimate, "YX"),
        "YY": pauli_expectation_value(rho_estimate, "YY"),
        "YZ": pauli_expectation_value(rho_estimate, "YZ"),
        "ZX": pauli_expectation_value(rho_estimate, "ZX"),
        "ZY": pauli_expectation_value(rho_estimate, "ZY"),
        "ZZ": pauli_expectation_value(rho_estimate, "ZZ")
    }

    # printing results
    print(f"Calculated Fidelity to Bell State: F = {bell_state_fidelity:.6f}")
    print(f"Fidelity to Joint Pauli Bases:")
    print(f"\t<XX>: F = {joint_bases_expectation_values['XX']:.6f}")
    print(f"\t<XY>: F = {joint_bases_expectation_values['XY']:.6f}")
    print(f"\t<XZ>: F = {joint_bases_expectation_values['XZ']:.6f}")
    print(f"\t<YX>: F = {joint_bases_expectation_values['YX']:.6f}")
    print(f"\t<YY>: F = {joint_bases_expectation_values['YY']:.6f}")
    print(f"\t<YZ>: F = {joint_bases_expectation_values['YZ']:.6f}")
    print(f"\t<ZX>: F = {joint_bases_expectation_values['ZX']:.6f}")
    print(f"\t<ZY>: F = {joint_bases_expectation_values['ZY']:.6f}")
    print(f"\t<ZZ>: F = {joint_bases_expectation_values['ZZ']:.6f}")

    # saving program metadata
    os.makedirs("results", exist_ok = True)
    experimental_results = {
        "backend": backend_name,
        "used_real_backend": USE_REAL_BACKEND,
        "shots_per_circuit": SHOTS_PER_CIRCUIT,
        "layout": {"qubit_0": qubit_0, "qubit_1": qubit_1},
        "bases": sorted(basis_counts.keys()),
        "bell_state_fidelity": bell_state_fidelity,
        "joint_bases_expectation_values": joint_bases_expectation_values,
    }

    file_path = f"results/{backend_name}_bell_state_tomography_{int(time.time())}.json"
    with open(file_path, "w") as file:
        json.dump(experimental_results, file, indent = 2)
    print(f"Saved experimental results to {file_path}")