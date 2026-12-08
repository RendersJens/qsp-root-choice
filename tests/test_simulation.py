"""The density-matrix simulation of the protocol: DME closed form, real-part extraction,
and agreement with the Qiskit circuit of eq. (4)."""
import numpy as np
import pytest
from numpy.polynomial import chebyshev

from rootchoice.phases import offsets, qsp_matrix_element
from rootchoice.search import alternation, evaluate
from rootchoice.simulation import (circuit_phase, controlled_dme_phase, copies_needed, postselect,
                                   proportional_copies, simulate, trace_distance)
from rootchoice.spectral import Target
from rootchoice.targets import target


def random_state(rng, n):
    state = rng.normal(size=n) + 1j * rng.normal(size=n)
    return state / np.linalg.norm(state)


def explicit_controlled_dme(rho, psi, phase, copies, data):
    """n controlled partial swaps exp(-i t_c SWAP) between the PUE and fresh copies of psi,
    t_c = -+2 phase / n, each copy traced out afterwards. Order: control, PUE, data, copy."""
    n = len(psi)
    swap = np.zeros((n * n, n * n))
    for i in range(n):
        for j in range(n):
            swap[j * n + i, i * n + j] = 1
    eye_data = np.eye(data)
    # SWAP acts on (PUE, copy); reorder to (PUE, data, copy).
    swap_full = np.einsum("ijkl,bd->ibjkdl", swap.reshape(n, n, n, n), eye_data).reshape(n * data * n, -1)
    blocks = []
    for sign in (1, -1):
        t = -2 * sign * phase / copies
        blocks.append(np.cos(t) * np.eye(n * data * n) - 1j * np.sin(t) * swap_full)
    unitary = np.block([[blocks[0], np.zeros_like(blocks[0])], [np.zeros_like(blocks[0]), blocks[1]]])
    copy = np.outer(psi, psi.conj())
    for _ in range(copies):
        joint = unitary @ np.kron(rho, copy) @ unitary.conj().T
        rho = np.einsum("iaja->ij", joint.reshape(2 * n * data, n, 2 * n * data, n))
    return rho


@pytest.mark.parametrize("copies", [1, 3, 4, 9])
def test_dme_closed_form_matches_explicit_partial_swaps(copies):
    rng = np.random.default_rng(copies)
    n, data = 2, 2
    psi = random_state(rng, n)
    state = random_state(rng, 2 * n * data)
    rho = np.outer(state, state.conj())
    closed = controlled_dme_phase(rho, psi, 0.37, copies, data)
    assert np.allclose(closed, explicit_controlled_dme(rho, psi, 0.37, copies, data), atol=1e-12)


def test_exact_protocol_outputs_the_target_polynomial():
    """Post-selected output, unnormalized: p(psi_j) p(psi_k) / N for a uniform data register."""
    coefficients = target("threshold", 9)
    t = Target.from_chebyshev(coefficients)
    phases = evaluate(t, alternation(t)).phases
    rng = np.random.default_rng(3)
    psi = rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    data = np.ones(8) / np.sqrt(8)
    exact = simulate(psi, phases, data, None)
    output, probability = postselect(exact, circuit_phase(psi, phases), 8)
    p = chebyshev.chebval(psi, coefficients) * data
    assert np.allclose(probability * output, np.outer(p, p), atol=1e-10)


def test_error_falls_with_more_copies():
    t = Target.from_chebyshev(target("inverse", 9))
    phases = evaluate(t, alternation(t)).phases
    rng = np.random.default_rng(4)
    psi = rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    data = np.ones(8) / np.sqrt(8)
    exact = simulate(psi, phases, data, None)
    errors = [trace_distance(simulate(psi, phases, data, proportional_copies(phases, total)), exact)
              for total in (64, 256, 1024)]
    assert errors[0] > errors[1] > errors[2]


def test_copies_needed_meets_the_output_criterion():
    """At the returned total the post-selected output is within epsilon of the exact output."""
    t = Target.from_chebyshev(target("inverse", 9))
    phases = evaluate(t, alternation(t)).phases
    rng = np.random.default_rng(5)
    psi = rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    data = np.ones(8) / np.sqrt(8)
    found = copies_needed(psi, phases, data, 1e-3)
    gamma = circuit_phase(psi, phases)
    exact_output = postselect(simulate(psi, phases, data, None), gamma, 8)[0]

    def output_error(total):
        rho = simulate(psi, phases, data, proportional_copies(phases, int(round(total))))
        return trace_distance(postselect(rho, gamma, 8)[0], exact_output)

    assert output_error(1.05 * found["output"]) < 1e-3 < output_error(0.95 * found["output"])


def test_qiskit_circuit_implements_the_phase_factors():
    """(<0| x I) U_Phi (|psi> x I) = e^{i gamma} diag R(psi), and the simulator agrees."""
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator
    from rootchoice.circuit import qsvt_circuit

    t = Target.from_chebyshev(target("inverse", 9))
    phases = evaluate(t, alternation(t)).phases
    rng = np.random.default_rng(1)
    psi = rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    unitary = Operator(qsvt_circuit(psi, phases)).data
    n = len(psi)
    # Qiskit order: the PUE register is the low qubits, data the high ones.
    block = np.array([[sum(unitary[o * n, i * n + a] * psi[a] for a in range(n)) for i in range(n)]
                      for o in range(n)])
    response = qsp_matrix_element(psi, phases + offsets(t.degree))
    gamma = np.angle(np.vdot(response, np.diag(block)))
    assert np.allclose(block, np.diag(np.exp(1j * gamma) * response), atol=1e-12)
    data = rng.normal(size=4)
    data /= np.linalg.norm(data)
    rho = simulate(psi, phases, data, None).reshape(2, n, n, 2, n, n)
    output = block @ data
    assert np.allclose(rho[0, 0, :, 0, 0, :], np.outer(output, output.conj()) / 2, atol=1e-12)
