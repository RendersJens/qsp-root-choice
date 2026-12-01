"""The QSVT circuit of eq. (4) in Qiskit, with exact gadgets (Appendix A check).

Registers: PUE (low qubits) and data (high qubits), n qubits each. The circuit
applies, in time order,

    e^{i 2 phi_0 |psi><psi|}, U_xor, e^{i 2 phi_1 |0><0|}, U_xor, e^{i 2 phi_2 |psi><psi|}, ...

so that (<0| x I) U_Phi (|psi> x I) = e^{i gamma} diag R(psi). U_xor is a CNOT
from every data qubit to the matching PUE qubit. Needs ``qiskit``.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate


def projector_phase(state: np.ndarray, phase: float) -> UnitaryGate:
    """exp(i 2 phase |state><state|)."""
    state = np.asarray(state, complex)
    unitary = np.eye(len(state), dtype=complex) + (np.exp(2j * phase) - 1) * np.outer(state, state.conj())
    return UnitaryGate(unitary)


def qsvt_circuit(psi: np.ndarray, phases: np.ndarray) -> QuantumCircuit:
    """The circuit U_Phi for the state psi (2^n amplitudes) and phase factors phi_0..phi_d."""
    psi = np.asarray(psi, complex)
    n = int(round(np.log2(len(psi))))
    pue, data = QuantumRegister(n, "pue"), QuantumRegister(n, "data")
    circuit = QuantumCircuit(pue, data)
    zero = np.zeros(len(psi))
    zero[0] = 1
    for k, phase in enumerate(phases):
        if k:
            for j in range(n):
                circuit.cx(data[j], pue[j])
        circuit.append(projector_phase(zero if k % 2 else psi, phase), list(pue))
    return circuit
