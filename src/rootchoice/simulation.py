"""Density-matrix simulation of the complete protocol with finite copies (Figure 2).

Registers: control c (2) x PUE (N) x data (N), with N = 8 (3 qubits).

* The PUE is U_xor |a>|b> = |a xor b>|b>, so (<0| x I) U_xor (|psi> x I) = diag(psi).
* Real-part extraction: the control starts in |+>; branch c = 0 runs the phase
  factors Phi and branch c = 1 runs -Phi. A final exp(-i gamma Z_c), with
  gamma the known global phase of the circuit, and post-selection of c on |+>
  and of the PUE on |0> leave Re R(diag psi) = p(diag psi) on the data.
* Odd-indexed gadgets exp(+-i 2 phi |0><0|) are applied exactly.
* Even-indexed gadgets exp(+-i 2 phi |psi><psi|) use density matrix
  exponentiation: n controlled partial swaps exp(-i theta_c SWAP) with fresh
  copies of |psi>, theta_c = -+2 phi / n, each copy discarded afterwards.
  ``controlled_dme_phase`` applies the exact closed form of n such steps.
* Copies are split over the gadgets in proportion to |phi_j| (Section 2).
* ``copies_needed`` measures the error of the post-selected output on the data
  register, the state that the protocol delivers.
"""
from __future__ import annotations

import math

import numpy as np

from .phases import offsets, qsp_matrix_element

EPSILON = 1e-3          # target trace distance of the post-selected output
MAX_COPIES = 1 << 50


def _blocks(block: np.ndarray, state: np.ndarray, data: int):
    """The parts PP, PQ, QP, QQ of an operator on PUE x data, P = |state><state| on the PUE."""
    a = len(state)
    r = block.reshape(a, data, a, data)
    projector = np.outer(state, state.conj())
    left = np.einsum("ij,jbkd->ibkd", projector, r)
    right = np.einsum("abkd,kl->abld", r, projector)
    both = np.einsum("ij,jbkd,kl->ibld", projector, r, projector)
    pp, pq, qp = both, left - both, right - both
    return pp, pq, qp, r - pp - pq - qp, projector


def _swap_in(qq: np.ndarray, projector: np.ndarray) -> np.ndarray:
    """|state><state| x Tr_PUE(QQ): what a full swap with a fresh copy leaves behind."""
    return np.einsum("ik,bd->ibkd", projector, np.einsum("abad->bd", qq))


def controlled_dme_phase(rho: np.ndarray, state: np.ndarray, phase: float,
                         copies: int | None, data: int) -> np.ndarray:
    """Apply exp(i 2 phase Z_c x |state><state|) to the PUE register of rho.

    ``copies=None`` applies the exact unitary; otherwise ``copies`` controlled
    partial swaps with fresh copies of ``state``, in closed form. One swap maps
    PP -> lambda PP + mu swap_in(QQ), PQ -> cos(t_b) e^{-i t_a} PQ,
    QP -> cos(t_a) e^{i t_b} QP and QQ -> cos(t_a) cos(t_b) QQ, where t_a, t_b
    are the swap angles of the two control branches.
    """
    n = len(state)
    r = rho.reshape(2, n * data, 2, n * data)
    out = np.empty(r.shape, complex)
    signs = (1, -1)
    for a in range(2):
        for b in range(2):
            pp, pq, qp, qq, projector = _blocks(r[a, :, b, :], state, data)
            angle_a, angle_b = 2 * signs[a] * phase, 2 * signs[b] * phase
            if copies is None or phase == 0:
                block = (np.exp(1j * (angle_a - angle_b)) * pp + np.exp(1j * angle_a) * pq
                         + np.exp(-1j * angle_b) * qp + qq)
            else:
                ta, tb = -angle_a / copies, -angle_b / copies
                ca, sa, cb, sb = np.cos(ta), np.sin(ta), np.cos(tb), np.sin(tb)
                lam_n = np.exp(-1j * copies * (ta - tb))
                if copies >= 4:
                    # |t| <= pi/4 so cos t > 0; log1p avoids cancellation in
                    # 1 - cos^2 when the swap angle is tiny.
                    log_ca, log_cb = 0.5 * np.log1p(-sa * sa), 0.5 * np.log1p(-sb * sb)
                    ca_n, cb_n = np.exp(copies * log_ca), np.exp(copies * log_cb)
                    kappa_n = np.exp(copies * (log_ca + log_cb))
                    if a == b:
                        feed = -np.expm1(copies * (log_ca + log_cb))   # 1 - cos^(2n)
                    else:
                        feed = sa * sb * (lam_n - kappa_n) / (np.exp(-1j * (ta - tb)) - ca * cb)
                else:
                    ca_n, cb_n, kappa_n = ca ** copies, cb ** copies, (ca * cb) ** copies
                    lam, kappa = np.exp(-1j * (ta - tb)), ca * cb
                    feed = (sa * sb * copies * lam ** (copies - 1) if abs(lam - kappa) < 1e-14
                            else sa * sb * (lam_n - kappa_n) / (lam - kappa))
                block = (lam_n * pp + feed * _swap_in(qq, projector)
                         + cb_n * np.exp(-1j * copies * ta) * pq
                         + ca_n * np.exp(1j * copies * tb) * qp
                         + kappa_n * qq)
            out[a, :, b, :] = block.reshape(n * data, n * data)
    return out.reshape(rho.shape)


def _xor(rho: np.ndarray, n: int) -> np.ndarray:
    """Conjugate rho by U_xor on (PUE, data), for both control branches."""
    permutation = np.array([c * n * n + (p ^ d) * n + d
                            for c in range(2) for p in range(n) for d in range(n)])
    return rho[np.ix_(permutation, permutation)]


def simulate(psi: np.ndarray, phases: np.ndarray, data_state: np.ndarray,
             copies: np.ndarray | None) -> np.ndarray:
    """Final control x PUE x data state of the real-part QSVT circuit (eq. 4).

    ``phases`` are the phase factors phi_0..phi_d (phi_0 = 0); ``copies`` has
    one entry per even-indexed factor, or None for the exact circuit. A zero
    entry omits a gadget whose phase is zero.
    """
    psi, phases, data_state = (np.asarray(v) for v in (psi, phases, data_state))
    n = len(psi)
    plus = np.ones(2) / np.sqrt(2)
    initial = np.kron(plus, np.kron(psi, data_state)).astype(complex)
    rho = np.outer(initial, initial.conj())
    zero = np.zeros(n)
    zero[0] = 1
    allocation = None if copies is None else np.asarray(copies, int)
    for k, phase in enumerate(phases):
        if k:
            rho = _xor(rho, n)
        if k % 2:
            rho = controlled_dme_phase(rho, zero, float(phase), None, n)
        else:
            count = None if allocation is None else int(allocation[k // 2])
            if count == 0:
                if abs(phase) > 1e-15:
                    raise ValueError("a nonzero phase needs at least one copy")
                continue
            rho = controlled_dme_phase(rho, psi, float(phase), count, n)
    return rho


def circuit_phase(psi: np.ndarray, phases: np.ndarray) -> float:
    """gamma with <0|U_Phi|psi> = e^{i gamma} diag R(psi) on the c = 0 branch.

    A density matrix only shows the relative phase of the two branches:
    rho[c=0, PUE 0, j; c=1, PUE 0, k] ~ e^{2 i gamma} R(psi_j) R(psi_k).
    """
    n = len(psi)
    exact = simulate(psi, phases, np.ones(n) / np.sqrt(n), None)
    coherence = exact.reshape(2, n, n, 2, n, n)[0, 0, :, 1, 0, :]
    response = qsp_matrix_element(np.asarray(psi, float), np.asarray(phases) + offsets(len(phases) - 1))
    reference = np.outer(response, response)
    return float(np.angle(np.vdot(reference.ravel(), coherence.ravel())) / 2)


def postselect(rho: np.ndarray, gamma: float, n: int) -> tuple[np.ndarray, float]:
    """Apply exp(-i gamma Z_c), post-select c on |+> and the PUE on |0>.

    Returns the normalized data state and the success probability.
    """
    r = rho.reshape(2, n, n, 2, n, n)
    phase = np.exp(-1j * gamma * np.array([1, -1]))
    weights = np.outer(phase, phase.conj()) / 2
    data = np.einsum("ab,adbe->de", weights, r[:, 0, :, :, 0, :])
    probability = float(np.real(np.trace(data)))
    return data / probability, probability


def proportional_copies(phases: np.ndarray, total: int) -> np.ndarray:
    """Copies per even-indexed factor, proportional to |phi_j|; zero factors get none.

    Each nonzero factor gets one copy, the rest is split by largest remainder.
    """
    charged = np.abs(np.asarray(phases, float)[::2])
    active = charged > 1e-15
    counts = np.zeros(len(charged), int)
    if not np.any(active):
        return counts
    if total < int(np.sum(active)):
        raise ValueError("fewer copies than nonzero phase factors")
    counts[active] = 1
    remaining = total - int(np.sum(active))
    quota = remaining * charged / np.sum(charged)
    extra = np.floor(quota).astype(int)
    counts += extra
    fraction = np.where(active, quota - extra, -np.inf)
    for j in np.argsort(-fraction)[: remaining - int(extra.sum())]:
        counts[j] += 1
    return counts


def trace_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.sum(np.linalg.svd(np.asarray(a) - np.asarray(b), compute_uv=False)))


def copies_needed(psi: np.ndarray, phases: np.ndarray, data_state: np.ndarray,
                  epsilon: float = EPSILON) -> dict:
    """Total copies at which the protocol reaches trace distance ``epsilon``.

    Two criteria, both against the exact circuit:

    * ``"output"``: the post-selected output, the data register after
      post-selection of the control on |+> and the PUE on |0> (``postselect``).
      This is the state the protocol delivers, and the criterion of Figure 2.
    * ``"joint"``: the final state of all registers before post-selection, the
      criterion of the first arXiv version of the paper. Post-selection with
      success probability q can magnify this error by a factor of order 1/q
      (at most 1.5/q) in the output, so it understates the copies when q is small. When q
      is large it can also overstate them, as it counts errors in the branches
      that post-selection discards.

    For each criterion the total is doubled until the error drops below
    ``epsilon`` and then interpolated log-log between the last two totals, or
    None if more than MAX_COPIES would be needed. Also returns the
    post-selected output at the first total that meets the output criterion,
    the log-log slope of the output error at the crossing (about -1 when the
    error is resolved, flatter when round-off dominates), and the success
    probability of the exact circuit.
    """
    n = len(psi)
    exact = simulate(psi, phases, data_state, None)
    gamma = circuit_phase(psi, phases)
    exact_output, success = postselect(exact, gamma, n)
    result = {"output": None, "joint": None, "output_state": None, "output_slope": None,
              "success_probability": success}
    previous: dict[str, tuple[int, float]] = {}
    total = max(8, int(np.sum(np.abs(phases[::2]) > 1e-15)))
    while total <= MAX_COPIES and (result["output"] is None or result["joint"] is None):
        rho = simulate(psi, phases, data_state, proportional_copies(phases, total))
        output = postselect(rho, gamma, n)[0]
        errors = {"output": trace_distance(output, exact_output), "joint": trace_distance(rho, exact)}
        for key, error in errors.items():
            if result[key] is not None or error > epsilon:
                continue
            if key == "output":
                result["output_state"] = output
            if key not in previous:
                result[key] = float(total)
                continue
            (n0, e0), (n1, e1) = previous[key], (total, error)
            slope = math.log(e1 / e0) / math.log(n1 / n0)
            result[key] = float(n0 * math.exp(math.log(epsilon / e0) / slope))
            if key == "output":
                result["output_slope"] = slope
        previous = {key: (total, error) for key, error in errors.items()}
        total *= 2
    return result
