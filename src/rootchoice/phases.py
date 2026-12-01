"""Phase factors of a root choice, and their validation.

Conventions
-----------
Layer stripping returns QSP phases theta_0..theta_d in the W_x convention,

    U(x) = e^{i theta_0 Z} prod_{j=1}^{d} W(x) e^{i theta_j Z},
    W(x) = [[x, i sqrt(1-x^2)], [i sqrt(1-x^2), x]],

with <0|U(x)|0> = R(x) and Re R = p (the complex response of the paper).
The circuit of the paper (eq. 4) uses reflections instead of W(x); its phase
factors are

    phi_j = theta_j - pi/2 (0 < j < d),   phi_0 = theta_0 - pi/4,   phi_d = theta_d - pi/4,

reduced to [-pi/2, pi/2) because phi and phi + pi give the same gadget. The
first factor phi_0 acts on the input and is moved into phi_d (so phi_0 = 0).
The summed phase is C = sum over even j of |phi_j| (eq. 6).

Validation
----------
Every phase sequence is checked to ``TOLERANCE`` = 1e-7: the complementarity
P^# P + Q^# Q = 1, the full Laurent element rebuilt from the phases, and the
real part of the implemented polynomial (on a grid, and through its Chebyshev
coefficients). The palindrome theta_j = theta_{d-j} is checked to 1e-5.

Methods
-------
The fast mode strips layers in double precision, from either end. The
thorough mode, if both fail, also tries Haah's divide-and-conquer
decomposition, and then repeats both with Q and the stripping in extended
precision. Table 2 enumerates whole catalogues in the fast mode; Table 1 and
Figure 2 use the thorough mode.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.fft import dct

from .decomposition import divide_and_conquer
from .spectral import Target, product_with_reverse

TOLERANCE = 1e-7
PALINDROME_TOLERANCE = 1e-5


def wrap(phases):
    """Representatives in [-pi/2, pi/2): phi and phi + pi give the same gadget."""
    return (np.asarray(phases, float) + np.pi / 2) % np.pi - np.pi / 2


def offsets(degree: int) -> np.ndarray:
    """theta - phi: pi/2 for interior phases, pi/4 at both ends."""
    shift = np.full(degree + 1, np.pi / 2)
    shift[[0, -1]] = np.pi / 4
    return shift


def summed_phase(phases) -> float:
    """C = sum_{j even} |phi_j|: the phase factors that consume copies (eq. 6)."""
    return float(np.sum(np.abs(wrap(np.asarray(phases, float)[::2]))))


def qsp_matrix_element(x, theta) -> np.ndarray:
    """<0|U(x)|0> for W_x phases theta, at every point of x."""
    points = np.clip(np.atleast_1d(x).astype(float), -1, 1)
    s = 1j * np.sqrt(np.maximum(0.0, 1.0 - points * points))
    first = np.full(len(points), np.exp(1j * theta[0]), dtype=complex)   # first row of U
    second = np.zeros(len(points), dtype=complex)
    for angle in theta[1:]:
        rotation = np.exp(1j * angle)
        first, second = ((first * points + second * s) * rotation,
                         (first * s + second * points) / rotation)
    return first


def peel(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Layer stripping: QSP phases of the element with Laurent components (P, Q).

    Each step reads one phase from the leading coefficients, theta_k =
    atan2(q_top, p_top), and removes that layer, which lowers the degree by
    one (Haah, Quantum 3, 190 (2019)).
    """
    ff, gg = np.asarray(f, float), np.asarray(g, float)
    theta = np.zeros(len(gg))
    for k in range(len(gg) - 1, 0, -1):
        if ff[-1] == 0 and gg[-1] == 0:
            raise ArithmeticError("singular layer")
        theta[k] = math.atan2(gg[-1], ff[-1])
        c, s = math.cos(theta[k]), math.sin(theta[k])
        ff, gg = c * ff[1:] + s * gg[1:], c * gg[:-1] - s * ff[:-1]
    theta[0] = math.atan2(gg[0], ff[0])
    return theta


def peel_reversed(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Layer stripping from the other end: reversing Q's coefficients reverses
    the phase sequence. Stripping is often well conditioned in one direction only."""
    return peel(f, np.asarray(g)[::-1])[::-1].copy()


def peel_extended(f: np.ndarray, g, ctx) -> np.ndarray:
    """``peel`` in the extended precision of the mpmath context ``ctx``."""
    ff = [ctx.mpf(float(x)) for x in f]
    gg = list(g)
    theta = [ctx.mpf(0)] * len(gg)
    for k in range(len(gg) - 1, 0, -1):
        if ff[-1] == 0 and gg[-1] == 0:
            raise ArithmeticError("singular layer")
        angle = ctx.atan2(gg[-1], ff[-1])
        c, s = ctx.cos(angle), ctx.sin(angle)
        theta[k] = angle
        ff, gg = ([c * ff[i + 1] + s * gg[i + 1] for i in range(k)],
                  [-s * ff[i] + c * gg[i] for i in range(k)])
    if ff[0] == 0 and gg[0] == 0:
        raise ArithmeticError("singular final layer")
    theta[0] = ctx.atan2(gg[0], ff[0])
    return np.array([float(x) for x in theta])


def unpeel(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Laurent components (P, Q) of a phase sequence: the inverse of ``peel``."""
    ff, gg = np.array([math.cos(theta[0])]), np.array([math.sin(theta[0])])
    for angle in theta[1:]:
        c, s = math.cos(angle), math.sin(angle)
        up, down = np.concatenate(([0.0], ff)), np.concatenate((gg, [0.0]))
        ff, gg = c * up - s * down, s * up + c * down
    return ff, gg


def palindrome_defect(theta: np.ndarray) -> float:
    """Distance (mod pi) from theta_j = theta_{d-j} inside and theta_d = theta_0 + pi/2."""
    interior = theta[1:-1]
    return float(max(np.max(np.abs(wrap(interior - interior[::-1])), initial=0),
                     abs(wrap(np.array([theta[-1] - theta[0] - np.pi / 2]))[0])))


def chebyshev_from_samples(values: np.ndarray) -> np.ndarray:
    """Chebyshev coefficients from samples at cos(pi (k + 1/2) / N)."""
    coefficients = dct(values, type=2) / len(values)
    coefficients[0] /= 2
    return coefficients


@dataclass(frozen=True)
class PhaseFactors:
    """Validated phase factors of one root choice."""

    choice: tuple[int, ...]
    phases: np.ndarray        # phi_0 .. phi_d of the circuit, phi_0 = 0
    sign: int                 # +1: Re R = p; -1: Re R = -p (an overall sign, free)
    error: float              # max reconstruction error of p
    extended_precision: bool  # whether double precision failed

    @property
    def summed_phase(self) -> float:
        return float(np.sum(np.abs(self.phases[::2])))


def phase_factors(target: Target, choice: tuple[int, ...], thorough: bool = True,
                  tolerance: float = TOLERANCE) -> PhaseFactors | None:
    """Phase factors of a root choice, or None if they fail validation.

    Layer stripping in double precision from either end is tried first. In the
    thorough mode the divide-and-conquer decomposition follows, and then both
    again with Q computed in extended precision (8 digits per degree).
    """
    choice = tuple(choice)
    key = (choice, thorough)
    if key not in target._cache:
        found = _attempt(target, choice, False, thorough, tolerance)
        if found is None and thorough:
            found = _attempt(target, choice, True, thorough, tolerance)
        target._cache[key] = found
    return target._cache[key]


ERRORS = (ArithmeticError, ValueError, ZeroDivisionError, OverflowError, np.linalg.LinAlgError)


def _attempt(target: Target, choice, extended: bool, thorough: bool,
             tolerance: float) -> PhaseFactors | None:
    f, degree = target.f, target.degree
    try:
        if extended:
            g, g_precise, ctx = target.complement_extended(choice)
            strippers = [lambda: divide_and_conquer(f, g), lambda: peel_extended(f, g_precise, ctx)]
        else:
            g = target.complement(choice)
            strippers = [lambda: peel(f, g), lambda: peel_reversed(f, g)]
            if thorough:
                strippers.append(lambda: divide_and_conquer(f, g))
    except ERRORS:
        return None
    residual = product_with_reverse(f) + product_with_reverse(g)
    residual[degree] -= 1.0
    if not np.max(np.abs(residual)) <= tolerance:   # P^# P + Q^# Q = 1
        return None
    grid = np.linspace(-1, 1, max(257, min(16 * degree + 1, 2049)))
    values = Chebyshev(target.coefficients)(grid)
    nodes = np.cos(np.pi * (np.arange(2 * degree + 3) + .5) / (2 * degree + 3))
    for strip in strippers:
        try:
            theta = strip()
        except ERRORS:
            continue
        if theta.shape != (degree + 1,) or not np.all(np.isfinite(theta)):
            continue
        # The whole Laurent element must be reproduced, not only Re R: an
        # ill-conditioned strip can drift into a different root choice.
        rebuilt_f, rebuilt_g = unpeel(theta)
        if not max(np.max(np.abs(rebuilt_f - f)), np.max(np.abs(rebuilt_g - g))) <= tolerance:
            continue
        if palindrome_defect(theta) > max(PALINDROME_TOLERANCE, tolerance):
            continue
        # Move phi_0 into phi_d: the first gadget only adds a global phase.
        theta = theta.copy()
        transfer = -wrap(theta - offsets(degree))[0]
        theta[0] += transfer
        theta[-1] -= transfer
        phases = wrap(theta - offsets(degree))
        response = qsp_matrix_element(grid, phases + offsets(degree))
        errors = [float(np.max(np.abs(response.real - s * values))) for s in (1, -1)]
        sign = 1 if errors[0] <= errors[1] else -1
        sampled = qsp_matrix_element(nodes, phases + offsets(degree)).real
        rebuilt = chebyshev_from_samples(sampled)
        coefficient_error = float(max(np.max(np.abs(rebuilt[:degree + 1] - sign * target.coefficients)),
                                      np.max(np.abs(rebuilt[degree + 1:]), initial=0)))
        error = max(min(errors), coefficient_error)
        if np.isfinite(error) and error <= tolerance:
            return PhaseFactors(choice, phases, sign, error, extended)
    return None
