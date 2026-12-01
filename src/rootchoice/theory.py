"""Quantities of Theorem 1 and its proof.

For a root choice with complementary polynomial Q, let c_d be the leading
Chebyshev coefficient of p and q_d the coefficient of z^d in Q. The proof
shows

    prod_{0<j<d} |sin phi_j| = |c_d| cosh t,    t = ln(2 |q_d| / |c_d|),

and, by Jensen's formula, |t| <= ln(2 M / |c_d|) with equality exactly for
the canonical root choice and its mirror. M is the Mahler measure of Q: the
geometric mean of sqrt(1 - p^2) under the Chebyshev measure.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial import chebyshev

from .spectral import Target


def edge_t(target: Target, choice: tuple[int, ...]) -> float:
    """t = ln(2 |q_d| / |c_d|), from Q = Q(1) prod (u - r)/(1 - r) over the chosen roots."""
    log_q_d = math.log(target.scale) - sum(
        math.log(abs(1 - r)) for group, c in zip(target.groups, choice) for r in group.roots(c))
    return log_q_d - math.log(abs(target.coefficients[-1]) / 2)


def mahler_measure(coefficients: np.ndarray, points: int = 20000) -> float:
    """exp of the mean of ln sqrt(1 - p(cos theta)^2) over theta in (0, pi), midpoint rule."""
    theta = (np.arange(points) + 0.5) * np.pi / points
    p = chebyshev.chebval(np.cos(theta), coefficients)
    return float(np.exp(np.mean(0.5 * np.log1p(-p ** 2))))


def log_sine_product(phases: np.ndarray) -> float:
    """ln prod_{0<j<d} |sin phi_j|."""
    return float(np.sum(np.log(np.abs(np.sin(np.asarray(phases)[1:-1])))))


def edge_identity_defect(target: Target, choice: tuple[int, ...], phases: np.ndarray) -> float:
    """|ln prod |sin phi_j| - ln(|c_d| cosh t)|: zero for exact phase factors."""
    t = edge_t(target, choice)
    return abs(log_sine_product(phases) - math.log(abs(target.coefficients[-1]) * math.cosh(t)))


def proxy(phases: np.ndarray) -> float:
    """S: the geometric mean of the charged sines |sin phi_j|, j even, 0 < j < d."""
    charged = np.asarray(phases)[2:-1:2]
    return float(np.exp(np.mean(np.log(np.abs(np.sin(charged))))))
