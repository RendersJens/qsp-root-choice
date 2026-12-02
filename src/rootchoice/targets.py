"""Target polynomials (Appendix A of the paper).

A target is a real polynomial p of definite parity, given by its Chebyshev
coefficients c_0, ..., c_d and scaled so that max |p| = 0.9 on [-1, 1].

* A family with a sharpness parameter (threshold steepness beta, amplification
  factor a, time tau, condition number kappa, ...) uses the largest parameter
  for which the degree-d Chebyshev interpolant of the function is accurate to
  1e-6.
* A fixed function (arcsin x, |x|) is interpolated at degree d directly, and
  the power x^d is converted to the Chebyshev basis exactly.

The six odd families are the targets of Table 2 and Figures 1 and 2. The four
even families and the random targets only appear in the solver comparison of
Table 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from numpy.polynomial import Chebyshev, chebyshev
from scipy.special import erf

AMPLITUDE = 0.9   # max |p| on [-1, 1]
ACCURACY = 1e-6   # interpolation accuracy that fixes the sharpness parameter


@dataclass(frozen=True)
class Family:
    parity: int                                      # 1 odd, 0 even
    description: str
    factory: Callable[[float], Callable] | None = None  # parameter -> function
    function: Callable | None = None                 # fixed function
    power: bool = False                              # the monomial x^d


def _smooth_abs(u, sharpness):
    """A smooth |u| with corner width ~1/sharpness."""
    return u * erf(sharpness * u) + np.exp(-(sharpness * u) ** 2) / (sharpness * math.sqrt(math.pi))


def _amplification(a):
    """a x near zero, smoothly clipped at +-1 (corner sharpness 4)."""
    return lambda x: 0.5 * (_smooth_abs(a * x + 1, 4.0) - _smooth_abs(a * x - 1, 4.0))


def _inverse(kappa):
    """(1 - exp(-(kappa x)^2)) / (kappa x): 1/(kappa x) for |x| >> 1/kappa, odd and smooth at 0."""
    return lambda x: np.where(np.abs(x) < 1e-12, 0.0,
                              (1 - np.exp(-(kappa * x) ** 2)) / (kappa * np.where(x == 0, 1, x)))


FAMILIES = {
    # odd targets (Tables 1 and 2, Figures 1 and 2)
    "threshold": Family(1, "threshold erf(beta x)", factory=lambda beta: (lambda x: erf(beta * x))),
    "amplification": Family(1, "linear amplification", factory=_amplification),
    "sin": Family(1, "sin(tau x)", factory=lambda tau: (lambda x: np.sin(tau * x))),
    "inverse": Family(1, "1/(kappa x)", factory=_inverse),
    "arcsin": Family(1, "arcsin x", function=np.arcsin),
    "power": Family(1, "x^d", power=True),
    # even targets (Table 1 only)
    "cos": Family(0, "cos(tau x)", factory=lambda tau: (lambda x: np.cos(tau * x))),
    "gaussian": Family(0, "exp(-(beta x)^2)", factory=lambda b: (lambda x: np.exp(-(b * x) ** 2))),
    "window": Family(0, "window |x| < 1/2",
                     factory=lambda k: (lambda x: erf(k * (x + 0.5)) - erf(k * (x - 0.5)))),
    "abs": Family(0, "|x|", function=np.abs),
}
ODD_FAMILIES = tuple(name for name, family in FAMILIES.items() if family.parity == 1)
RANDOM_KINDS = ("white", "decay")


def sup_norm(coefficients: np.ndarray) -> float:
    """max |p| on [-1, 1], from the endpoints and the real critical points."""
    polynomial = Chebyshev(coefficients)
    critical = polynomial.deriv().roots() if len(coefficients) > 1 else np.array([])
    critical = critical[np.abs(critical.imag) < 1e-9].real
    points = np.r_[-1.0, 1.0, critical[(critical > -1) & (critical < 1)]]
    return float(np.max(np.abs(polynomial(points))))


def interpolation_error(function, degree: int) -> float:
    """Bound on the degree-d interpolation error: the tail of a longer expansion."""
    coefficients = chebyshev.chebinterpolate(function, 2 * degree + 101)
    return float(np.sum(np.abs(coefficients[degree + 1:])))


def sharpest_parameter(factory, degree: int, accuracy: float = ACCURACY) -> float:
    """Largest parameter whose degree-d interpolant meets ``accuracy`` (geometric bisection)."""
    low, high = 0.05, 4.0 * degree
    for _ in range(60):
        middle = math.sqrt(low * high)
        if interpolation_error(factory(middle), degree) <= accuracy:
            low = middle
        else:
            high = middle
    return low


def target(family: str, degree: int) -> np.ndarray:
    """Chebyshev coefficients of the degree-d target of ``family``."""
    return target_with_parameter(family, degree)[0]


def target_with_parameter(family: str, degree: int) -> tuple[np.ndarray, float | None]:
    """Chebyshev coefficients and the sharpness parameter (None for fixed functions)."""
    spec = FAMILIES[family]
    if degree % 2 != spec.parity:
        raise ValueError(f"{family} needs degree parity {spec.parity}")
    parameter = None
    if spec.factory is not None:
        parameter = sharpest_parameter(spec.factory, degree)
        coefficients = chebyshev.chebinterpolate(spec.factory(parameter), degree)
    elif spec.power:
        coefficients = chebyshev.poly2cheb(np.r_[np.zeros(degree), 1.0])
    else:
        coefficients = chebyshev.chebinterpolate(spec.function, degree)
    coefficients = np.array(coefficients, float)
    coefficients[1 - spec.parity::2] = 0.0   # exact parity
    return coefficients * AMPLITUDE / sup_norm(coefficients), parameter


def random_target(degree: int, seed: int, kind: str = "white") -> np.ndarray:
    """Random real target of definite parity (Table 1).

    ``white``: independent normal Chebyshev coefficients; ``decay``: the same
    divided by 1 + k. The leading coefficient keeps at least a tenth of the
    largest magnitude, so the degree is definite.
    """
    rng = np.random.default_rng([degree, seed, RANDOM_KINDS.index(kind)])
    indices = np.arange(degree % 2, degree + 1, 2)
    weights = rng.normal(size=len(indices))
    if kind == "decay":
        weights /= 1.0 + indices
    weights[-1] = np.copysign(max(abs(weights[-1]), 0.1 * np.max(np.abs(weights))), weights[-1])
    coefficients = np.zeros(degree + 1)
    coefficients[indices] = weights
    return coefficients * AMPLITUDE / sup_norm(coefficients)
