"""Divide-and-conquer phase decomposition (Haah, Quantum 3, 190 (2019)).

Layer stripping (``phases.peel``) removes one phase at a time and can lose all
accuracy on ill-conditioned root choices. Haah's decomposition instead splits
the element in two halves of half the degree, by solving one linear system,
and recurses; it stays accurate on many root choices where stripping from
either end fails. This is a port of ``pyqsp.decomposition.angseq`` (pyqsp
0.2.0), with the same arithmetic, so that both validate the same root choices.

Elements are written as g(w) = I(w) + X(w) iX with real Laurent polynomials
I = P and X = Q of one parity, in the variable w = z of the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import toeplitz


@dataclass(frozen=True)
class Laurent:
    """sum_k coefs[k] w^(dmin + 2k)."""

    coefs: np.ndarray
    dmin: int

    @property
    def dmax(self) -> int:
        return 2 * len(self.coefs) + self.dmin - 2

    @property
    def degree(self) -> int:
        return max(-self.dmin, self.dmax)

    def __invert__(self) -> Laurent:   # f(w) -> f(1/w)
        return Laurent(self.coefs[::-1], -self.dmax)

    def __neg__(self) -> Laurent:
        return Laurent(-1 * self.coefs, self.dmin)

    def __mul__(self, other: Laurent) -> Laurent:
        return Laurent(np.convolve(self.coefs, other.coefs), self.dmin + other.dmin)

    def __add__(self, other: Laurent) -> Laurent:
        dmin, dmax = min(self.dmin, other.dmin), max(self.dmax, other.dmax)
        return Laurent(self.aligned(dmin, dmax) + other.aligned(dmin, dmax), dmin)

    def __sub__(self, other: Laurent) -> Laurent:
        return self + (-other)

    def aligned(self, dmin: int, dmax: int) -> np.ndarray:
        """Coefficients of w^dmin, ..., w^dmax (zero padded)."""
        return np.hstack((np.zeros((self.dmin - dmin) // 2), np.array(self.coefs),
                          np.zeros((dmax - self.dmax) // 2)))

    def truncate(self, dmin: int, dmax: int) -> Laurent:
        """Only the powers dmin..dmax."""
        low, high = min(dmin, self.dmin), max(dmax, self.dmax)
        return Laurent(self.aligned(low, high + 2)[(dmin - low) // 2:(dmax - high) // 2 - 1], dmin)

    def at(self, angle: float) -> complex:
        """f(e^{i angle})."""
        powers = np.arange(self.dmin, self.dmax + 1, 2)
        return self.coefs.dot(np.exp(1j * np.outer(powers, angle)))[0]


@dataclass(frozen=True)
class Element:
    """g = I + X iX, with (iX)^2 = -1 and X w X = 1/w."""

    i: Laurent
    x: Laurent

    @property
    def degree(self) -> int:
        return max(self.i.degree, self.x.degree)

    def __invert__(self) -> Element:   # the inverse of a unitary element
        return Element(~self.i, -self.x)

    def __mul__(self, other: Element) -> Element:
        return Element(self.i * other.i - self.x * ~other.x, self.i * other.x + self.x * ~other.i)

    def truncate(self, dmin: int, dmax: int) -> Element:
        return Element(self.i.truncate(dmin, dmax), self.x.truncate(dmin, dmax))

    def outer_angles(self) -> list[float]:
        """[a, b] for a degree-1 element e^{a iX} w e^{b iX}: g(1) = e^{(a+b) iX},
        g(i) = e^{(a-b) iX} iZ."""
        total = np.angle(self.i.at(0) + 1j * self.x.at(0))
        difference = np.angle(self.i.at(np.pi / 2) - 1j * self.x.at(np.pi / 2)) - np.pi / 2
        return [(total + difference) / 2, (total - difference) / 2]


def _split(g: Element, left_degree: int) -> tuple[Element, Element]:
    """g = l r with deg l = left_degree.

    The coefficients of the inverse of l solve a linear system: l^-1 g has
    degree deg g - left_degree, and l(1) = identity fixes the remaining freedom.
    """
    degree = g.degree
    coefficients_i = g.i.aligned(-degree, degree)
    coefficients_x = g.x.aligned(-degree, degree)

    def toeplitz_block(vector):
        return toeplitz(np.hstack((vector, [0] * left_degree)), [0] * (left_degree + 1))

    product = np.vstack((np.hstack((toeplitz_block(coefficients_i), toeplitz_block(-coefficients_x[::-1]))),
                         np.hstack((toeplitz_block(coefficients_x), toeplitz_block(coefficients_i[::-1])))))
    ones, zeros = np.ones(left_degree + 1), np.zeros(left_degree + 1)
    system = np.vstack((np.hstack((ones, zeros)), np.hstack((zeros, ones)),
                        product[:left_degree, :], product[degree + 1:degree + 2 * left_degree + 1, :],
                        product[-left_degree:, :]))
    rhs = np.zeros(system.shape[0])
    rhs[0] = 1
    solution = np.linalg.lstsq(system, rhs, rcond=-1)[0]
    inverse_left = Element(Laurent(solution[:left_degree + 1], -left_degree),
                           Laurent(solution[-left_degree - 1:], -left_degree))
    right = (inverse_left * g).truncate(-degree + left_degree, degree - left_degree)
    return ~inverse_left, right


def phases(g: Element) -> list[float]:
    """W_x phases theta_0..theta_d of g = e^{i theta_0 X} w e^{i theta_1 X} ... w e^{i theta_d X}."""
    if g.degree == 1:
        return g.outer_angles()
    left, right = _split(g, g.degree // 2)
    a, b = phases(left), phases(right)
    return a[:-1] + [a[-1] + b[0]] + b[1:]


def divide_and_conquer(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Phases of the element with Laurent components (P, Q) = (f, g) at z^-d..z^d."""
    degree = len(f) - 1
    return np.asarray(phases(Element(Laurent(np.asarray(f), -degree), Laurent(np.asarray(g), -degree))), float)
