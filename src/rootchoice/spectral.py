"""Complementary polynomials Q of a target p, one per root choice (Section 3).

Notation
--------
For a real target p of degree d with Chebyshev coefficients c_0, ..., c_d,
the Laurent extension is

    P(z) = p((z + 1/z) / 2) = sum_k c_k (z^k + z^-k) / 2,

which contains only powers of the parity of d. A Laurent polynomial of this
kind is stored as its d + 1 coefficients of z^-d, z^-d+2, ..., z^d. With
u = z^2 these are the coefficients, in increasing order, of the ordinary
polynomial z^d P(z) in u.

A complementary polynomial Q satisfies P^# P + Q^# Q = 1, with
P^#(z) = conj(P(1/conj(z))). It is found by factoring 1 - P^# P, whose roots
(in u) come in reciprocal pairs {r, 1/conj(r)}: Q takes one root of every
pair. Q has real coefficients only if conjugate roots are taken together, so
the choice is made per ``RootGroup`` (a real reciprocal pair, or a conjugate
pair of them). A group that occurs m times offers m + 1 choices: 0..m of its
copies taken inside the unit circle.

A root choice is a tuple with one entry per group, the number of copies taken
inside. ``(0, ..., 0)`` (every root outside) is the canonical root choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import mpmath
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

PAIRING_TOLERANCE = 1e-7


def laurent_coefficients(chebyshev_coefficients: np.ndarray) -> np.ndarray:
    """Coefficients of P(z) at z^-d, z^-d+2, ..., z^d."""
    c = np.asarray(chebyshev_coefficients, float)
    degree = len(c) - 1
    if degree % 2:
        half = c[1::2] / 2
        return np.r_[half[::-1], half]
    half = c[0::2] / 2
    return np.r_[half[-1:0:-1], 2 * half[0], half[1:]]


def product_with_reverse(a: np.ndarray) -> np.ndarray:
    """Coefficients of A A^# for a real Laurent polynomial A (powers -2d..2d)."""
    return np.convolve(a, a[::-1])


def one_minus_product(f: np.ndarray) -> np.ndarray:
    """Coefficients of 1 - P^# P at z^-2d, ..., z^2d."""
    residual = -product_with_reverse(f)
    residual[len(f) - 1] += 1.0
    return residual


@dataclass(frozen=True)
class RootGroup:
    """One orbit of roots of 1 - P^# P under r -> 1/conj(r) and conjugation.

    ``inside`` is one real root or a conjugate pair inside the unit circle and
    ``outside`` their reflections 1/conj(r). ``precise_inside`` keeps roots
    that could only be separated in extended precision.
    """

    inside: tuple[complex, ...]
    outside: tuple[complex, ...]
    multiplicity: int
    precise_inside: tuple[tuple[str, str], ...] | None = None

    @property
    def options(self) -> range:
        return range(self.multiplicity + 1)

    def roots(self, choice: int) -> list[complex]:
        """Roots of Q contributed by this group when ``choice`` copies are inside."""
        return list(self.inside) * choice + list(self.outside) * (self.multiplicity - choice)


def validate_target(coefficients: np.ndarray) -> np.ndarray:
    """Real Chebyshev coefficients of definite parity with max |p| < 1."""
    c = np.asarray(coefficients, float)
    if c.ndim != 1 or not len(c) or not np.all(np.isfinite(c)):
        raise ValueError("Chebyshev coefficients must be a finite one-dimensional array")
    if len(c) > 1 and c[-1] == 0:
        raise ValueError("trailing zero coefficients obscure the degree")
    parity = (len(c) - 1) % 2
    if np.max(np.abs(c[1 - parity::2]), initial=0) > 1e-12:
        raise ValueError("target must have definite parity")
    p = Chebyshev(c)
    critical = p.deriv().roots()
    critical = critical[np.abs(critical.imag) < 1e-8].real
    points = np.r_[-1.0, 1.0, critical[(critical > -1) & (critical < 1)]]
    if np.max(np.abs(p(points))) >= 1 - 1e-12:
        raise ValueError("target must be strictly bounded by one on [-1, 1]")
    return c


def find_root_groups(f: np.ndarray, tolerance: float = PAIRING_TOLERANCE) -> list[RootGroup]:
    """Group the roots of 1 - P^# P (in u = z^2) into reciprocal, conjugate orbits.

    Roots within ``10 * tolerance`` (at least 1e-7) of each other are treated
    as one repeated root, except for a pair that double precision cannot
    separate near u = 0 (see ``_split_cluster_near_zero``).
    """
    degree = len(f) - 1
    roots = Polynomial(one_minus_product(f)).roots()
    if len(roots) != 2 * degree:
        raise ValueError("1 - P^# P lost degree")
    if np.min(np.abs(np.abs(roots) - 1)) <= max(1e-9, tolerance * 0.1):
        raise ValueError("roots too close to the unit circle to classify")
    inside = sorted((r for r in roots if abs(r) < 1), key=lambda r: (r.real, r.imag))
    outside = [r for r in roots if abs(r) > 1]
    if len(inside) != degree or len(outside) != degree:
        raise ValueError("reciprocal roots could not be paired")
    match = max(1e-7, tolerance * 10)
    if not _reciprocal_matching_exists(inside, outside, match):
        raise ValueError("reciprocal root pairing failed")

    groups: list[RootGroup] = []
    used = np.zeros(degree, bool)
    for index, root in enumerate(inside):
        if used[index] or root.imag <= -match:
            continue   # a root in the lower half plane is handled with its conjugate
        real = abs(root.imag) < match
        near = [j for j, r in enumerate(inside) if not used[j] and abs(r - root) < match]
        mirror = [] if real else [j for j, r in enumerate(inside)
                                  if not used[j] and abs(r - root.conjugate()) < match]
        if real or len(mirror) == len(near):
            split = _split_cluster_near_zero(f, [inside[j] for j in near], match)
            if split is not None:
                used[near] = True
                used[mirror] = True
                groups.extend(split)
                continue
        if real:
            representative = complex(np.mean([inside[j].real for j in near]))
            members, inner = near, (representative,)
        else:
            if len(near) != len(mirror):
                raise ValueError("conjugate root multiplicities disagree")
            representative = complex(np.mean([inside[j] for j in near]))
            members, inner = near + mirror, (representative, representative.conjugate())
        used[members] = True
        outer = tuple(1 / r.conjugate() for r in inner)
        groups.append(RootGroup(inner, outer, len(members) // len(inner)))
    if not np.all(used) or sum(len(g.inside) * g.multiplicity for g in groups) != degree:
        raise ValueError("root catalogue is incomplete")
    return groups


def _reciprocal_matching_exists(inside, outside, tolerance) -> bool:
    """Whether every inside root r can be matched to its own 1/conj(r) outside."""
    candidates = []
    for r in inside:
        reflected = 1 / r.conjugate()
        candidates.append(sorted((k for k, s in enumerate(outside)
                                  if abs(s - reflected) <= tolerance * max(1, abs(reflected))),
                                 key=lambda k: abs(outside[k] - reflected)))
    owner = [-1] * len(outside)

    def augment(j, seen):   # augmenting path for bipartite matching
        for k in candidates[j]:
            if k not in seen:
                seen.add(k)
                if owner[k] < 0 or augment(owner[k], seen):
                    owner[k] = j
                    return True
        return False

    return all(augment(j, set()) for j in range(len(inside)))


def _split_cluster_near_zero(f, cluster, match) -> list[RootGroup] | None:
    """Resolve two roots that double precision merges near u = 0.

    With h(u) = z^d P(z) (a polynomial in u = z^2 with palindromic
    coefficients), u^d (1 - P^# P) = u^d - h(u)^2. Near a zero u_0 of h where
    |u_0|^d is negligible it has two roots about sqrt(u_0^d)/h'(u_0) apart, far
    below double precision.
    They are refined by Newton's method in extended precision. Returns None if
    the cluster is not of this kind; it is then treated as a repeated root.
    """
    if len(cluster) != 2:
        return None
    degree = len(f) - 1
    center = complex(np.mean(cluster))
    real_center = abs(center.imag) < match
    if real_center:
        center = complex(center.real)
    if abs(center) ** degree > 1e-25:
        return None
    try:
        return _resolve_cluster(f, center, real_center, match)
    except (ArithmeticError, ValueError, ZeroDivisionError):
        return None


def _resolve_cluster(f, center, real_center, match) -> list[RootGroup]:
    degree = len(f) - 1
    ctx = mpmath.mp.clone()
    ctx.dps = max(100, 48 + 4 * degree)
    h_coefficients = [ctx.mpf(float(x)) for x in f[::-1]]

    def h(u):   # value and derivative by Horner's rule
        value, derivative = h_coefficients[0], ctx.mpc(0)
        for coefficient in h_coefficients[1:]:
            derivative = derivative * u + value
            value = value * u + coefficient
        return value, derivative

    accuracy = ctx.power(10, -min(90, ctx.dps // 2))
    zero = ctx.mpc(center.real, center.imag)
    for _ in range(100):
        value, derivative = h(zero)
        if derivative == 0:
            raise ValueError("cluster could not be isolated")
        step = value / derivative
        zero -= step
        if abs(step) < accuracy:
            break
    else:
        raise ValueError("cluster could not be isolated")
    offset = ctx.sqrt(zero ** degree) / h(zero)[1]
    refined = []
    for seed in (zero - offset, zero + offset):
        u = seed
        for _ in range(100):
            value, derivative = h(u)
            slope = degree * u ** (degree - 1) - 2 * value * derivative
            if slope == 0:
                raise ValueError("cluster could not be isolated")
            step = (u ** degree - value * value) / slope
            u -= step
            if abs(step) < accuracy:
                break
        else:
            raise ValueError("cluster could not be isolated")
        if abs(u) >= 1 or abs(complex(u) - center) > match:
            raise ValueError("cluster root changed classification")
        refined.append(u)
    if abs(refined[0] - refined[1]) <= accuracy:
        raise ValueError("cluster remains unresolved")

    def digits(u):
        return (ctx.nstr(u.real, ctx.dps - 5), ctx.nstr(u.imag, ctx.dps - 5))

    if not real_center:   # two roots in the upper half plane, each with its conjugate
        if min(u.imag for u in refined) <= accuracy * 100:
            raise ValueError("cluster roots left the upper half plane")
        return [RootGroup((complex(u), complex(u).conjugate()),
                          (1 / complex(u).conjugate(), 1 / complex(u)), 1,
                          (digits(u), digits(ctx.conj(u))))
                for u in sorted(refined, key=lambda u: (u.real, u.imag))]
    if max(abs(u.imag) for u in refined) > 1e-30:   # one conjugate pair
        upper = max(refined, key=lambda u: u.imag)
        lower = min(refined, key=lambda u: u.imag)
        if abs(upper - ctx.conj(lower)) > accuracy * 100 or complex(upper).imag <= 0:
            raise ValueError("cluster conjugates disagree")
        u = complex(upper)
        return [RootGroup((u, u.conjugate()), (1 / u.conjugate(), 1 / u), 1,
                          (digits(upper), digits(ctx.conj(upper))))]
    groups = []   # two real roots
    for u in sorted(refined, key=lambda u: u.real):
        if abs(u.imag) > accuracy * 100:
            raise ValueError("cluster real roots became complex")
        x = complex(float(u.real))
        groups.append(RootGroup((x,), (1 / x,), 1, (digits(u),)))
    return groups


def _unit_grid(degree: int) -> np.ndarray:
    """Roots of unity (a power of two, more than 2d) on which Q is sampled."""
    size = 1 << max(1, (2 * degree + 1).bit_length())
    return np.exp(2j * np.pi * np.arange(size) / size)


@dataclass(eq=False)
class Target:
    """A validated target with its root groups.

    Build it with ``Target.from_chebyshev(coefficients)``.
    """

    coefficients: np.ndarray
    f: np.ndarray                     # Laurent coefficients of P
    groups: list[RootGroup]
    scale: float = field(init=False)  # Q(1) = sqrt(1 - p(1)^2)
    grid: np.ndarray = field(init=False)                # roots of unity on which Q is sampled
    _log_factors: list = field(init=False, repr=False)  # per group and choice, on the grid
    # Phase factors per (root choice, extended precision), and the refined roots.
    _cache: dict = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self):
        self.scale = math.sqrt(max(0.0, 1 - float(Chebyshev(self.coefficients)(1.0)) ** 2))
        self.grid = _unit_grid(self.degree)
        self._log_factors = [[self._log_factor(group, choice) for choice in group.options]
                             for group in self.groups]

    @classmethod
    def from_chebyshev(cls, coefficients: np.ndarray,
                       tolerance: float = PAIRING_TOLERANCE) -> Target:
        coefficients = validate_target(coefficients)
        f = laurent_coefficients(coefficients)
        return cls(coefficients, f, find_root_groups(f, tolerance))

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def multiplicities(self) -> tuple[int, ...]:
        return tuple(group.multiplicity for group in self.groups)

    def _log_factor(self, group: RootGroup, choice: int) -> np.ndarray:
        """log of prod (u - r)/(1 - r) over the group's chosen roots, on the grid."""
        return sum((np.log(self.grid - r) - np.log(1 - r) for r in group.roots(choice)),
                   np.zeros(len(self.grid), complex))

    def complement(self, choice: tuple[int, ...]) -> np.ndarray:
        """Coefficients of Q (at z^-d, ..., z^d) for a root choice, in double precision.

        Q(u) = Q(1) prod_r (u - r)/(1 - r). Multiplying out the factors cancels
        catastrophically when factors that are large and small on the circle
        meet; summing complex logarithms on roots of unity and transforming
        once keeps the error near d times machine precision.
        """
        logs = [options[c] for options, c in zip(self._log_factors, choice)]
        values = self.scale * np.exp(sum(logs, np.zeros(len(self.grid), complex)))
        transform = np.fft.fft(values) / len(self.grid)
        if (np.max(np.abs(transform[self.degree + 1:]), initial=0) > 1e-9
                or np.max(np.abs(transform.imag)) > 1e-9):
            raise ArithmeticError("Q is not a real polynomial of degree d")
        return transform[:self.degree + 1].real.copy()

    def complement_extended(self, choice: tuple[int, ...]):
        """Q for a root choice in extended precision: (float array, mpf list, context).

        The roots are refined by Newton's method on 1 - P^# P with
        8 digits per degree, and the factors multiplied out exactly enough.
        """
        ctx, roots = self._precise_roots()
        factors = []
        for (inner, outer), group, c in zip(roots, self.groups, choice):
            coefficients = [ctx.mpc(1)]
            for r in list(inner) * c + list(outer) * (group.multiplicity - c):
                shifted = [ctx.mpc(0) for _ in range(len(coefficients) + 1)]
                for j, value in enumerate(coefficients):
                    shifted[j] -= r * value
                    shifted[j + 1] += value
                coefficients = shifted
            at_one = sum(coefficients)
            if at_one == 0:
                raise ArithmeticError("factor vanishes at one")
            factors.append([v / at_one for v in coefficients])
        while len(factors) > 1:   # multiply pairwise
            factors = [_multiply(ctx, factors[j], factors[j + 1]) if j + 1 < len(factors)
                       else factors[j] for j in range(0, len(factors), 2)]
        scale = ctx.sqrt(1 - sum(ctx.mpf(float(x)) for x in self.f) ** 2)
        q = [scale * x for x in (factors[0] if factors else [ctx.mpc(1)])]
        if max(abs(ctx.im(x)) for x in q) > ctx.mpf("1e-7"):
            raise ArithmeticError("extended-precision Q is not real")
        q = [ctx.re(x) for x in q]
        return np.array([float(x) for x in q]), q, ctx

    def _precise_roots(self):
        if "precise_roots" in self._cache:
            return self._cache["precise_roots"]
        ctx = mpmath.mp.clone()
        ctx.dps = max(80, 32 + 8 * self.degree)
        f = [ctx.mpf(float(x)) for x in self.f]
        residual = [ctx.mpf(0) for _ in range(2 * len(f) - 1)]
        for i, a in enumerate(f):
            for j, b in enumerate(f[::-1]):
                residual[i + j] -= a * b
        residual[len(f) - 1] += 1
        polynomial = residual[::-1]   # highest power first, for Horner's rule
        size = sum(abs(x) for x in polynomial)

        def refine(z: complex):
            """Newton's method; accepts a numerically repeated root with small backward error."""
            value = ctx.mpc(z.real, z.imag)
            for _ in range(100):
                p, derivative = polynomial[0], ctx.mpc(0)
                for coefficient in polynomial[1:]:
                    derivative = derivative * value + p
                    p = p * value + coefficient
                bound = size * max(ctx.mpf(1), abs(value)) ** (len(polynomial) - 1)
                if abs(p) <= ctx.mpf("1e-30") * bound:
                    return value
                if abs(derivative) <= ctx.mpf("1e-6") * bound and abs(p) <= ctx.mpf("1e-13") * bound:
                    return value
                if derivative == 0:
                    raise ArithmeticError("zero derivative in root refinement")
                value -= p / derivative
                if not (ctx.isfinite(value.real) and ctx.isfinite(value.imag)):
                    raise ArithmeticError("root refinement diverged")
            raise ArithmeticError("root refinement did not converge")

        roots = []
        for group in self.groups:
            if group.precise_inside is not None:
                inner = tuple(ctx.mpc(ctx.mpf(re), ctx.mpf(im)) for re, im in group.precise_inside)
            else:
                root = refine(group.inside[0])
                if len(group.inside) == 1:
                    if abs(root.imag) > ctx.mpf("1e-13") * max(1, abs(root)):
                        raise ArithmeticError("real root left the real axis")
                    inner = (ctx.mpc(root.real),)
                else:
                    if root.imag <= 0:
                        raise ArithmeticError("complex root changed half plane")
                    inner = (root, ctx.conj(root))
            if any(abs(z) >= 1 for z in inner):
                raise ArithmeticError("root refinement crossed the unit circle")
            roots.append((inner, tuple(1 / ctx.conj(z) for z in inner)))
        self._cache["precise_roots"] = (ctx, roots)
        return ctx, roots


def _multiply(ctx, a, b):
    out = [ctx.mpc(0) for _ in range(len(a) + len(b) - 1)]
    for j, x in enumerate(a):
        for k, y in enumerate(b):
            out[j + k] += x * y
    return out


def mirror(choice: tuple[int, ...], multiplicities: tuple[int, ...]) -> tuple[int, ...]:
    """The root choice with every selection reversed (inside <-> outside)."""
    return tuple(m - c for c, m in zip(choice, multiplicities))


def representative(choice: tuple[int, ...], multiplicities: tuple[int, ...]) -> tuple[int, ...]:
    """The lexicographically smaller of a root choice and its mirror.

    At odd degree a root choice and its mirror give the same phase factors, so
    catalogues are enumerated over representatives only.
    """
    return min(choice, mirror(choice, multiplicities))
