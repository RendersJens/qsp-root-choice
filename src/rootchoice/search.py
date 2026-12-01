"""Root choices compared in the paper, and the searches for the phase-optimal one.

* ``canonical``: every root outside the unit circle, the choice returned by
  pyqsp, PennyLane and QSPPACK (Table 1);
* ``alternation``: root groups sorted by modulus, every second one inside;
* ``best_of_random``: the cheapest of k root choices drawn uniformly
  (``expected_best_of`` gives its exact expectation over a catalogue);
* ``exhaustive_search``: the phase-optimal root choice, the one with the
  smallest summed phase C, over the whole catalogue;
* ``greedy_search``: coordinate descent over root groups, used where the
  catalogue is too large.

At odd degree a root choice and its mirror give the same phase factors.
Numerically one of the two may fail validation while the other passes, so
every rule falls back to the mirror.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .phases import PhaseFactors, phase_factors
from .spectral import Target, mirror, representative


def canonical(target: Target) -> tuple[int, ...]:
    """Every root outside the unit circle."""
    return tuple(0 for _ in target.groups)


def alternation(target: Target) -> tuple[int, ...]:
    """Sort the root groups by modulus and take every second group inside.

    Taking a root inside changes the leading coefficient of Q, and with it the
    quantity t of Theorem 1, by a factor |r|. Alternating between neighbours
    of similar modulus lets these shifts cancel pairwise.
    """
    order = sorted(range(len(target.groups)), key=lambda j: abs(target.groups[j].inside[0]))
    inside = set(order[1::2])
    return tuple(group.multiplicity if j in inside else 0 for j, group in enumerate(target.groups))


def random_choice(target: Target, rng: np.random.Generator) -> tuple[int, ...]:
    """Each root pair independently inside or outside, so every root choice is
    equally likely (a group of multiplicity m gets 0..m copies inside)."""
    return tuple(int(rng.integers(0, group.multiplicity + 1)) for group in target.groups)


def evaluate(target: Target, choice: tuple[int, ...],
             thorough: bool = True) -> PhaseFactors | None:
    """Phase factors of a root choice, falling back to its mirror."""
    found = phase_factors(target, choice, thorough)
    if found is None:
        found = phase_factors(target, mirror(choice, target.multiplicities), thorough)
    return found


def catalogue(target: Target, thorough: bool = True) -> tuple[list[PhaseFactors], int]:
    """Phase factors of every root choice up to mirroring, and the number that failed.

    The canonical root choice comes first.
    """
    found, failed = [], 0
    for choice in product(*(group.options for group in target.groups)):
        if representative(choice, target.multiplicities) != choice:
            continue
        result = evaluate(target, choice, thorough)
        if result is None:
            failed += 1
        else:
            found.append(result)
    return found, failed


def exhaustive_search(target: Target, thorough: bool = True) -> PhaseFactors:
    """The phase-optimal root choice (smallest summed phase), over the whole catalogue."""
    members, _ = catalogue(target, thorough)
    if not members:
        raise ArithmeticError("no root choice passed validation")
    best = members[0]
    for member in members[1:]:
        if member.summed_phase < best.summed_phase - 1e-12:
            best = member
    return best


def greedy_search(target: Target, thorough: bool = True) -> PhaseFactors:
    """Coordinate descent over root groups, starting from the canonical root choice.

    First every group is changed alone, and the groups are ordered by how much
    that saves. Then each group in turn is set to its best option given the
    others, sweeping until no group changes.
    """
    cache: dict[tuple[int, ...], PhaseFactors | None] = {}

    def cost(choice):
        if choice not in cache:
            cache[choice] = phase_factors(target, choice, thorough)
        found = cache[choice]
        return None if found is None else found.summed_phase

    start = canonical(target)
    best = evaluate(target, start, thorough)
    if best is None:
        raise ArithmeticError("the canonical root choice failed validation")

    def keep(choice):
        nonlocal best
        if cost(choice) is not None and cost(choice) < best.summed_phase - 1e-12:
            best = cache[choice]

    def best_option(current, j):
        """(cost, option, choice) of the best option for group j, or None."""
        options = []
        for option in target.groups[j].options:
            trial = current[:j] + (option,) + current[j + 1:]
            if cost(trial) is not None:
                options.append((cost(trial), option, trial))
                keep(trial)
        return min(options) if options else None

    baseline = best.summed_phase
    gains = []
    for j in range(len(target.groups)):
        found = best_option(start, j)
        gains.append((min(baseline, found[0]) - baseline if found else 0.0, j))
    order = [j for _, j in sorted(gains)]
    current = best.choice
    for j in order:
        found = best_option(current, j)
        if found:
            current = found[2]
            keep(current)
    changed = True
    while changed:
        changed = False
        for j in order:
            found = best_option(current, j)
            if found:
                if found[2] != current:
                    current = found[2]
                    changed = True
                keep(current)
    return best


@dataclass(frozen=True)
class RandomSearch:
    """The cheapest of k random root choices, and every draw's summed phase."""

    best: PhaseFactors
    costs: tuple[float, ...]   # summed phase of every valid draw, in order
    failures: int              # draws whose root choice and its mirror both failed


def best_of_random(target: Target, k: int, rng: np.random.Generator,
                   thorough: bool = True) -> RandomSearch | None:
    """The cheapest of k uniformly random root choices (draws with replacement).

    A draw that fails validation (also as its mirror) is redrawn; None if
    fewer than k draws succeed within 8 k attempts. A root choice drawn again,
    or its mirror, is not evaluated again.
    """
    best, costs, failures = None, [], 0
    seen: dict[tuple[int, ...], PhaseFactors | None] = {}
    for _ in range(8 * k):
        if len(costs) == k:
            break
        choice = random_choice(target, rng)
        key = representative(choice, target.multiplicities)
        if key not in seen:
            seen[key] = evaluate(target, choice, thorough)
        found = seen[key]
        if found is None:
            failures += 1
            continue
        costs.append(found.summed_phase)
        if best is None or found.summed_phase < best.summed_phase:
            best = found
    if len(costs) < k:
        return None
    return RandomSearch(best, tuple(costs), failures)


def best_of_probabilities(costs, k: int) -> np.ndarray:
    """Probability that each catalogue member is the cheapest of k uniform draws
    with replacement (ties broken by position): with members sorted by cost,
    P(rank i) = ((n - i)/n)^k - ((n - i - 1)/n)^k."""
    costs = np.asarray(costs, float)
    n = len(costs)
    order = np.argsort(costs, kind="stable")
    rank = np.arange(n)
    probability = np.empty(n)
    probability[order] = ((n - rank) / n) ** k - ((n - rank - 1) / n) ** k
    return probability


def expected_best_of(costs, k: int) -> float:
    """Exact expected summed phase of the best of k uniform random root choices."""
    return float(best_of_probabilities(costs, k) @ np.asarray(costs, float))
