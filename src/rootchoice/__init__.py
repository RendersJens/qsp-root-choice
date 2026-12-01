"""Root choices in QSP phase synthesis for QSVT from state copies.

Modules, in the order of the paper:

* ``targets``: the target polynomials (Appendix A);
* ``spectral``: complementary polynomials Q, one per root choice (Section 3);
* ``phases``: phase factors of a root choice and their validation;
* ``search``: canonical, alternation, best of k random, and the phase-optimal
  root choice (exhaustive or greedy search);
* ``theory``: the quantities of Theorem 1 and its proof;
* ``simulation``: density-matrix simulation of the protocol with finite copies;
* ``solvers``: the root choices returned by pyqsp, PennyLane and QSPPACK.
"""
from .phases import PhaseFactors, phase_factors, summed_phase
from .search import (alternation, best_of_random, canonical, catalogue, evaluate,
                     exhaustive_search, expected_best_of, greedy_search)
from .spectral import Target
from .targets import target

__all__ = ["PhaseFactors", "Target", "alternation", "best_of_random", "canonical", "catalogue",
           "evaluate", "exhaustive_search", "expected_best_of", "greedy_search", "phase_factors",
           "summed_phase", "target"]
