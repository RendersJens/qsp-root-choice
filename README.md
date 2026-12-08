# Nonlinear amplitude transformations on unknown quantum states: the standard QSVT phase factors are the most expensive

Code and data for the paper by Jens Renders, Cédric Damour, Frédéric Cadet and Jingbo Wang.

QSVT on the XOR projected unitary encoding of diag(ψ) transforms the amplitudes of a
state that is only available as copies. Each phase operator on |ψ⟩⟨ψ| is implemented by
density matrix exponentiation, so the number of copies grows with the summed phase
C = Σ_{k even} |φ_k| of the phase factors. A target polynomial has exponentially many
phase sequences, one per *root choice* of its complementary polynomial. This repository
computes all of them, shows that the canonical root choice returned by pyqsp, PennyLane
and QSPPACK is the most expensive one, and simulates the copies needed by the complete
protocol for the canonical, alternating, best-of-8-random and phase-optimal root choices.

## Install

```bash
python -m pip install -e ".[solvers,test]"
```

The `solvers` extra (pyqsp 0.2.0, PennyLane 0.45.0) is only needed for Table 1, and
`test` (pytest, Qiskit) for the tests. The QSPPACK rows of Table 1 also need
[GNU Octave](https://octave.org) and QSPPACK at the commit used in the paper:

```bash
git clone https://github.com/qsppack/QSPPACK.git third_party/QSPPACK
git -C third_party/QSPPACK checkout 7bc7b76
```

## Reproduce the paper

| Paper | Command | Writes | Time |
|---|---|---|---|
| Table 1 | `python scripts/run_table1.py` | `results/table1_solvers.json` | 5 min |
| Table 2, Figure 1, Appendix A | `python scripts/run_table2.py` | `results/table2_catalogues.json` | 15 min on 6 cores |
| Figure 2 | `python scripts/run_figure2.py` | `results/figure2_copies.json` | 1–2 h on 6 cores |
| Figures 1, 2 and the rows of Table 2 | `python scripts/make_figures.py` | `figures/`, `tables/` | seconds |
| Every number quoted in the text | `python scripts/paper_numbers.py` | printed | 1 min |
| Theorem 1, the simulation and the circuit | `python -m pytest` | | seconds |

The results of our run are included, so `make_figures.py` and `paper_numbers.py` work
without running the three `run_*` scripts first.

## Code

The package `rootchoice` (in `src/`) follows the paper:

| Module | Contents |
|---|---|
| `targets` | the target polynomials of Appendix A, as Chebyshev coefficients |
| `spectral` | the Laurent extension P, the roots of 1 − P♯P grouped into reciprocal pairs, and the complementary polynomial Q of each root choice |
| `phases` | phase factors of a root choice by layer stripping, and their validation |
| `search` | canonical, alternation, best of k random, the exact expectation of the best of k, and exhaustive and greedy search for the phase-optimal root choice |
| `theory` | the quantities in the proof of Theorem 1: t, the Mahler measure M, and the proxy S |
| `simulation` | density-matrix simulation of the complete protocol: real-part extraction, controlled DME with a finite number of copies, copies needed for a given trace distance of the post-selected output |
| `solvers` | pyqsp, PennyLane and QSPPACK outputs, converted and located among the root choices |
| `circuit` | the circuit of eq. (4) in Qiskit, for the check in Appendix A |

A short example:

```python
from rootchoice import Target, target, canonical, alternation, evaluate, exhaustive_search

t = Target.from_chebyshev(target("inverse", 21))        # 1/(kappa x), degree 21
for name, choice in [("canonical", canonical(t)), ("alternation", alternation(t))]:
    print(name, evaluate(t, choice).summed_phase)
print("phase-optimal", exhaustive_search(t).summed_phase)
```

## Conventions

* A target is a real polynomial p of definite parity, given by its Chebyshev
  coefficients and scaled to max |p| = 0.9 on [−1, 1].
* The roots of 1 − P♯P come in reciprocal pairs {r, 1/r̄}. Conjugate pairs are chosen
  together, so a root choice is a tuple with one entry per root group: how many of its
  copies are taken inside the unit circle. `(0, …, 0)` is the canonical root choice.
  At odd degree a root choice and its mirror give the same phase factors.
* `PhaseFactors.phases` are φ_0, …, φ_d of eq. (4), reduced to [−π/2, π/2), with φ_0
  moved into φ_d. Layer stripping works with W_x phases θ_k = φ_k + π/2
  (θ_k = φ_k + π/4 at both ends).
* Every phase sequence is validated to 10⁻⁷: P♯P + Q♯Q = 1, the full Laurent element
  rebuilt from the phases, and Re R = p. The palindrome is checked to 10⁻⁵. Table 2
  enumerates in double precision and counts failures; Figure 2 retries a failed root
  choice in extended precision (8 digits per degree, with mpmath).
* Figure 2 counts the copies at which the post-selected output (the data register after
  post-selection of the control and the PUE) is within trace distance 10⁻³ of the exact
  output. The first arXiv version counted them for the joint state of all registers before
  post-selection, which understates the copies when the success probability q is small,
  since post-selection can magnify an error by a factor of order 1/q.
  `results/figure2_copies.json` keeps both (`copies` and `copies_joint`), and
  `python scripts/run_figure2.py --reuse-phases` recomputes the copies for the stored phase
  sequences without searching them again.

## Software used for the paper

Python 3.13.5, NumPy 2.2.6, SciPy 1.16.0, mpmath 1.3.0, Matplotlib 3.10.3, pyqsp 0.2.0,
PennyLane 0.45.0, Qiskit 2.5.1, GNU Octave 11.3.0 and QSPPACK at commit 7bc7b76.

## License

MIT, see [LICENSE](LICENSE).
