"""Copies needed by the complete protocol for each root choice: data for Figure 2.

For the six odd target families at d = 9, 13, 17, 21, 25, 41, 81, four phase
sequences are compared:

* ``canonical``: every root outside (the standard solvers' choice);
* ``alternation``: root groups sorted by modulus, every second one inside;
* ``random8``: the cheapest of 8 seeded random root choices;
* ``phase_optimal``: the smallest summed phase C, by exhaustive search up to
  d = 25 and by greedy search above.

Phase factors are computed in the thorough mode (``rootchoice.phases``). Each
phase sequence runs through ``rootchoice.simulation`` (real-part extraction
with a control qubit, DME by controlled partial swaps, copies proportional to
|phi_j|) for five random real 3-qubit states, and the script records the total
copies at which the post-selected output reaches trace distance 1e-3 from the
exact output (``copies``, plotted in Figure 2). It also records the copies at
which the joint final state of all registers before post-selection does
(``copies_joint``), the criterion of the first arXiv version of the paper.

An output is not resolvable in double precision when the success probability
is tiny (x^d at high degree on some states): if the exact simulated output
differs by more than 1e-5 in trace distance from the normalized output of the
polynomial that the phase factors implement (Re R, which matches the target to
the validation tolerance), its copies are recorded as None.

    python scripts/run_figure2.py [--workers 6] [--reuse-phases]

writes results/figure2_copies.json (about an hour on 6 cores). With
--reuse-phases, the phase sequences are read from the existing results file
instead of being searched again, and only the copies are recomputed.
"""
from __future__ import annotations

import os

# Root finding (LAPACK eigenvalues) can differ in the last digits with the number of
# BLAS threads, which decides borderline cases such as the root pairing for sin(tau x)
# at d = 81. The paper's results were computed single-threaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial import chebyshev

from rootchoice.phases import offsets, qsp_matrix_element, summed_phase
from rootchoice.search import (alternation, best_of_random, canonical, evaluate,
                               exhaustive_search, greedy_search)
from rootchoice.simulation import circuit_phase, copies_needed, postselect, simulate, trace_distance
from rootchoice.spectral import Target
from rootchoice.targets import target

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "figure2_copies.json"
FAMILIES = ("threshold", "inverse", "arcsin", "sin", "amplification", "power")  # order sets the seeds
DEGREES = (9, 13, 17, 21, 25, 41, 81)
EXHAUSTIVE_MAX_DEGREE = 25
RANDOM_K = 8
STATES = 5
QUBITS = 3
EPSILON = 1e-3
RESOLUTION = 1e-5     # largest error of the exact simulated output that still counts as resolved


def phase_sequences(family: str, degree: int) -> tuple[dict, dict]:
    """Phase factors (phi_0 = 0) of each root choice, and notes."""
    t = Target.from_chebyshev(target(family, degree))
    found = {"canonical": evaluate(t, canonical(t)), "alternation": evaluate(t, alternation(t))}
    rng = np.random.default_rng([degree, FAMILIES.index(family), RANDOM_K])
    random = best_of_random(t, RANDOM_K, rng)
    notes = {"random8_costs": None if random is None else list(random.costs)}
    found["random8"] = None if random is None else random.best
    if degree <= EXHAUSTIVE_MAX_DEGREE:
        found["phase_optimal"], notes["phase_optimal_search"] = exhaustive_search(t), "exhaustive"
    else:
        found["phase_optimal"], notes["phase_optimal_search"] = greedy_search(t), "greedy"
    return {name: endpoint_free(result.phases) for name, result in found.items() if result is not None}, notes


def endpoint_free(phases: np.ndarray) -> np.ndarray:
    """Move phi_0 into phi_d exactly (phi_0 is already zero up to rounding)."""
    phases = np.array(phases, float)
    phases[-1] += phases[0]
    phases[0] = 0.0
    return phases


def copies_entry(phases: np.ndarray, degree: int, coefficients: np.ndarray) -> dict:
    """Copies under both criteria and the success probability for each of the random states."""
    rng = np.random.default_rng([degree, 11])
    n = 2 ** QUBITS
    states = [s / np.linalg.norm(s) for s in rng.normal(size=(STATES, n))]
    data = np.ones(n) / np.sqrt(n)   # the output is then proportional to sum_j p(psi_j) |j>
    entry = {"summed_phase": summed_phase(phases), "phases": phases.tolist(), "copies": [],
             "copies_joint": [], "success_probability": [], "exact_output_error": [], "output_slope": [],
             "protocol_error": 0.0}
    for psi in states:
        exact = simulate(psi, phases, data, None)
        gamma = circuit_phase(psi, phases)
        exact_output, probability = postselect(exact, gamma, n)
        # The unnormalized post-selected output must be p(psi_j) p(psi_k) / n.
        p = chebyshev.chebval(psi, coefficients) * data
        entry["protocol_error"] = max(entry["protocol_error"],
                                      float(np.max(np.abs(probability * exact_output - np.outer(p, p)))))
        implemented = np.real(qsp_matrix_element(psi, phases + offsets(len(phases) - 1))) * data
        resolution = trace_distance(exact_output, np.outer(implemented, implemented)
                                    / np.dot(implemented, implemented))
        entry["exact_output_error"].append(resolution)
        entry["success_probability"].append(probability)
        found = copies_needed(psi, phases, data, EPSILON)
        entry["copies"].append(found["output"] if resolution <= RESOLUTION else None)
        entry["output_slope"].append(found["output_slope"])
        entry["copies_joint"].append(found["joint"])
    for key, median in (("copies", "median_copies"), ("copies_joint", "median_copies_joint")):
        valid = [c for c in entry[key] if c is not None]
        entry[median] = float(np.median(valid)) if len(valid) == STATES else None
    return entry


def run(family: str, degree: int, stored: dict | None = None) -> dict:
    started = perf_counter()
    row = {"family": family, "degree": degree, "sets": {}}
    if stored is None:
        try:
            sequences, notes = phase_sequences(family, degree)
        except (ValueError, ArithmeticError) as error:
            return {**row, "error": repr(error)}
    else:
        if "error" in stored:
            return {**row, "error": stored["error"]}
        sequences = {name: np.array(entry["phases"], float) for name, entry in stored["sets"].items()}
        notes = {key: stored[key] for key in ("random8_costs", "phase_optimal_search") if key in stored}
    row.update(notes)
    coefficients = target(family, degree)
    for name, phases in sequences.items():
        row["sets"][name] = copies_entry(phases, degree, coefficients)
    row["seconds"] = perf_counter() - started
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-degree", type=int, default=max(DEGREES))
    parser.add_argument("--reuse-phases", action="store_true",
                        help="read the phase sequences from the existing results file")
    args = parser.parse_args()
    jobs = [(family, degree) for degree in DEGREES for family in FAMILIES if degree <= args.max_degree]
    stored = {}
    if args.reuse_phases:
        stored = {(r["family"], r["degree"]): r for r in json.loads(OUTPUT.read_text())["targets"]}
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, *job, stored.get(job) if args.reuse_phases else None)
                   for job in sorted(jobs, key=lambda job: -job[1])]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            summary = ", ".join(f"{name} C={entry['summed_phase']:.2f} N={entry['median_copies']:.3g}"
                                if entry["median_copies"] else f"{name} n/a"
                                for name, entry in row["sets"].items())
            print(f"{row['family']:13s} d={row['degree']:2d} {row.get('seconds', 0):5.0f} s "
                  f"{row.get('error', '')}{summary}", flush=True)
    order = {job: k for k, job in enumerate(jobs)}
    rows.sort(key=lambda row: order[(row["family"], row["degree"])])
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"epsilon": EPSILON, "criterion": "post-selected output",
                                  "resolution": RESOLUTION, "states": STATES, "qubits": QUBITS,
                                  "random_k": RANDOM_K, "targets": rows}) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
