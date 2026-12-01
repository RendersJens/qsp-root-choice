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
copies at which the joint final state reaches trace distance 1e-3 from the
exact circuit.

    python scripts/run_figure2.py [--workers 6]

writes results/figure2_copies.json (about an hour on 6 cores).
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

from rootchoice.phases import summed_phase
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
    """Copies, output error and success probability for each of the random states."""
    rng = np.random.default_rng([degree, 11])
    n = 2 ** QUBITS
    states = [s / np.linalg.norm(s) for s in rng.normal(size=(STATES, n))]
    data = np.ones(n) / np.sqrt(n)   # the output is then proportional to sum_j p(psi_j) |j>
    entry = {"summed_phase": summed_phase(phases), "phases": phases.tolist(), "copies": [],
             "output_error": [], "success_probability": [], "protocol_error": 0.0}
    for psi in states:
        exact = simulate(psi, phases, data, None)
        gamma = circuit_phase(psi, phases)
        exact_output, probability = postselect(exact, gamma, n)
        # The unnormalized post-selected output must be p(psi_j) p(psi_k) / n.
        p = chebyshev.chebval(psi, coefficients) * data
        entry["protocol_error"] = max(entry["protocol_error"],
                                      float(np.max(np.abs(probability * exact_output - np.outer(p, p)))))
        copies, rho = copies_needed(psi, phases, data)
        entry["copies"].append(copies)
        if rho is not None:
            entry["output_error"].append(trace_distance(postselect(rho, gamma, n)[0], exact_output))
        entry["success_probability"].append(probability)
    valid = [c for c in entry["copies"] if c is not None]
    entry["median_copies"] = float(np.median(valid)) if len(valid) == STATES else None
    return entry


def run(family: str, degree: int) -> dict:
    started = perf_counter()
    row = {"family": family, "degree": degree, "sets": {}}
    try:
        sequences, notes = phase_sequences(family, degree)
    except (ValueError, ArithmeticError) as error:
        return {**row, "error": repr(error)}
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
    args = parser.parse_args()
    jobs = [(family, degree) for degree in DEGREES for family in FAMILIES if degree <= args.max_degree]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, *job) for job in sorted(jobs, key=lambda job: -job[1])]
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
    OUTPUT.write_text(json.dumps({"epsilon": 1e-3, "states": STATES, "qubits": QUBITS,
                                  "random_k": RANDOM_K, "targets": rows}) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
