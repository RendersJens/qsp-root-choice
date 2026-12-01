"""Every root choice of the 42 odd targets: data for Table 2, Figure 1 and Appendix A.

For each target family and degree d = 9, 13, ..., 33, all root choices (up to
mirroring) are synthesised in the fast mode (layer stripping in double
precision); root choices that fail validation, also as their mirror, are
counted. The thorough mode would take hours here. For each target the script
records the summed phase C of every valid root choice, the canonical,
alternation and phase-optimal root choices, and the largest defect of the
identity prod |sin phi_j| = |c_d| cosh t from the proof of Theorem 1.

    python scripts/run_table2.py [--workers 6]

writes results/table2_catalogues.json (about 15 minutes on 6 cores).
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

from rootchoice.search import alternation, canonical, catalogue
from rootchoice.spectral import Target, representative
from rootchoice.targets import ODD_FAMILIES, target_with_parameter
from rootchoice.theory import edge_identity_defect

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "table2_catalogues.json"
DEGREES = (9, 13, 17, 21, 25, 29, 33)


def rank_from_worst(cost: float, costs: np.ndarray) -> int:
    """1 for the most expensive root choice."""
    return int(np.sum(costs > cost + 1e-9)) + 1


def run(family: str, degree: int) -> dict:
    started = perf_counter()
    coefficients, parameter = target_with_parameter(family, degree)
    row = {"family": family, "degree": degree, "parameter": parameter,
           "leading_coefficient": float(coefficients[-1])}
    try:
        t = Target.from_chebyshev(coefficients)
    except ValueError as error:
        return {**row, "error": f"preparation failed: {error}"}
    members, failed = catalogue(t, thorough=False)
    costs = np.array([m.summed_phase for m in members])
    index = {representative(m.choice, t.multiplicities): j for j, m in enumerate(members)}

    def entry(choice):
        j = index.get(representative(choice, t.multiplicities))
        return None if j is None else {"cost": float(costs[j]),
                                       "rank_from_worst": rank_from_worst(costs[j], costs)}

    row.update({
        "root_groups": len(t.groups),
        "root_choices": len(members),
        "failed": failed,
        "costs": [round(float(c), 7) for c in costs],
        "canonical": entry(canonical(t)),
        "alternation": entry(alternation(t)),
        "optimum": float(costs.min()),
        "worst": float(costs.max()),
        "identity_defect_max": max(edge_identity_defect(t, m.choice, m.phases) for m in members),
        "seconds": perf_counter() - started,
    })
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-degree", type=int, default=max(DEGREES))
    args = parser.parse_args()
    jobs = [(family, degree) for family in ODD_FAMILIES for degree in DEGREES if degree <= args.max_degree]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, *job): job for job in sorted(jobs, key=lambda job: -job[1])}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            canonical_entry = row.get("canonical") or {}
            print(f"{row['family']:13s} d={row['degree']:2d}  {row.get('root_choices', 0):6d} root choices, "
                  f"{row.get('failed', 0):5d} failed, canonical rank {canonical_entry.get('rank_from_worst')}, "
                  f"{row.get('seconds', 0):5.0f} s {row.get('error', '')}", flush=True)
    order = {job: k for k, job in enumerate(jobs)}
    rows.sort(key=lambda row: order[(row["family"], row["degree"])])
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"degrees": DEGREES, "targets": rows}) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
