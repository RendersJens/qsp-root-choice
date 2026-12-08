"""Print every number quoted in the text of the paper, from the results files.

    python scripts/paper_numbers.py

Needs results/table1_solvers.json, results/table2_catalogues.json and
results/figure2_copies.json. The Appendix A checks recompute the Mahler
measure for the 42 targets of Table 2, and use Qiskit if it is installed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rootchoice.phases import offsets, qsp_matrix_element
from rootchoice.search import canonical, evaluate, expected_best_of
from rootchoice.spectral import Target
from rootchoice.targets import target
from rootchoice.theory import edge_t, mahler_measure

ROOT = Path(__file__).resolve().parents[1]
RANDOM_K = 8
TESTED = ("canonical", "alternation", "random8", "phase_optimal")


def load(name: str) -> list[dict]:
    path = ROOT / "results" / name
    return json.loads(path.read_text())["targets"] if path.exists() else []


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def table1(rows: list[dict]) -> None:
    section("Table 1 and Section 3: root choices returned by standard solvers")
    solvers = list(rows[0]["solvers"])
    for solver in solvers:
        entries = [r["solvers"][solver] for r in rows]
        ran = sum(e["status"] == "ok" for e in entries)
        print(f"{solver:24s} ran {ran:2d}/{len(rows)}, canonical {sum(bool(e.get('canonical')) for e in entries):2d}")
    flips = sorted({e["root_flips"] for r in rows for e in r["solvers"].values()
                    if e["status"] == "ok" and not e.get("canonical") and e.get("root_flips")})
    print(f"non-canonical outputs differ from the canonical root choice in {flips} root groups")
    pennylane = [r["solvers"]["PennyLane root-finding"] for r in rows]
    print(f"PennyLane one-sided extension exceeds 1 on the unit circle: "
          f"{sum(e['one_sided_exceeds_one'] for e in pennylane)} of {len(rows)} targets")
    odd = [r for r in rows if r["degree"] % 2]
    print(f"(odd-degree targets: {len(odd)}; even: {len(rows) - len(odd)})")


def table2(rows: list[dict]) -> dict:
    section("Table 2, abstract and results: summed phase over all root choices")
    rows = [r for r in rows if "costs" in r]
    excess, alternation, random, copies, worst = [], [], [], [], 0
    for r in rows:
        canonical_cost, optimum = r["canonical"]["cost"], r["optimum"]
        removed = lambda cost: (canonical_cost - cost) / (canonical_cost - optimum)
        excess.append(canonical_cost / optimum - 1)
        copies.append((canonical_cost / optimum) ** 2)
        worst += r["canonical"]["rank_from_worst"] == 1
        if r["alternation"]:
            alternation.append(removed(r["alternation"]["cost"]))
        random.append(removed(expected_best_of(np.array(r["costs"], float), RANDOM_K)))
    print(f"canonical is the most expensive root choice: {worst} of {len(rows)} targets")
    print(f"canonical excess over phase-optimal, median: {100 * np.median(excess):.0f}%")
    print(f"excess removed by alternation:   median {100 * np.median(alternation):.0f}%, "
          f"worst {100 * min(alternation):.0f}% ({len(alternation)} targets)")
    print(f"excess removed by best of 8:     median {100 * np.median(random):.0f}%, "
          f"worst {100 * min(random):.0f}%")
    print(f"copy saving predicted by eq. (6), (C_can/C_opt)^2: median {np.median(copies):.1f}x")
    failures = [(r["family"], r["degree"], r["failed"]) for r in rows if r["failed"]]
    print("root choices that failed double-precision validation:",
          ", ".join(f"{f} d={d}: {n}" for f, d, n in failures))
    print("alternation failed validation at:",
          ", ".join(f"{r['family']} d={r['degree']}" for r in rows if not r["alternation"]))
    return {"identity_defect": max(r["identity_defect_max"] for r in rows)}


def figure2(rows: list[dict]) -> None:
    section("Figure 2 and results: copies of the complete protocol")
    errors = [f"{r['family']} d={r['degree']} ({r['error']})" for r in rows if "error" in r]
    cases = [r for r in rows if "error" not in r]
    print(f"targets: {len(rows)}, cases with phase sequences: {len(cases)}; "
          f"preparation failed: {', '.join(errors) or 'none'}")
    unresolved = sorted({f"{r['family']} d={r['degree']}" for r in cases for e in r["sets"].values()
                         if any(c is None for c in e["copies"])})
    print(f"cases with a state whose output is not resolvable: {', '.join(unresolved) or 'none'}")
    missing = [f"{name} for {r['family']} d={r['degree']}" for r in cases for name in TESTED
               if not (r["sets"].get(name) or {}).get("median_copies")]
    print(f"missing points: {', '.join(missing) or 'none'}")
    complete = [r for r in cases if all((r["sets"].get(name) or {}).get("median_copies") for name in TESTED)]
    probabilities = [q for r in cases for q in r["sets"]["canonical"]["success_probability"]]
    print(f"success probabilities: {min(probabilities):.1e} to {max(probabilities):.2f}")
    spread = max(max(abs(a - b) for a, b in zip(e["success_probability"],
                                                 r["sets"]["canonical"]["success_probability"]))
                 for r in cases for e in r["sets"].values())
    print(f"largest difference in success probability between root choices: {spread:.1e}")
    slopes = [s for r in cases for e in r["sets"].values() for s, c in zip(e["output_slope"], e["copies"])
              if c is not None and s is not None]
    print(f"log-log slope of the output error at the crossing: {min(slopes):.2f} to {max(slopes):.2f}")

    for criterion, key in (("post-selected output (Figure 2)", "median_copies"),
                           ("joint state before post-selection (first arXiv version)", "median_copies_joint")):
        print(f"\ncriterion: {criterion}")

        def copies(r, name):
            return (r["sets"].get(name) or {}).get(key)

        low = [r for r in cases if r["degree"] <= 25]
        saving = {name: [copies(r, "canonical") / copies(r, name) for r in low
                         if copies(r, name) and copies(r, "canonical")]
                  for name in ("phase_optimal", "alternation", "random8")}
        print(f"degrees 9-25, copies canonical / phase-optimal: median {np.median(saving['phase_optimal']):.1f}x, "
              f"max {max(saving['phase_optimal']):.0f}x ({len(saving['phase_optimal'])} targets)")
        print(f"degrees 9-25, copies canonical / alternation:   median {np.median(saving['alternation']):.1f}x")
        print(f"degrees 9-25, copies canonical / best of 8:     median {np.median(saving['random8']):.1f}x")
        ratio = [(copies(r, "canonical") / copies(r, "phase_optimal"))
                 / (r["sets"]["canonical"]["summed_phase"] / r["sets"]["phase_optimal"]["summed_phase"]) ** 2
                 for r in low if copies(r, "phase_optimal") and copies(r, "canonical")]
        print(f"degrees 9-25, simulated saving / saving predicted by eq. (6): median {np.median(ratio):.1f}")
        fewest = canonical_most = counted = 0
        for r in cases:
            tested = {name: copies(r, name) for name in TESTED if copies(r, name)}
            if "canonical" not in tested or "phase_optimal" not in tested:
                continue
            counted += 1
            fewest += tested["phase_optimal"] <= min(tested.values())
            canonical_most += tested["canonical"] >= max(tested.values())
        print(f"phase-optimal needs the fewest copies of the tested root choices: {fewest} of {counted}")
        print(f"canonical needs the most copies of the tested root choices: {canonical_most} of {counted}")
        values = [copies(r, name) for r in cases for name in TESTED if copies(r, name)]
        print(f"copies range: {min(values):.2g} to {max(values):.2g}")
    protocol = max(e["protocol_error"] for r in cases for e in r["sets"].values())
    print(f"\nexact circuit vs p(psi_j) p(psi_k): max deviation {protocol:.1e}")


def appendix(table2_numbers: dict) -> None:
    section("Appendix A: validation")
    print(f"edge identity, largest logarithmic defect over all root choices: "
          f"{table2_numbers['identity_defect']:.1e}")
    deviation = 0.0
    for family in ("threshold", "amplification", "sin", "inverse", "arcsin", "power"):
        for degree in (9, 13, 17, 21, 25, 29, 33):
            coefficients = target(family, degree)
            t = Target.from_chebyshev(coefficients)
            bound = math.log(2 * mahler_measure(coefficients) / abs(coefficients[-1]))
            deviation = max(deviation, abs(abs(edge_t(t, canonical(t))) - bound) / bound)
    print(f"canonical |t| vs ln(2M/|c_d|), largest relative deviation over 42 targets: {deviation:.1e}")
    try:
        from qiskit.quantum_info import Operator
        from rootchoice.circuit import qsvt_circuit
    except ImportError:
        print("Qiskit not installed: circuit check skipped")
        return
    t = Target.from_chebyshev(target("threshold", 9))
    phases = evaluate(t, canonical(t)).phases
    rng = np.random.default_rng(0)
    psi = rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    unitary = Operator(qsvt_circuit(psi, phases)).data
    n = len(psi)
    block = np.array([[sum(unitary[o * n, i * n + a] * psi[a] for a in range(n)) for i in range(n)]
                      for o in range(n)])
    response = qsp_matrix_element(psi, phases + offsets(len(phases) - 1))
    gamma = np.angle(np.vdot(response, np.diag(block)))
    print(f"Qiskit circuit vs polynomial of the phase factors: max deviation "
          f"{np.max(np.abs(block - np.diag(np.exp(1j * gamma) * response))):.1e}")


def main() -> None:
    numbers = {"identity_defect": float("nan")}
    if rows := load("table1_solvers.json"):
        table1(rows)
    if rows := load("table2_catalogues.json"):
        numbers = table2(rows)
    if rows := load("figure2_copies.json"):
        figure2(rows)
    appendix(numbers)


if __name__ == "__main__":
    main()
