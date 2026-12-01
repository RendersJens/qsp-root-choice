"""Root choices returned by standard phase synthesis implementations: data for Table 1.

For 42 targets of degree 9-21 (the six odd families at d = 9, 13, 17, 21,
four even families at d = 10, 14, 18, and six random targets), the catalogue
of root choices is enumerated and the phase factors returned by

* pyqsp 0.2.0 (``laurent``, ``sym_qsp``),
* PennyLane 0.45 (``root-finding``, ``iterative``),
* QSPPACK (``FPI``, ``Newton``, ``LBFGS``, ``INFFT``; needs GNU Octave),

are located in it. PennyLane's root-finding solver uses a one-sided Laurent
extension, so its output is compared with its own root choice for that
extension instead (``rootchoice.solvers.pennylane_one_sided_phases``).

    git clone https://github.com/qsppack/QSPPACK.git third_party/QSPPACK
    git -C third_party/QSPPACK checkout 7bc7b76
    python scripts/run_table1.py [--qsppack third_party/QSPPACK]

writes results/table1_solvers.json (a few minutes). Without QSPPACK the
QSPPACK rows are skipped.
"""
from __future__ import annotations

import os

# Root finding (LAPACK eigenvalues) can differ in the last digits with the number of
# BLAS threads, which decides borderline cases such as the root pairing for sin(tau x)
# at d = 81. The paper's results were computed single-threaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from rootchoice.search import canonical, catalogue
from rootchoice.solvers import (QSPPACK_METHODS, locate, one_sided_exceeds_one, pennylane_phases,
                                pennylane_one_sided_phases, physical_from_wx, pyqsp_phases,
                                qsppack_phases)
from rootchoice.spectral import Target, mirror, representative
from rootchoice.targets import random_target, target

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "table1_solvers.json"
MATCH = 1e-5   # interior phase factors agree to this (mod pi) with a catalogue member


def targets() -> list[tuple[str, int, np.ndarray]]:
    cases = [(family, degree, target(family, degree))
             for family in ("threshold", "sin", "inverse", "arcsin", "amplification", "power")
             for degree in (9, 13, 17, 21)]
    cases += [(family, degree, target(family, degree))
              for family in ("cos", "gaussian", "window", "abs") for degree in (10, 14, 18)]
    cases += [(f"random {kind}", degree, random_target(degree, 0, kind))
              for degree in (9, 13, 17) for kind in ("white", "decay")]
    return cases


def root_flips(t: Target, choice: tuple[int, ...]) -> int:
    """Number of root groups in which a root choice differs from the canonical one
    (or from its mirror, whichever is closer: both give the same phase factors)."""
    reference = canonical(t)
    return min(sum(a != b for a, b in zip(choice, reference)),
               sum(a != b for a, b in zip(choice, mirror(reference, t.multiplicities))))


def classify(outputs, coefficients, t, members, canonical_index) -> dict:
    """Validate a solver's output and locate it in the catalogue."""
    if isinstance(outputs, str):
        return {"status": "failed", "detail": outputs[:300]}
    phases = next((p for p in (physical_from_wx(o, coefficients) for o in outputs) if p is not None), None)
    if phases is None:
        return {"status": "does not reproduce p"}
    j, distance = locate(phases, members)
    matched = distance < MATCH
    return {"status": "ok", "summed_phase": float(np.sum(np.abs(phases[::2]))),
            "match_distance": distance, "canonical": bool(matched and j == canonical_index),
            "root_flips": root_flips(t, members[j].choice) if matched else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qsppack", type=Path, default=ROOT / "third_party" / "QSPPACK")
    args = parser.parse_args()
    cases = targets()
    qsppack, commit = {}, None
    if (args.qsppack / "Solvers" / "Optimization" / "QSP_solver.m").exists():
        commit = subprocess.run(["git", "-C", str(args.qsppack), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or None
        qsppack = qsppack_phases(args.qsppack, cases)
    else:
        print(f"QSPPACK not found at {args.qsppack}: skipping its four methods")

    rows = []
    for name, degree, coefficients in cases:
        t = Target.from_chebyshev(coefficients)
        members, failed = catalogue(t)
        canonical_index = next(j for j, m in enumerate(members)
                               if representative(m.choice, t.multiplicities) == canonical(t))
        row = {"target": name, "degree": degree, "root_choices": len(members), "failed": failed,
               "solvers": {}}
        outputs = {**pyqsp_phases(coefficients), **pennylane_phases(coefficients)}
        for method in QSPPACK_METHODS:
            if (name, degree, method) in qsppack:
                raw = qsppack[(name, degree, method)]
                outputs[f"QSPPACK {method}"] = raw if isinstance(raw, str) else [raw]
        for solver, output in outputs.items():
            row["solvers"][solver] = classify(output, coefficients, t, members, canonical_index)
        # PennyLane's root finding: its own root choice for the one-sided extension.
        entry = row["solvers"]["PennyLane root-finding"]
        entry["one_sided_exceeds_one"] = one_sided_exceeds_one(coefficients)
        if entry["status"] == "ok":
            theirs = outputs["PennyLane root-finding"][0]
            mine = pennylane_one_sided_phases(coefficients)
            entry["one_sided_distance"] = float(np.max(np.abs(mine - theirs)))
            entry["canonical"] = entry["one_sided_distance"] < 1e-8
        rows.append(row)
        print(f"{name:14s} d={degree:2d} | " + ", ".join(
            f"{solver}: {'canonical' if s.get('canonical') else s['status'][:20]}"
            for solver, s in row["solvers"].items()), flush=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"qsppack_commit": commit, "targets": rows}, indent=1) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
