"""Which root choice do standard phase synthesis implementations return? (Table 1)

* pyqsp 0.2.0: ``method="laurent"`` (root finding) and ``method="sym_qsp"``
  (Newton on symmetric phases);
* PennyLane 0.45: ``qml.poly_to_angles(..., "QSP", angle_solver=...)`` with
  ``"root-finding"`` and ``"iterative"`` (L-BFGS on symmetric phases);
* QSPPACK (MATLAB, run under GNU Octave): ``FPI``, ``Newton``, ``LBFGS`` and
  ``INFFT``.

Each output is converted to the phase factors of the paper's circuit with
``physical_from_wx`` and located in the catalogue of root choices with
``locate``. PennyLane's root-finding solver uses a one-sided Laurent extension
of p instead; ``pennylane_one_sided_phases`` rebuilds its root choice.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
from numpy.polynomial import Polynomial, chebyshev

from .phases import PhaseFactors, offsets, qsp_matrix_element, wrap


def physical_from_wx(wx_phases, coefficients: np.ndarray, tolerance: float = 1e-6) -> np.ndarray | None:
    """Phase factors (phi_0 = 0) of W_x phases whose response has Re R = +-p, else None.

    Both the given order and its reversal are tried.
    """
    degree = len(coefficients) - 1
    x = np.linspace(-1, 1, 801)
    p = chebyshev.chebval(x, coefficients)
    for theta in (np.asarray(wx_phases, float), np.asarray(wx_phases, float)[::-1]):
        if len(theta) != degree + 1:
            continue
        response = qsp_matrix_element(x, theta).real
        if min(np.max(np.abs(response - p)), np.max(np.abs(response + p))) < tolerance:
            theta = theta.copy()
            transfer = -wrap(theta - offsets(degree))[0]
            theta[0] += transfer
            theta[-1] -= transfer
            return wrap(theta - offsets(degree))
    return None


def locate(phases: np.ndarray, members: list[PhaseFactors]) -> tuple[int, float]:
    """Index of the catalogue member with the same interior phase factors (mod pi,
    up to an overall sign and reversal), and the distance; below ~1e-6 is a match."""
    interior = np.asarray(phases)[1:-1]
    best, best_distance = -1, math.inf
    for j, member in enumerate(members):
        reference = member.phases[1:-1]
        for candidate in (reference, reference[::-1]):
            for sign in (1, -1):
                distance = float(np.max(np.abs(wrap(sign * interior - candidate)), initial=0))
                if distance < best_distance:
                    best, best_distance = j, distance
    return best, best_distance


def pyqsp_phases(coefficients: np.ndarray) -> dict:
    """W_x phases from pyqsp's two solvers (each a list of candidates), or an error text.

    sym_qsp fits Im <0|U|0>; removing pi/4 from both ends gives Re <0|U|0>.
    """
    from pyqsp.angle_sequence import QuantumSignalProcessingPhases

    out = {}
    try:
        out["pyqsp laurent"] = [np.asarray(QuantumSignalProcessingPhases(
            coefficients, eps=0.0, suc=1.0, signal_operator="Wx", method="laurent",
            tolerance=1e-6), float)]
    except Exception as error:  # noqa: BLE001 - a solver failure is a result
        out["pyqsp laurent"] = repr(error)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            full, _, _ = QuantumSignalProcessingPhases(coefficients, signal_operator="Wx",
                                                       method="sym_qsp", chebyshev_basis=True)
        out["pyqsp sym_qsp"] = [np.asarray(full, float), _shift_ends(full)]
    except Exception as error:  # noqa: BLE001
        out["pyqsp sym_qsp"] = repr(error)
    return out


def pennylane_phases(coefficients: np.ndarray) -> dict:
    """W_x phases from PennyLane's two solvers (with the pi/4 end shift), or an error text."""
    import pennylane as qml

    degree = len(coefficients) - 1
    monomial = chebyshev.cheb2poly(coefficients)
    monomial[(degree + 1) % 2::2] = 0.0
    out = {}
    for solver in ("root-finding", "iterative"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                angles = np.asarray(qml.poly_to_angles(monomial, "QSP", angle_solver=solver), float)
            out[f"PennyLane {solver}"] = [angles, _shift_ends(angles)]
        except Exception as error:  # noqa: BLE001
            out[f"PennyLane {solver}"] = repr(error)
    return out


def _shift_ends(angles) -> np.ndarray:
    shifted = np.array(angles, float)
    shifted[0] -= np.pi / 4
    shifted[-1] -= np.pi / 4
    return shifted


# ---------------------------------------------------------------- PennyLane's one-sided extension

def one_sided_extension(coefficients: np.ndarray) -> tuple[np.ndarray, int]:
    """PennyLane's polynomial: the parity-reduced Chebyshev coefficients as the
    coefficients of a one-sided polynomial in z, after zero padding."""
    degree = len(coefficients) - 1
    reduced = np.asarray(coefficients, float)[degree % 2::2]
    padding = (degree + 1) // 2
    return np.concatenate([np.zeros(padding), reduced]), padding


def one_sided_exceeds_one(coefficients: np.ndarray, points: int = 4096) -> bool:
    """Whether the one-sided extension exceeds 1 on the unit circle, so that no
    complementary polynomial exists."""
    padded, padding = one_sided_extension(coefficients)
    z = np.exp(2j * np.pi * np.arange(points) / points)
    return bool(np.max(np.abs(Polynomial(padded[padding:])(z))) > 1)


def pennylane_one_sided_phases(coefficients: np.ndarray) -> np.ndarray:
    """The phases of PennyLane's root choice for its one-sided extension.

    PennyLane factors z^m - p(z) p~(z) and builds Q from every root inside the
    unit circle (the mirror of the canonical choice in this variable), then
    strips layers with RY rotations. Raises ArithmeticError if roots lie on or
    near the unit circle (the extension then exceeds 1 there).
    """
    padded, padding = one_sided_extension(coefficients)
    padded = padded * (1 - 1e-12)
    reduced = padded[padding:]
    m = len(reduced) - 1
    spectral = Polynomial.basis(m) - Polynomial(reduced) * Polynomial(reduced[::-1])
    inside = [r for r in spectral.roots() if abs(r) < 1 - 1e-8]
    if len(inside) != m:
        raise ArithmeticError("roots on or near the unit circle")
    outside = [1 / np.conj(r) for r in inside]
    scale = np.sqrt(abs(spectral.coef[-1] * np.prod(outside)))
    q = np.real_if_close(scale * Polynomial.fromroots(inside).coef, tol=1e6)
    if np.iscomplexobj(q):
        raise ArithmeticError("complement not real")
    matrix = np.array([padded, np.concatenate([np.zeros(padding), q])], dtype=float)
    angles = np.zeros(matrix.shape[1])
    for k in range(matrix.shape[1] - 1, -1, -1):
        a, b = matrix[:, k]
        angles[k] = np.arctan2(b, a)
        c, s = np.cos(angles[k]), np.sin(angles[k])
        rotated = np.array([[c, s], [-s, c]]) @ matrix
        matrix = np.array([rotated[0][1:k + 1], rotated[1][0:k]])
    return angles


# ---------------------------------------------------------------- QSPPACK under GNU Octave

QSPPACK_METHODS = ("FPI", "Newton", "LBFGS", "INFFT")

_OCTAVE_DRIVER = r"""
addpath('{solvers}');
coef = [{coefficients}]';
opts = struct('criteria', 1e-12, 'useReal', true, 'targetPre', true, ...
              'method', '{method}', 'typePhi', 'full', 'maxiter', 5e4);
fout = fopen('{output}', 'w');
try
  phi = QSP_solver(coef, {parity}, opts);
  fprintf(fout, 'ok'); fprintf(fout, ' %.17g', phi); fprintf(fout, '\n');
catch err
  fprintf(fout, 'fail %s\n', strrep(err.message, sprintf('\n'), ' '));
end
fclose(fout);
"""


def octave() -> str:
    for candidate in ("octave-cli", "octave"):
        if shutil.which(candidate):
            return shutil.which(candidate)
    raise RuntimeError("GNU Octave not found")


def qsppack_phases(qsppack: Path, cases: list[tuple[str, int, np.ndarray]],
                   timeout: float = 600, workers: int = 4) -> dict:
    """W_x phases from QSPPACK's four methods: {(name, degree, method): phases or error text}.

    QSPPACK solves for Re <0|U|0> = p (``targetPre``) with symmetric phases. Each
    target and method runs in its own Octave process with a time limit, so one
    solver that does not converge cannot hold up the others. QSPPACK's
    ``startup.m`` is not run (it calls ``savepath``); the solver folder is added
    for each process only.
    """
    from concurrent.futures import ThreadPoolExecutor

    solvers = Path(qsppack).resolve() / "Solvers" / "Optimization"
    if not (solvers / "QSP_solver.m").exists():
        raise FileNotFoundError(f"QSPPACK not found at {qsppack}")
    # Octave runs with its default BLAS threading, not the single thread of the run scripts.
    environment = {k: v for k, v in os.environ.items()
                   if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}

    def solve(name, degree, coefficients, method):
        reduced = np.asarray(coefficients)[degree % 2::2]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "driver.m").write_text(_OCTAVE_DRIVER.format(
                solvers=solvers.as_posix(), coefficients=" ".join(f"{c:.17g}" for c in reduced),
                method=method, parity=degree % 2, output=(folder / "output.txt").as_posix()))
            try:
                subprocess.run([octave(), "--no-gui", "--quiet", "--no-init-file", str(folder / "driver.m")],
                               check=True, cwd=folder, timeout=timeout, capture_output=True, env=environment)
            except subprocess.TimeoutExpired:
                return f"no result within {timeout:g} s"
            fields = (folder / "output.txt").read_text().split()
            return np.array(fields[1:], float) if fields[0] == "ok" else " ".join(fields[1:])

    jobs = [(name, degree, coefficients, method) for name, degree, coefficients in cases
            for method in QSPPACK_METHODS]
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda job: solve(*job), jobs)
        return {(name, degree, method): result
                for (name, degree, _, method), result in zip(jobs, results)}
