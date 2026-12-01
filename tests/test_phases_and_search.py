"""Phase factors of root choices, the root-choice rules and the searches."""
import numpy as np
import pytest
from numpy.polynomial import chebyshev

from rootchoice.phases import offsets, phase_factors, qsp_matrix_element
from rootchoice.search import (alternation, best_of_probabilities, best_of_random, canonical,
                               catalogue, evaluate, exhaustive_search, expected_best_of,
                               greedy_search)
from rootchoice.spectral import Target, mirror
from rootchoice.targets import AMPLITUDE, ODD_FAMILIES, sup_norm, target


@pytest.mark.parametrize("family", ODD_FAMILIES)
def test_targets_are_odd_and_scaled(family):
    coefficients = target(family, 13)
    assert np.all(coefficients[0::2] == 0)
    assert sup_norm(coefficients) == pytest.approx(AMPLITUDE)


@pytest.mark.parametrize("family", ODD_FAMILIES)
def test_phase_factors_implement_the_target(family):
    """Re R = +-p, phi_0 = 0, and the interior phases are palindromic."""
    t = Target.from_chebyshev(target(family, 13))
    found = evaluate(t, alternation(t))
    x = np.linspace(-1, 1, 101)
    response = qsp_matrix_element(x, found.phases + offsets(t.degree))
    assert np.max(np.abs(response.real - found.sign * chebyshev.chebval(x, t.coefficients))) < 1e-7
    assert abs(found.phases[0]) < 1e-12
    interior = found.phases[1:-1]
    assert np.allclose(interior, interior[::-1], atol=1e-7)


def test_mirror_gives_the_same_phase_factors():
    t = Target.from_chebyshev(target("threshold", 13))
    choice = alternation(t)
    a = phase_factors(t, choice)
    b = phase_factors(t, mirror(choice, t.multiplicities))
    assert a.summed_phase == pytest.approx(b.summed_phase, abs=1e-9)


def test_searches_agree_with_the_catalogue():
    t = Target.from_chebyshev(target("inverse", 13))
    members, _ = catalogue(t)
    costs = [m.summed_phase for m in members]
    assert exhaustive_search(t).summed_phase == pytest.approx(min(costs))
    assert greedy_search(t).summed_phase <= evaluate(t, canonical(t)).summed_phase
    assert evaluate(t, canonical(t)).summed_phase == pytest.approx(max(costs))


def test_best_of_random_draws_from_the_catalogue():
    t = Target.from_chebyshev(target("arcsin", 13))
    found = best_of_random(t, 8, np.random.default_rng(1))
    assert len(found.costs) == 8 and found.best.summed_phase == min(found.costs)


def test_expected_best_of_matches_sampling():
    rng = np.random.default_rng(2)
    costs = rng.uniform(size=50)
    assert best_of_probabilities(costs, 8).sum() == pytest.approx(1)
    draws = rng.choice(costs, size=(200000, 8)).min(axis=1)
    assert expected_best_of(costs, 8) == pytest.approx(draws.mean(), abs=2e-3)
    assert expected_best_of(costs, 1) == pytest.approx(costs.mean())


def test_divide_and_conquer_inverts_the_element():
    from rootchoice.decomposition import divide_and_conquer
    from rootchoice.phases import unpeel
    t = Target.from_chebyshev(target("threshold", 21))
    g = t.complement(alternation(t))
    rebuilt_f, rebuilt_g = unpeel(divide_and_conquer(t.f, g))
    assert np.allclose(rebuilt_f, t.f, atol=1e-10) and np.allclose(rebuilt_g, g, atol=1e-10)


def test_divide_and_conquer_is_pyqsps_angseq():
    """The port has the same arithmetic as pyqsp 0.2.0, so both validate the same root choices."""
    pytest.importorskip("pyqsp")
    from pyqsp.LPoly import LAlg, LPoly
    from pyqsp.decomposition import angseq
    from rootchoice.decomposition import divide_and_conquer
    t = Target.from_chebyshev(target("sin", 41))
    g = t.complement(alternation(t))
    theirs = np.asarray(angseq(LAlg(LPoly(t.f, -t.degree), LPoly(g, -t.degree))), float)
    assert np.array_equal(divide_and_conquer(t.f, g), theirs)
