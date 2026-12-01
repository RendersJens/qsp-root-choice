"""Theorem 1 and the tools of its proof, checked on every root choice of small targets."""
import math

import numpy as np
import pytest

from rootchoice.search import canonical, catalogue
from rootchoice.spectral import Target, mirror, representative
from rootchoice.targets import target
from rootchoice.theory import edge_identity_defect, edge_t, log_sine_product, mahler_measure, proxy

CASES = [("threshold", 13), ("inverse", 13), ("arcsin", 17), ("power", 13), ("sin", 9)]


@pytest.fixture(scope="module", params=CASES, ids=lambda case: f"{case[0]}-{case[1]}")
def case(request):
    t = Target.from_chebyshev(target(*request.param))
    members, failed = catalogue(t)
    assert failed == 0
    return t, members


def test_edge_identity_holds_for_every_root_choice(case):
    """prod_{0<j<d} |sin phi_j| = |c_d| cosh t."""
    t, members = case
    assert max(edge_identity_defect(t, m.choice, m.phases) for m in members) < 1e-6


def test_jensen_bound_with_equality_only_for_canonical(case):
    """|t| <= ln(2M/|c_d|), with equality for the canonical root choice and its mirror."""
    t, members = case
    bound = math.log(2 * mahler_measure(t.coefficients) / abs(t.coefficients[-1]))
    values = {representative(m.choice, t.multiplicities): abs(edge_t(t, m.choice)) for m in members}
    assert max(values.values()) <= bound * (1 + 1e-9)
    assert values[canonical(t)] == pytest.approx(bound, rel=1e-8)
    assert abs(edge_t(t, mirror(canonical(t), t.multiplicities))) == pytest.approx(bound, rel=1e-8)
    others = [v for key, v in values.items() if key != canonical(t)]
    assert max(others) < bound * (1 - 1e-6)


def test_canonical_maximizes_the_proxy(case):
    """Theorem 1: the canonical root choice has the largest geometric mean S of the charged sines."""
    t, members = case
    s = {representative(m.choice, t.multiplicities): proxy(m.phases) for m in members}
    assert s[canonical(t)] == pytest.approx(max(s.values()), rel=1e-9)


def test_charged_product_is_square_root_of_full_product(case):
    """At odd degree the palindrome pairs every charged factor with an equal uncharged one."""
    t, members = case
    m = (t.degree - 1) // 2
    for member in members:
        assert 2 * m * math.log(proxy(member.phases)) == pytest.approx(
            log_sine_product(member.phases), abs=1e-6)


def test_proxy_bounds_the_summed_phase(case):
    """S <= sin(C/m), equivalently C >= m arcsin S, by concavity of ln sin."""
    t, members = case
    m = (t.degree - 1) // 2
    for member in members:
        assert member.summed_phase >= m * math.asin(proxy(member.phases)) - 1e-12


def test_canonical_closed_form(case):
    """The canonical product of all sines is M + c_d^2 / (4M)."""
    t, members = case
    canonical_member = next(m for m in members if representative(m.choice, t.multiplicities) == canonical(t))
    big_m, c_d = mahler_measure(t.coefficients), abs(t.coefficients[-1])
    assert math.exp(log_sine_product(canonical_member.phases)) == pytest.approx(
        big_m + c_d ** 2 / (4 * big_m), rel=1e-4)
