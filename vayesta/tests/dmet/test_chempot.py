from collections.abc import Callable

import pytest

from vayesta import dmet
from vayesta.tests import testsystems


def test_chempot_electron_number_within_tolerance() -> None:
    """Regression test: the chemical potential search stopped on a chemical potential change of
    max_elec_err * n(electrons), leaving electron number errors above that tolerance."""
    pytest.importorskip("cvxpy")
    mf = testsystems.h6_sto6g.rhf()
    emb = dmet.DMET(
        mf,
        solver="FCI",
        charge_consistent=False,
        bath_options=dict(bathtype="dmet"),
        oneshot=True,
        solver_options=dict(davidson_only=False, init_guess="mf"),
    )
    with emb.iao_fragmentation() as f:
        f.add_all_atomic_fragments()
    emb.kernel()
    # The fragments hold the results of the final chemical potential:
    nelec_hl = sum(x.get_nelectron_hl() for x in emb.get_fragments())
    assert abs(nelec_hl - mf.mol.nelectron) <= emb.opts.max_elec_err * mf.mol.nelectron


@pytest.fixture
def emb() -> dmet.RDMET:
    """DMET object for calling solve_chempot directly; max_elec_err * n(electrons) = 1e-4 for nelec_target=1."""
    pytest.importorskip("cvxpy")
    return dmet.DMET(testsystems.h6_sto6g.rhf(), solver="FCI", max_elec_err=1e-4)


def _record(electron_err: Callable[[float], float], calls: list[float]) -> Callable[[float], float]:
    """Wrap a model electron number error and record the chemical potentials it is evaluated at."""

    def recorded(cpt: float) -> float:
        calls.append(cpt)
        return electron_err(cpt)

    return recorded


@pytest.mark.parametrize("root", [0.10005, 0.09995], ids=["same-sign", "bracket"])
def test_chempot_within_tolerance_at_bracket_search(emb: dmet.RDMET, root: float) -> None:
    """The search stops at the first trial chemical potential of the bracket search, if it is within the tolerance.

    For root=0.10005 the error at the trial has the same sign as the initial one (no bracket yet); for root=0.09995
    it has the opposite sign (bracket found).
    """
    calls: list[float] = []
    cpt = emb.solve_chempot(_record(lambda c: c - root, calls), 0.0, nelec_target=1.0)
    assert cpt == pytest.approx(0.1)
    assert calls == [0.0, pytest.approx(0.1)]


def test_chempot_root_search_reuses_bracket(emb: dmet.RDMET) -> None:
    """The root search stops within the tolerance, without evaluating a chemical potential twice."""
    calls: list[float] = []
    cpt = emb.solve_chempot(_record(lambda c: c - 0.03, calls), 0.0, nelec_target=1.0)
    assert abs(cpt - 0.03) <= 1e-4
    # The fragments hold the results of the final chemical potential:
    assert calls[-1] == cpt
    assert len(set(calls)) == len(calls)


def test_chempot_discontinuous_electron_number(emb: dmet.RDMET, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the electron number jumps across the target, the search warns and evaluates the final chemical potential."""
    calls: list[float] = []
    warnings: list[str] = []
    monkeypatch.setattr(emb.log, "warning", lambda msg, *args: warnings.append(msg % args))
    cpt = emb.solve_chempot(_record(lambda c: -0.5 if c < 0.05 else 0.5, calls), 0.0, nelec_target=1.0)
    assert cpt == pytest.approx(0.05)
    assert calls[-1] == cpt
    assert len(warnings) == 1 and "above the tolerance" in warnings[0]
