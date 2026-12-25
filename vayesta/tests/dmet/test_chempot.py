import logging
from collections.abc import Callable

import pytest

from vayesta import dmet
from vayesta.tests import testsystems


def test_chempot_electron_number_within_tolerance() -> None:
    """Regression test: the chemical potential search stopped on a chemical potential change of
    nelec_tol * n(electrons), leaving electron number errors above that tolerance."""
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
    assert abs(nelec_hl - mf.mol.nelectron) <= emb.opts.nelec_tol * mf.mol.nelectron


class ModelSearch:
    """Calls solve_chempot with a model function for the electron number error, and records the evaluations."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **options: float | None) -> None:
        self.emb = dmet.DMET(testsystems.h6_sto6g.rhf(), solver="FCI", **options)
        self.calls: list[float] = []
        self.warnings: list[str] = []
        monkeypatch.setattr(self.emb.log, "warning", lambda msg, *args: self.warnings.append(msg % args))

    def solve(self, electron_err: Callable[[float], float], cpt: float = 0.0) -> float:
        def recorded(x: float) -> float:
            self.calls.append(x)
            return electron_err(x)

        # With nelec_target=1, nelec_tol is the absolute tolerance:
        cpt = self.emb.solve_chempot(recorded, cpt, nelec_target=1.0)
        # The fragments hold the results of the final chemical potential:
        assert self.calls[-1] == cpt
        # Only the final chemical potential might be evaluated a second time:
        assert len(set(self.calls[:-1])) == len(self.calls[:-1])
        return cpt


@pytest.mark.parametrize("slope", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("root", [2e-5, 0.03, 0.10005, 0.7, -0.3])
@pytest.mark.parametrize(
    "nelec_tol, chempot_tol", [(1e-4, 1e-4), (1e-8, 1e-4), (1e-4, 1e-8), (1e-4, None), (None, 1e-4)]
)
def test_chempot_fulfills_tolerances(
    monkeypatch: pytest.MonkeyPatch, nelec_tol: float | None, chempot_tol: float | None, root: float, slope: float
) -> None:
    """The result fulfills both tolerances, also if the electron number barely depends on the chemical potential."""
    search = ModelSearch(monkeypatch, nelec_tol=nelec_tol, chempot_tol=chempot_tol)

    def electron_err(cpt: float) -> float:
        # A cubic term, such that the search is not exact after a single linear interpolation:
        return slope * ((cpt - root) + 2 * (cpt - root) ** 3)

    cpt = search.solve(electron_err)
    if nelec_tol is not None:
        assert abs(electron_err(cpt)) <= nelec_tol
    if chempot_tol is not None:
        assert abs(cpt - root) <= chempot_tol
    assert not search.warnings


def test_chempot_unchanged_if_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    """The initial chemical potential is kept if it fulfills both tolerances, for a stable self-consistency."""
    search = ModelSearch(monkeypatch, nelec_tol=1e-4, chempot_tol=1e-4)
    assert search.solve(lambda cpt: cpt - 0.30002, cpt=0.3) == 0.3
    assert len(search.calls) == 3


def test_chempot_flat_electron_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """The initial chemical potential is kept if the electron number is within the tolerance, but has no root."""
    search = ModelSearch(monkeypatch, nelec_tol=1e-4, chempot_tol=1e-4)
    assert search.solve(lambda cpt: 1e-6, cpt=0.3) == 0.3
    assert len(search.warnings) == 1 and "within the tolerance for chemical potentials from" in search.warnings[0]


def test_chempot_discontinuous_electron_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the electron number jumps across the target, the search warns that it did not reach the tolerance."""
    search = ModelSearch(monkeypatch, nelec_tol=1e-4, chempot_tol=1e-4)
    cpt = search.solve(lambda cpt: -0.5 if cpt < 0.0371 else 0.5)
    assert cpt == pytest.approx(0.0371, abs=1e-7)
    assert len(search.warnings) == 1 and "above the tolerance" in search.warnings[0]


def test_chempot_without_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search raises an error, if the electron number is not within the tolerance for any chemical potential."""
    search = ModelSearch(monkeypatch, nelec_tol=1e-4, chempot_tol=1e-4)
    with pytest.raises(RuntimeError, match="Could not find chemical potential bracket"):
        search.solve(lambda cpt: 0.1)


def test_chempot_tolerance_options(caplog: pytest.LogCaptureFixture) -> None:
    """One of the tolerances has to be set; max_elec_err is a deprecated name of nelec_tol."""
    mf = testsystems.h6_sto6g.rhf()
    with pytest.raises(ValueError, match="cannot both be None"):
        dmet.DMET(mf, nelec_tol=None, chempot_tol=None)
    with caplog.at_level(logging.WARNING):
        emb = dmet.DMET(mf, max_elec_err=1e-6)
    assert emb.opts.nelec_tol == 1e-6
    assert "max_elec_err is deprecated" in caplog.text
