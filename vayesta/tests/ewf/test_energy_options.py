from typing import Any, NoReturn

import numpy as np
import pyscf.ao2mo
import pytest

import vayesta.ewf
import vayesta.ewf.ewf
from vayesta.tests import testsystems
from vayesta.tests.common import assert_allclose


@pytest.fixture(scope="module")
def emb_rhf_full_bath() -> vayesta.ewf.REWF:
    """Full-bath EWF-CCSD of water, with Lambda-amplitudes."""
    emb = vayesta.ewf.EWF(
        testsystems.water_631g.rhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(solve_lambda=True, conv_tol=1e-10, conv_tol_normt=1e-8),
    )
    emb.kernel()
    return emb


def _no_recalculation(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("Fragment (T) energy recalculated")


def test_fragment_ccsd_t_energy_rhf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: `calc_e_ccsd_t_corr=True` raised a TypeError in the fragment kernel."""
    emb = vayesta.ewf.EWF(
        testsystems.water_sto3g.rhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(conv_tol=1e-10, conv_tol_normt=1e-8),
        calc_e_ccsd_t_corr=True,
    )
    emb.kernel()
    e_ref = testsystems.water_sto3g.rccsd().ccsd_t()
    e_t = sum(x.symmetry_factor * x.results.e_corr_ccsd_t for x in emb.get_fragments(sym_parent=None))
    # With a full bath, the fragment contributions add up to the (T) correction of the full system:
    assert_allclose(e_t, e_ref)
    # get_ccsd_t_corr_energy reuses the stored fragment energies:
    with monkeypatch.context() as m:
        m.setattr(vayesta.ewf.ewf, "calc_fragment_ccsd_t_energy", _no_recalculation)
        assert_allclose(emb.get_ccsd_t_corr_energy(), e_ref)
    # ...and calculates them for other options (with a full bath, the global and the cluster T1 are equal):
    assert_allclose(emb.get_ccsd_t_corr_energy(global_t1=True), e_ref)


def test_fragment_ccsd_t_energy_uhf() -> None:
    """Regression test: `calc_e_ccsd_t_corr=True` raised a TypeError in the fragment kernel (UHF)."""
    emb = vayesta.ewf.EWF(
        testsystems.water_cation_sto3g.uhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(conv_tol=1e-10, conv_tol_normt=1e-8),
        calc_e_ccsd_t_corr=True,
    )
    emb.kernel()
    e_ref = testsystems.water_cation_sto3g.uccsd().ccsd_t()
    e_t = sum(x.symmetry_factor * x.results.e_corr_ccsd_t for x in emb.get_fragments(sym_parent=None))
    assert_allclose(e_t, e_ref)


def _rhf_ccsd_energy_t_as_lambda() -> float:
    """Total energy of the CCSD density matrices of water, with the T-amplitudes in place of the Lambda-amplitudes."""
    cc = testsystems.water_631g.rccsd()
    mf, mo = cc._scf, cc.mo_coeff
    dm1 = cc.make_rdm1(t1=cc.t1, t2=cc.t2, l1=cc.t1, l2=cc.t2)
    dm2 = cc.make_rdm2(t1=cc.t1, t2=cc.t2, l1=cc.t1, l2=cc.t2)
    nmo = mo.shape[-1]
    h1e = mo.T @ mf.get_hcore() @ mo
    eri = pyscf.ao2mo.restore(1, pyscf.ao2mo.kernel(mf.mol, mo), nmo)
    return np.einsum("pq,pq->", h1e, dm1) + np.einsum("pqrs,pqrs->", eri, dm2) / 2 + mf.energy_nuc()


def test_dm_t2only_energy(emb_rhf_full_bath: vayesta.ewf.REWF) -> None:
    """Regression test: the 1-DM part of functional='dm-t2only' used the Lambda- instead of the T-amplitudes.

    With a full bath, the T-amplitudes solve the CCSD equations, so that the energy of the CCSD density matrices is
    the CCSD energy for T and for Lambda alike: this test detects a mix of both in the 1-DM and 2-DM parts, which
    test_dm_energy_with_stored_cumulant complements with a finite bath.
    """
    emb = emb_rhf_full_bath
    e_ref = _rhf_ccsd_energy_t_as_lambda()
    assert_allclose(emb.e_mf + emb.get_e_corr(functional="dm-t2only"), e_ref)
    assert_allclose(emb.get_dm_energy(t_as_lambda=True), e_ref)
    # Without t_as_lambda, the Lambda-amplitudes are used in both parts:
    e_ref = testsystems.water_631g.rccsd().e_tot
    assert_allclose(emb.get_dm_energy(), e_ref)


def test_dm_energy_with_stored_cumulant() -> None:
    """Regression test: with calc_e_dm_corr=True, the fragment kernels stored the cumulant energy with Lambda, which
    was then reused for t_as_lambda=True.

    With a finite bath, the energies with T in place of Lambda and with Lambda differ, unlike with a full bath.
    """
    mf = testsystems.water_631g.rhf()
    opts = dict(bath_options=dict(threshold=1e-4), solver_options=dict(solve_lambda=True))
    e_dm = {}
    for t_as_lambda in (False, True):
        for calc_e_dm_corr in (False, True):
            emb = vayesta.ewf.EWF(mf, t_as_lambda=t_as_lambda, calc_e_dm_corr=calc_e_dm_corr, **opts)
            emb.kernel()
            assert all((x.results.e_corr_dm2cumulant is not None) == calc_e_dm_corr for x in emb.fragments)
            e_dm[t_as_lambda, calc_e_dm_corr] = emb.get_dm_energy()
        # The stored cumulant energy equals the recalculated one:
        assert_allclose(e_dm[t_as_lambda, True], e_dm[t_as_lambda, False])
    assert abs(e_dm[True, False] - e_dm[False, False]) > 1e-5


@pytest.mark.parametrize("option_on", ["embedding", "fragment"])
@pytest.mark.parametrize("calc_e_dm_corr", [False, True])
@pytest.mark.parametrize("spinsym", ["rhf", "uhf"])
def test_dm_energy_same_amplitudes_in_1dm_and_2dm(spinsym: str, calc_e_dm_corr: bool, option_on: str) -> None:
    """The 1-DM and 2-DM parts of the energy use the same amplitudes in place of Lambda, for each fragment.

    With a full bath, the T-amplitudes solve the CCSD equations, so that the energy is the CCSD energy for any choice
    of Lambda, as long as it is the same in both parts.
    """
    if spinsym == "rhf":
        mf, cc = testsystems.water_sto3g.rhf(), testsystems.water_sto3g.rccsd()
    else:
        mf, cc = testsystems.water_cation_sto3g.uhf(), testsystems.water_cation_sto3g.uccsd()
    emb = vayesta.ewf.EWF(
        mf,
        bath_options=dict(bathtype="full"),
        solver_options=dict(solve_lambda=True, conv_tol=1e-10, conv_tol_normt=1e-8),
        calc_e_dm_corr=calc_e_dm_corr,
        t_as_lambda=(option_on == "embedding"),
    )
    with emb.iao_fragmentation() as f:
        f.add_atomic_fragment(0, t_as_lambda=True)
        f.add_atomic_fragment([1, 2])
    emb.kernel()
    e_ref = cc.e_corr
    for t_as_lambda in (None, False, True):
        assert_allclose(emb.get_dm_corr_energy(t_as_lambda=t_as_lambda), e_ref)


def test_make_rdm1_t_as_lambda_option_rhf() -> None:
    """Regression test: with the option t_as_lambda=True, make_rdm1 used T1 for Lambda1, but still used Lambda2."""
    cc = testsystems.water_631g.rccsd()
    emb = vayesta.ewf.EWF(
        testsystems.water_631g.rhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(solve_lambda=True, conv_tol=1e-10, conv_tol_normt=1e-8),
        t_as_lambda=True,
    )
    emb.kernel()
    dm1_ref = cc.make_rdm1(t1=cc.t1, t2=cc.t2, l1=cc.t1, l2=cc.t2)
    # The density matrices with T in place of Lambda and with Lambda differ, also with a full bath:
    assert abs(dm1_ref - cc.make_rdm1()).max() > 1e-5
    assert_allclose(emb.make_rdm1(), dm1_ref)


def test_ccsd_t_energy_sym_factor() -> None:
    """Regression test: the (T) energy ignored the sym_factor of the fragments."""
    mf = testsystems.water_sto3g.rhf()
    emb = vayesta.ewf.EWF(
        mf, bath_options=dict(bathtype="full"), solver_options=dict(conv_tol=1e-10, conv_tol_normt=1e-8)
    )
    with emb.iao_fragmentation() as f:
        f.add_atomic_fragment(0)
        # The two hydrogen atoms of water are equivalent:
        f.add_atomic_fragment(1, sym_factor=2)
    emb.kernel()
    e_ref = testsystems.water_sto3g.rccsd().ccsd_t()
    assert_allclose(emb.get_ccsd_t_corr_energy(), e_ref)
