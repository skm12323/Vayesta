import dataclasses
from collections.abc import Callable
from timeit import default_timer as timer

import numpy as np
import scipy

from vayesta.core.qemb import Embedding
from vayesta.core.util import break_into_lines, time_string
from vayesta.dmet.fragment import DMETFragment, DMETFragmentExit

from vayesta.dmet.sdp_sc import perform_SDP_fit
from vayesta.dmet.updates import MixUpdate, DIISUpdate


class _ChempotFound(Exception):
    """Raised to stop the root search for the chemical potential, once it is converged."""


@dataclasses.dataclass
class Options(Embedding.Options):
    """Options for DMET calculations."""

    iao_minao: str = "auto"  # Minimal basis for IAOs
    dm_with_frozen: bool = False  # Add frozen parts to cluster DMs
    # -- Self-consistency
    maxiter: int = 30
    charge_consistent: bool = True
    # Global chemical potential; it is converged if both tolerances are fulfilled. One of them can be set to None:
    nelec_tol: float | None = 1e-4  # Tolerance for the error of the electron number, relative to the electron number
    chempot_tol: float | None = 1e-4  # Tolerance for the chemical potential (in Hartree)
    max_elec_err: float | None = None  # Deprecated, use nelec_tol
    conv_tol: float = 1e-6
    diis: bool = True
    mixing_param: float = 0.5
    mixing_variable: str = "hl rdm"
    oneshot: bool = False
    # --- Solver options
    solver_options: dict = Embedding.Options.change_dict_defaults(
        "solver_options",
        # CCSD
        solve_lambda=True,
    )


@dataclasses.dataclass
class DMETResults:
    cluster_sizes: np.ndarray = None
    e_corr: float = None


class DMET(Embedding):
    Fragment = DMETFragment
    Options = Options

    def __init__(self, mf, solver="CCSD", log=None, **kwargs):
        t_start = timer()
        # If we're running in oneshot mode will only do a single iteration, regardless of this setting, but good to have
        # consistent settings.
        if kwargs.get("oneshot", False):
            kwargs["maxiter"] = 1

        super().__init__(mf, solver=solver, log=log, **kwargs)

        if self.opts.max_elec_err is not None:
            self.log.warning("max_elec_err is deprecated; use nelec_tol instead.")
            self.opts.nelec_tol = self.opts.max_elec_err
        if self.opts.nelec_tol is None and self.opts.chempot_tol is None:
            raise ValueError("nelec_tol and chempot_tol cannot both be None.")

        self.log.info("Parameters of %s:", self.__class__.__name__)
        self.log.info(break_into_lines(str(self.opts), newline="\n    "))

        # --- Check input
        if not mf.converged:
            self.log.error("Mean-field calculation not converged.")

        self.vcorr = None

        self.iteration = 0
        self.cluster_results = {}
        self.results = []
        self.e_dmet = self.e_mf - self.mf.energy_nuc()

        self.log.timing("Time for DMET setup: %s", time_string(timer() - t_start))

    @property
    def e_tot(self):
        return self.e_mf + self.e_corr

    def __repr__(self):
        keys = ["mf", "solver"]
        fmt = ("%s(" + len(keys) * "%s: %r, ")[:-2] + ")"
        values = [self.__dict__[k] for k in keys]
        return fmt % (self.__class__.__name__, *[x for y in zip(keys, values) for x in y])

    def kernel(self):
        """Run DMET calculation."""
        t_start = timer()

        if self.nfrag == 0:
            raise ValueError("No fragments defined for calculation.")

        maxiter = self.opts.maxiter
        # View this as a single number for now.
        if self.opts.bath_options["bathtype"] == "mp2" and maxiter > 1:
            raise NotImplementedError(
                "MP2 bath calculation is currently ignoring the correlation potential, so does"
                " not work properly for self-consistent calculations."
            )

        fock = self.get_fock()
        if self.vcorr is None:
            self.vcorr = np.zeros((self.nao,) * 2)
        else:
            self.log.info("Starting from previous correlation potential.")

        cpt = 0.0
        mf = self.mf

        sym_parents = self.get_symmetry_parent_fragments()
        sym_children = self.get_symmetry_child_fragments()
        nsym = [len(x) + 1 for x in sym_children]

        if not self.opts.mixing_variable == "hl rdm":
            raise ValueError("Only DIIS extrapolation of the high-level rdms is current implemented.")

        if self.opts.diis:
            self.updater = DIISUpdate()
        else:
            self.updater = MixUpdate(self.opts.mixing_param)
        self.converged = False
        for iteration in range(1, maxiter + 1):
            self.iteration = iteration
            self.log.info("Now running iteration %2d", iteration)
            self.log.info("------------------------")
            if iteration > 1:
                self.reset()
                # For first iteration want to run on provided mean-field state.
                mo_energy, mo_coeff = self.mf.eig(fock + self.vcorr, self.get_ovlp())
                self.update_mf(mo_coeff, mo_energy)

                if self.opts.charge_consistent:
                    fock = self.get_fock()
            # Need to optimise a global chemical potential to ensure electron number is converged.
            nelec_mf = self._check_fragment_nelectron()
            if type(nelec_mf) == tuple:
                nelec_mf = sum(nelec_mf)

            for f in self.get_fragments(sym_parent=None):
                f.make_bath()
                f.make_cluster()
            self.build_screened_eris()

            def electron_err(cpt, construct_bath=False):
                err = self.calc_electron_number_defect(cpt, nelec_mf, sym_parents, nsym, construct_bath)
                return err

            err = electron_err(cpt, construct_bath=not self.opts.screening)
            cpt = self.solve_chempot(electron_err, cpt, nelec_mf, err=err)

            e1, e2, emf = 0.0, 0.0, 0.0
            for x, frag in enumerate(sym_parents):
                e1_contrib, e2_contrib = frag.results.e1, frag.results.e2
                e1 += e1_contrib * nsym[x]
                e2 += e2_contrib * nsym[x]
                emf += frag.get_fragment_mf_energy() * nsym[x]
                # print(e1 + e2, e1, e2)
                # print(frag.get_fragment_dmet_energy())
            self.e_corr = e1 + e2 - emf
            self.log.info("Total DMET energy {:8.4f}".format(self.e_tot))
            self.log.info("Energy Contributions: 1-body={:8.4f}, 2-body={:8.4f}".format(e1, e2))
            if self.opts.oneshot:
                break
            curr_rdms, delta_rdms = self.updater.update(self.hl_rdms)
            self.log.info("Change in high-level RDMs: {:6.4e}".format(delta_rdms))
            vcorr_new = self.update_vcorr(fock, curr_rdms)
            delta = sum((vcorr_new - self.vcorr).reshape(-1) ** 2) ** (0.5)
            self.log.info("Delta Vcorr {:6.4e}".format(delta))
            if delta < self.opts.conv_tol:
                self.converged = True
                self.log.info("DMET converged after %d iterations" % iteration)
                break
            self.vcorr = vcorr_new
        else:
            self.log.error("Self-consistency not reached in {} iterations.".format(maxiter))

        self.print_results()

        self.log.info("Total wall time:  %s", time_string(timer() - t_start))
        self.log.info("All done.")

    def solve_chempot(
        self,
        electron_err: Callable[[float], float],
        cpt: float,
        nelec_target: float,
        err: float | None = None,
        maxtry: int = 10,
    ) -> float:
        """Optimize the global chemical potential, such that the high-level electron number matches the target.

        The chemical potential is converged, if the error of the electron number is within `nelec_tol * nelec_target`
        and the root is known to be within `chempot_tol`, i.e. bracketed by two chemical potentials which are not
        further apart. The second condition matters if the electron number barely depends on the chemical potential.
        A tolerance which is None is not checked.

        Parameters
        ----------
        electron_err : callable
            Returns the deviation of the high-level electron number from the target for a given chemical potential
            (positive if there are excess electrons at the high level, negative if there are too few).
        cpt : float
            Initial chemical potential.
        nelec_target : float
            Target number of electrons.
        err : float, optional
            Electron number error at the initial chemical potential, if already known.
        maxtry : int, optional
            Maximum number of increases of the chemical potential step when searching for a bracket of the root.

        Returns
        -------
        cpt : float
            Optimized chemical potential. The fragments hold the results for this chemical potential.
        """
        nelec_tol = None if self.opts.nelec_tol is None else self.opts.nelec_tol * nelec_target
        chempot_tol = self.opts.chempot_tol

        # Electron number errors of all evaluated chemical potentials; the fragments hold the results of the last one:
        errs: dict[float, float] = {}
        last_cpt = cpt

        def evaluate(x: float) -> float:
            nonlocal last_cpt
            if x not in errs:
                last_cpt = x
                errs[x] = electron_err(x)
            return errs[x]

        def within_nelec_tol(x: float) -> bool:
            return nelec_tol is not None and abs(errs[x]) <= nelec_tol

        def finalize(x: float) -> float:
            if x != last_cpt:
                electron_err(x)
            self.log.info("Converged chemical potential: %6.4e", x)
            return x

        if err is not None:
            errs[cpt] = err
        err = evaluate(cpt)
        # An error at the level of the rounding error does not contain information on the position of the root.
        if abs(err) <= 1e-12 * nelec_target or (chempot_tol is None and within_nelec_tol(cpt)):
            self.log.info("Previous chemical potential still suitable")
            return cpt

        # Need to find chemical potential bracket.
        # Error is positive if excess electrons at high-level, and negative if too few electrons at high-level.
        # Changing chemical potential should introduce a similar change in high-level electron number, so we want
        # our new chemical potential to be shifted in the opposite direction as electron error.
        # If the electron number is converged already, check first if the root is within the tolerance as well.
        step = chempot_tol / 2 if (chempot_tol is not None and within_nelec_tol(cpt)) else 0.1
        for _ in range(maxtry + 1):
            new_cpt = cpt - np.sign(err) * step
            try:
                new_err = evaluate(new_cpt)
            except np.linalg.LinAlgError:
                if "CCSD" not in str(self.solver).upper():
                    raise
                self.log.info("Caught DIIS error in CCSD; trying smaller chemical potential deviation.")
                step *= 3 / 4
                continue
            if err * new_err <= 0:  # Errors of different sign bracket the root.
                break
            if chempot_tol is None and within_nelec_tol(new_cpt):
                return finalize(new_cpt)
            # Flat electron number, which does not determine the chemical potential: give up after 1 Hartree.
            if step > 1 and within_nelec_tol(cpt) and within_nelec_tol(new_cpt):
                self.log.warning(
                    "Electron number is within the tolerance for chemical potentials from %6.4e to %6.4e; using %6.4e.",
                    *sorted([cpt, new_cpt]),
                    cpt,
                )
                return finalize(cpt)
            step = max(2 * step, 0.1)
        else:
            raise RuntimeError("Could not find chemical potential bracket in %d attempts." % maxtry)

        # If we've got to here we've found a bracket.
        lo, hi = sorted([cpt, new_cpt])

        def get_best() -> float:
            """End of the bracket with the smaller electron number error."""
            return min(lo, hi, key=lambda x: abs(errs[x]))

        def converged() -> bool:
            if chempot_tol is not None and hi - lo > chempot_tol:
                return False
            return nelec_tol is None or within_nelec_tol(get_best())

        if converged():
            # Prefer the initial chemical potential, such that it does not change in a converged self-consistency:
            return finalize(cpt if within_nelec_tol(cpt) else get_best())

        def search(x: float) -> float:
            nonlocal lo, hi
            is_new = x not in errs
            x_err = evaluate(x)
            if x_err * errs[lo] > 0:
                lo = max(lo, x)
            else:
                hi = min(hi, x)
            if is_new and converged():
                raise _ChempotFound
            return x_err

        # Converge the chemical potential first, and continue only if the electron number requires it. For the latter,
        # resolve a slope of up to 1e4 electrons per Hartree; steeper changes are treated as discontinuities.
        xtols = [chempot_tol] if chempot_tol is not None else []
        if nelec_tol is not None:
            xtols.append(max(1e-4 * nelec_tol, 2e-12))
        for xtol in xtols:
            try:
                cpt = scipy.optimize.brentq(search, a=lo, b=hi, xtol=xtol)
            except _ChempotFound:
                return finalize(get_best())
            if nelec_tol is None or within_nelec_tol(cpt):
                return finalize(cpt)
        self.log.warning(
            "Chemical potential converged to %6.4e, but the electron number error %.3e is above the tolerance %.3e.",
            cpt,
            errs[cpt],
            nelec_tol,
        )
        return finalize(cpt)

    def calc_electron_number_defect(self, chempot, nelec_target, parent_fragments, nsym, construct_bath=True):
        self.log.info("Running chemical potential={:8.6e}".format(chempot))

        nelec_hl = 0.0
        exit = False
        for x, frag in enumerate(parent_fragments):
            msg = "Now running %s" % (frag)
            self.log.info(msg)
            self.log.info(len(msg) * "-")
            self.log.changeIndentLevel(1)
            try:
                result = frag.kernel(construct_bath=construct_bath, chempot=chempot)
            except DMETFragmentExit as e:
                exit = True
                self.log.info("Exiting %s", frag)
                self.log.changeIndentLevel(-1)
                raise e
            self.cluster_results[frag.id] = result
            self.log.changeIndentLevel(-1)
            if exit:
                break
            # Project rdm into fragment space; currently in cluster canonical orbitals.
            nelec_hl += frag.get_nelectron_hl() * nsym[x]

        self.hl_rdms = [f.get_frag_hl_dm() for f in parent_fragments]
        self.log.info(
            "Chemical Potential {:8.6e} gives Total electron deviation {:6.4e}".format(chempot, nelec_hl - nelec_target)
        )
        return nelec_hl - nelec_target

    def update_vcorr(self, fock, curr_rdms):
        # Now for the DMET self-consistency!
        self.log.info("Now running DMET correlation potential fitting")
        # Note that we want the total number of electrons, not just in fragments, and that this treats different spin
        # channels separately; for RHF the resultant problems are identical and so can just be solved once.
        # As such need to use the spin-dm, rather than spatial.
        vcorr_new = perform_SDP_fit(
            self.mol.nelec[0], fock, self.get_impurity_coeffs(), [x / 2 for x in curr_rdms], self.get_ovlp(), self.log
        )
        return vcorr_new

    def get_impurity_coeffs(self):
        sym_parents = self.get_symmetry_parent_fragments()
        sym_children = self.get_symmetry_child_fragments()

        return [[parent.c_frag] + [c.c_frag for c in children] for (parent, children) in zip(sym_parents, sym_children)]

    def print_results(self):  # , results):
        self.log.info("Energies")
        self.log.info("========")
        fmt = "%-20s %+16.8f Ha"
        # for i, frag in enumerate(self.loop()):
        #    e_corr = results["e_corr"][i]
        #    self.log.output(fmt, 'E(corr)[' + frag.trimmed_name() + ']=', e_corr)
        self.log.output(fmt, "E(corr)=", self.e_corr)
        self.log.output(fmt, "E(MF)=", self.e_mf)
        self.log.output(fmt, "E(nuc)=", self.mol.energy_nuc())
        self.log.output(fmt, "E(tot)=", self.e_tot)

    def print_clusters(self):
        """Print fragments of calculations."""
        self.log.info("%3s  %20s  %8s  %4s", "ID", "Name", "Solver", "Size")
        for frag in self.loop():
            self.log.info("%3d  %20s  %8s  %4d", frag.id, frag.name, frag.solver, frag.size)

    def make_rdm1(self, *args, **kwargs):
        return self.make_rdm1_demo(*args, **kwargs)

    def make_rdm2(self, *args, **kwargs):
        return self.make_rdm2_demo(*args, **kwargs)

    def get_corrfunc(self, kind, dm1=None, dm2=None, **kwargs):
        if dm1 is None:
            dm1 = self.make_rdm1()
        if dm2 is None:
            dm2 = self.make_rdm2()
        return super().get_corrfunc(kind, dm1=dm1, dm2=dm2, **kwargs)


DMET.make_rdm1.__doc__ = DMET.make_rdm1_demo.__doc__
DMET.make_rdm2.__doc__ = DMET.make_rdm2_demo.__doc__

RDMET = DMET
