"""
Newton-Krylov (hookstep) solver for exact coherent states: equilibria (EQ),
travelling waves (TW), periodic orbits (PO) and relative periodic orbits (RPO).

Unknowns
--------
    xi = [x, (Tp), (ax), (ay), (az)]
x is the flattened flow state (model.get_state()); the period Tp and the shifts
ax, ay, az are appended only when searched (Tsearch, Rxsearch, ...).

Equations
---------
    residual(xi) = x - G(x),   G(x) = sigma S(ax, ay, az) F^Tp(x)
(equilibria and travelling waves with stokes_precond_dt: one first-order time step of size stokes_precond_dt, for
waves in the moving frame, instead of S F^Tp; same solutions, see ECSSolver.__init__)
(with a SymmetryGroup in solver.sigma: G(x) = P S(ax, ay, az) F^Tp(x), P the projection
onto the states invariant under all its generators)
plus one phase condition per searched parameter, orthogonal to the
corresponding neutral direction (d/dt, d/dx, ...).

Module layout
-------------
    newton.py     ECSSolver: unknowns, maps G / DG, Jacobian, Newton loop
    krylov.py     GMRES with hookstep and trust region (pure numpy)
    advdiff_precond.py   sparse advection-diffusion solve, second preconditioner for stokes_precond_dt
    stability.py  Floquet stability analysis
    two_grid.py   stability with a coarse-grid preconditioner
    stokes_stability.py  stability from single implicit steps (experimental, 2-D equilibria)
    output.py     run log, CSV and parameter files
"""
import logging
import numpy as np
from physics.symmetry import Symmetry, SymmetryGroup, as_symmetry
from . import krylov
from . import output
from . import stability as stability_mod
from .advdiff_precond import AdvDiffPreconditioner

logging.getLogger('solvers').setLevel(logging.WARNING)
logging.getLogger('subsystems').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Finite-difference step of DG relative to ||x||: smaller steps are dominated by round-off, larger
# ones by curvature. Smallest measured error for an equilibrium, a traveling wave and an orbit.
EPS_REL = 1e-7

# Earlier names of options, still accepted
OLD_NAMES = {'steady_dt': 'stokes_precond_dt', 'steady_krylov_dim': 'stokes_krylov_dim',
             'salt_solve': 'advdiff_precond', 'krylov_reuse': 'krylov_recycle'}


class ECSSolver:
    def __init__(self, model, params=None):
        p = {OLD_NAMES.get(key, key): value for key, value in (params or {}).items()}
        self.model = model
        # searched unknowns (set again by solve)
        self.Tsearch = p.get('Tsearch', 0)
        self.Rxsearch = p.get('Rxsearch', 0)
        self.Rysearch = p.get('Rysearch', 0)
        self.Rzsearch = p.get('Rzsearch', 0)
        self.Tp = p.get('Tp', 0.2)
        self.ax = p.get('ax', 0.0)
        self.ay = p.get('ay', 0.0)
        self.az = p.get('az', 0.0)
        self.sigma = Symmetry()  # imposed symmetry: a Symmetry or SymmetryGroup (or a list)
        # output
        self.odir = p.get('odir', 'ecs_output/')
        self.model.odir = self.odir
        self.save_ecs_history = p.get('save_ecs_history', False)  # keep solution of every iteration
        self.save_log = p.get('save_log', True)
        self.log_filename = p.get('log_filename', 'output.log')
        # Newton
        self.tol = p.get('tol', 1e-6)
        self.max_iter = p.get('max_iter', 20)
        self.eps_x = p.get('eps_x', None)  # finite-difference step ||eps v|| for DG; None: EPS_REL*||x||
        self.eps_t = p.get('eps_t', 1e-6)  # time step for d/dt
        # GMRES + trust region
        self.krylov_dim = p.get('krylov_dim', 50)
        self.krylov_dim_min = p.get('krylov_dim_min', 20)
        self.gmres_min_error = p.get('gmres_min_error', 1e-20)
        self.trust_radius = p.get('trust_radius', 1.0)
        self.trust_radius_min = p.get('trust_radius_min', 1e-4)
        self.trust_radius_max = p.get('trust_radius_max', self.trust_radius)
        # GMRES: also stop at this relative residual of the linear system (None: min_error only)
        self.gmres_rel_tol = p.get('gmres_rel_tol', None)
        # automatic time step: solve() sets the model's init_dt from the initial guess for this CFL
        # number, e.g. 0.3, and keeps it fixed (None: the init_dt given to the model)
        self.cfl_number = p.get('cfl_number', None)
        # precondition each linear solve with the vectors of the previous Newton steps of the same
        # solve() (krylov.KrylovRecycle): number of (vector, image) pairs kept on rank 0, 0 = off
        self.krylov_recycle = p.get('krylov_recycle', 0)
        self._reuse = None
        # Equilibria and travelling waves (no searched period): Newton on one first-order time step
        # of size stokes_precond_dt (model.step_map) instead of the flow map over Tp; for waves in the frame
        # moving with them (_drift, one more step per searched shift). The step is the steady
        # residual preconditioned by the linear operator (Stokes preconditioning), so one Krylov
        # vector costs one time step; it needs more vectors (stokes_krylov_dim) and GMRES stops
        # at the relative residual gmres_rel_tol (1e-3 if None). The solution is accepted on the
        # usual residual over Tp (waves: or if the rest of it is the time error of the flow map, see
        # _flow_check). If GMRES does not reach its tolerance within stokes_krylov_dim, or the
        # residual over Tp stops decreasing, the solve continues with the flow map.
        self.stokes_precond_dt = p.get('stokes_precond_dt', None)
        self.stokes_krylov_dim = p.get('stokes_krylov_dim', 200)
        # with stokes_precond_dt: precondition GMRES also with a sparse solve of the advection-diffusion
        # equation of the slowly diffusing scalars (model.slow_scalars), with the flow of the state
        # (advdiff_precond.py)
        self.advdiff_precond = p.get('advdiff_precond', False)
        self._advdiff = None
        self._stokes = False  # True while solve() uses the one-step map
        # stability
        self.computeStability = p.get('computeStability', False)
        self.projectNeutralDrift = p.get('projectNeutralDrift', False)
        self.Neigen = p.get('Neigen', 50)  # Arnoldi: maximum number of iterations
        # Arnoldi: stop once the arnoldi_nconv leading modes have relative Ritz residual below
        # arnoldi_tol (None: always run Neigen iterations)
        self.arnoldi_tol = p.get('arnoldi_tol', None)
        self.arnoldi_nconv = p.get('arnoldi_nconv', 5)
        # Arnoldi start: state vectors close to the wanted modes (None: random start); with
        # arnoldi_warm_start, each analysis stores its arnoldi_nconv leading modes here for the next
        self.stability_guess = p.get('stability_guess', None)
        self.arnoldi_warm_start = p.get('arnoldi_warm_start', False)
        self.Nsave_modes = p.get('Nsave_modes', 5)  # save only the N most unstable modes (None: all)
        self.stability_method = p.get('stability_method', 'arnoldi')  # 'arnoldi', 'two-grid', 'evp' or 'stokes'
        # 'two-grid' (two_grid.py): coarse grid, its time step (None: the model's) and its maximum number
        # of Arnoldi vectors; Neigen, arnoldi_tol and arnoldi_nconv then refer to the fine grid
        self.coarse_sizes = p.get('coarse_sizes', 1/2)
        self.coarse_dt = p.get('coarse_dt', None)
        self.coarse_krylov = p.get('coarse_krylov', 250)
        self._coarse = None  # (key, coarse model), see two_grid.py
        self._coarse_basis = None  # coarse basis of the last analysis, with arnoldi_warm_start
        self.evp_target = p.get('evp_target', 0.0)  # sparse EVP: eigenvalues nearest this

    @property
    def sigma(self):
        """Imposed symmetry: a Symmetry (G = sigma S F^Tp) or a SymmetryGroup of commuting
        generators (G = P S F^Tp, P the projection onto their invariant states). Assigning
        a list or tuple of Symmetry objects gives a SymmetryGroup."""
        return self._sigma

    @sigma.setter
    def sigma(self, value):
        self._sigma = as_symmetry(value)

    # ------------------------------------------------------------------
    # Unknowns xi = [x, (Tp), (ax), (ay), (az)]
    # ------------------------------------------------------------------
    def _searched(self):
        """Names of the searched parameters, in their order in xi."""
        flags = (('Tp', self.Tsearch), ('ax', self.Rxsearch), ('ay', self.Rysearch), ('az', self.Rzsearch))
        return [name for name, on in flags if on]

    def unpack_xi(self, xi):
        """xi -> (x, Tp, ax, ay, az); parameters not searched take their current value."""
        N = self.model.size()
        values = {'Tp': self.Tp, 'ax': self.ax, 'ay': self.ay, 'az': self.az}
        for i, name in enumerate(self._searched()):
            values[name] = xi[N+i]
        return xi[:N], values['Tp'], values['ax'], values['ay'], values['az']

    def pack_xi(self, x, Tp, ax=0.0, ay=0.0, az=0.0):
        """(x, Tp, ax, ay, az) -> xi, appending only the searched parameters."""
        values = {'Tp': Tp, 'ax': ax, 'ay': ay, 'az': az}
        return np.array(list(x) + [values[name] for name in self._searched()])

    def _sync_params(self, xi):
        """Keep self.Tp, self.ax, ... equal to the values in xi."""
        x, self.Tp, self.ax, self.ay, self.az = self.unpack_xi(xi)
        return x

    # ------------------------------------------------------------------
    # Maps
    # ------------------------------------------------------------------
    def return_map(self, x0, Tp: float, ax: float = 0, ay: float = 0, az: float = 0):
        """sigma S(ax, ay, az) F^Tp(x0) (P S(ax, ay, az) F^Tp(x0) for a SymmetryGroup).
        During a stokes_precond_dt solve: P [step_dt(x0) + ax*drift_x + ay*drift_y + az*drift_z], P the
        projection also for a single Symmetry: applying it once leaves round-off in the patterns it
        forbids, which costs GMRES vectors."""
        if self._stokes:
            x = self.model.step_map(x0, self.stokes_precond_dt)
            for name, a in (('ax', ax), ('ay', ay), ('az', az)):
                if a:
                    x = x + a*self._drift(name, x0)
        else:
            x = self.model.flow_map(x0, Tp)
            # relative symmetry (shift) for travelling waves / relative periodic orbits
            relative_sigma = Symmetry(ax=ax, ay=ay, az=az)
            if relative_sigma.is_nontrivial():
                x = self.model.apply_symmetry(x, relative_sigma)
        # imposed symmetry constraint (one symmetry, or the projection for a SymmetryGroup)
        sigma = self._projection if self._stokes else self.sigma
        if sigma.is_nontrivial():
            x = sigma.impose(self.model, x)
        return x

    def _drift(self, name, x):
        """Steady solve of a travelling wave: derivative of the one-step map with respect to the
        shift `name`. The wave is steady in the frame moving with it, 0 = F(x) + a/Tp*L*dx/dz
        (shift a over Tp), so the step gets the term a*dt/Tp P^-1 M (L dx/dz), with P = M + dt*(linear
        terms). P^-1 M g is one step from the state eps*g: its nonlinear terms are of order eps^2."""
        g = self._derivative(name, x)
        eps = 1e-12*np.sqrt(g.size)/(np.linalg.norm(g) or 1.0)
        return self.model.step_map(eps*g, self.stokes_precond_dt)*self.stokes_precond_dt/(eps*self.Tp)

    def _fd_step(self, x):
        """Size ||eps v|| of the finite-difference perturbation of x: eps_x, or relative to ||x||."""
        return self.eps_x or EPS_REL*max(np.linalg.norm(x), 1.0)

    def return_map_derivative(self, x_base, x_perturb, phi_base, Tp: float, ax: float = 0, ay: float = 0, az: float = 0):
        """Finite-difference Jacobian-vector product (G(x_base + eps v) - G(x_base)) / eps,
        with phi_base = G(x_base)."""
        norm_v = np.linalg.norm(x_perturb)
        if norm_v == 0:
            return np.zeros_like(x_perturb)
        epsilon = self._fd_step(x_base)/norm_v
        return (self.return_map(x_base + epsilon*x_perturb, Tp, ax, ay, az) - phi_base)/epsilon

    def _evaluate(self, xi):
        """(residual vector, G(x)) at xi; the phase-condition rows of the residual are zero."""
        x0, Tp, ax, ay, az = self.unpack_xi(xi)
        phi = self.return_map(x0, Tp, ax, ay, az)
        res = np.zeros_like(xi)
        res[:self.model.size()] = -phi + x0
        return res, phi

    def residual(self, xi):
        """Newton residual x - G(x) (zero in the phase-condition rows)."""
        return self._evaluate(xi)[0]

    def _derivative(self, name, x):
        """Derivative of the flow / shift of x with respect to parameter `name`: d/dt for Tp,
        L d/dx for ax (the shift is x -> x + ax*Lx, so d/dax = Lx d/dx), likewise ay, az."""
        if name == 'Tp':
            return self.model.t_derivative(x, self.eps_t)
        bounds = self.model.bounds
        derivative, L = {'ax': (self.model.x_derivative, bounds[0]),
                         'ay': (self.model.y_derivative, bounds[1]),
                         'az': (self.model.z_derivative, bounds[-1])}[name]
        return L*derivative(x)

    def _jacobian(self, xi, phi_base):
        """Return matvec(v): the Newton Jacobian at xi acting on v = [dx, dTp, dax, ...]:
            rows 0..N-1 : DG dx - dx + sum_p dG/dp * dp
            row  N+i    : <d_p x, dx>   (phase condition of the i-th searched parameter)
        with dG/dp = d_p G(x) for the flow map, _drift for a steady solve. The parameter derivatives are computed once here and reused for every Krylov vector."""
        N = self.model.size()
        x0, Tp, ax, ay, az = self.unpack_xi(xi)
        tangents = [(self._drift(name, x0) if self._stokes else self._derivative(name, phi_base),
                     np.conj(self._derivative(name, x0))) for name in self._searched()]

        def matvec(v):
            dx = v[:N]
            out = np.zeros_like(v)
            out[:N] = self.return_map_derivative(x0, dx, phi_base, Tp, ax, ay, az) - dx
            for i, (d_phi, d_x0_conj) in enumerate(tangents):
                out[:N] += d_phi*v[N+i]
                out[N+i] = np.matmul(d_x0_conj, dx)
            return out
        return matvec

    # ------------------------------------------------------------------
    # Newton step
    # ------------------------------------------------------------------
    def newton_step(self, xi, residual, phi_base):
        """Hookstep-GMRES Newton step from xi.
        Returns (dxi, linear-model error, next trust radius, (residual, G) at xi + dxi)."""
        logger.info("Starting GMRES ...")
        comm = self.comm
        matvec = self._jacobian(xi, phi_base)
        if self._stokes:
            kmax, min_error, rel_tol = self.stokes_krylov_dim, 0.0, self.gmres_rel_tol or 1e-3
            if self._advdiff is not None:
                x, Tp, *shifts = self.unpack_xi(xi)
                self._advdiff.update(x, [a/Tp for a in shifts])
        else:
            kmax, min_error, rel_tol = self.krylov_dim, self.gmres_min_error, self.gmres_rel_tol
        Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(
            matvec, residual, kmax, self.trust_radius,
            kmin=self.krylov_dim_min, min_error=min_error, comm=comm, rel_tol=rel_tol,
            reuse=self._advdiff if self._stokes else self._reuse)
        # steady solve: did GMRES use all its vectors without reaching the tolerance?
        self._gmres_stalled = self._stokes and krylov.bcast_value(
            comm, krylov.linear_residual(H, beta, k) >= rel_tol if krylov.is_root(comm) else None)

        def evaluate(dx):
            res_trial, phi_trial = self._evaluate(xi + dx)
            return np.linalg.norm(res_trial), (res_trial, phi_trial)

        return krylov.trust_region_step(
            Q, H, k, beta, w, res_sq, self.trust_radius, np.linalg.norm(residual), evaluate,
            self.trust_radius_min, self.trust_radius_max, comm=comm)

    @property
    def comm(self):
        """MPI communicator of the model (None for a model without one). The Krylov bases of
        GMRES and Arnoldi live on its rank 0 only (see krylov.py)."""
        return getattr(self.model, 'comm', None)

    def solve(self, x0, Tsearch=False, Rxsearch=False, Rysearch=False, Rzsearch=False,
                     Tp=20.0, ax=0.0, ay=0.0, az=0.0):
        """Solve from initial guess x0 (and Tp, shifts).
        Returns (xi, success, residual norm, ||x||, properties)."""
        self.Tsearch, self.Rxsearch = int(bool(Tsearch)), int(bool(Rxsearch))
        self.Rysearch, self.Rzsearch = int(bool(Rysearch)), int(bool(Rzsearch))
        self.Tp = Tp
        self.ax = ax if Rxsearch else 0.0
        self.ay = ay if Rysearch else 0.0
        self.az = az if Rzsearch else 0.0
        self._reuse = krylov.KrylovRecycle(self.krylov_recycle) if self.krylov_recycle else None
        self._stokes = self.stokes_precond_dt is not None
        self._wave_accepted = False
        if self._stokes:
            self._projection = self.sigma if isinstance(self.sigma, SymmetryGroup) else SymmetryGroup(self.sigma)
        # its own store: the vectors of the one-step map do not fit the flow map after a fallback
        self._advdiff = AdvDiffPreconditioner(self.model, self.stokes_precond_dt, self._projection,
                               krylov.KrylovRecycle(self.krylov_recycle) if self.krylov_recycle else None
                               ) if self._stokes and self.advdiff_precond else None
        if self._stokes and self.Tsearch:
            raise ValueError("stokes_precond_dt is for equilibria and travelling waves: it cannot be used "
                             "with a searched period.")
        flow_norm_last = np.inf  # steady solve: residual over Tp at the previous check
        N = self.model.size()
        if np.size(x0) != N:
            raise ValueError(f"Initial guess x0 has size {np.size(x0)}, but expected size is {N}.")
        if self._stokes and self._searched() and np.any(self.model.step_map(np.zeros(N), self.stokes_precond_dt)):
            raise ValueError("stokes_precond_dt: travelling waves need a model without constant forcing.")

        if self.cfl_number:
            self.model.init_dt = self.model.cfl_timestep(x0, self.Tp, self.cfl_number)
        log = output.RunLog(self)
        log.write_header(self)
        output.reset_flow_properties(self)  # one CSV per run, like output.log
        logger.info("Starting Newton solver ...")
        log.write('Starting Newton solver ...')

        xi = self.pack_xi(x0, self.Tp, self.ax, self.ay, self.az)
        residual, phi = self._evaluate(xi)
        norm_b = np.linalg.norm(residual)
        success = False

        for i in range(self.max_iter):
            x = self._sync_params(xi)
            # save the current iterate (every iteration if save_ecs_history, else overwrite)
            self.model.set_state(x)
            self.model.save_state(self.odir + (f'solution_iter_{i}' if self.save_ecs_history else 'solution'))
            output.write_flow_properties(self, xi)
            pstr = output.param_string(self, self.Tp, self.ax, self.ay, self.az)

            if i == 0:
                logger.info(f"Initialization, Residual norm: {norm_b:.5e}{pstr}")
                log.write(f"Initialization, Residual norm: {norm_b:.5e}{pstr}")
            if norm_b < self.tol and self._stokes:
                # one-step residual converged: accept on the usual residual over Tp
                flow_norm, flow_residual, flow_phi = self._flow_check(xi, norm_b, log)
                if flow_norm < self.tol or flow_norm >= flow_norm_last:
                    if flow_norm >= self.tol:
                        self._warn(log, "Steady solve: the residual over Tp stopped decreasing; "
                                        "continuing with the flow map.")
                    self._stokes = False
                    residual, phi, norm_b = flow_residual, flow_phi, flow_norm
                flow_norm_last = flow_norm
            if norm_b < self.tol and not self._stokes:
                logger.info("Convergence achieved!")
                log.write("Convergence achieved!")
                success = True
                self._on_converged(xi)
                break

            dxi, error, tr, (residual, phi) = self.newton_step(xi, residual, phi)
            self.trust_radius = tr
            xi += dxi
            if self._stokes and self._gmres_stalled:
                self._warn(log, f"Steady solve: GMRES did not reach its tolerance in "
                                f"{self.stokes_krylov_dim} iterations; continuing with the flow map.")
                self._stokes = False
                residual, phi = self._evaluate(xi)
            x = self._sync_params(xi)
            norm_b = np.linalg.norm(residual)

            pstr = output.param_string(self, self.Tp, self.ax, self.ay, self.az)
            logger.info(f"Iteration {i}, ||x||: {np.linalg.norm(x)}, Residual: {norm_b}, "
                        f"GMRES error: {error}, trust radius: {tr}{pstr}")
            log.write(f"Iteration {i}, Residual norm: {norm_b:.5e}, ||x||: {np.linalg.norm(x)}, "
                      f"GMRES error: {error}, trust radius: {tr}{pstr}")
            output.write_iteration_files(self, self.Tp, self.ax, self.ay, self.az, norm_b)
        else:
            # the loop tests convergence before each step, so a step that converges on the
            # last allowed iteration must be checked here (otherwise it is reported as failed)
            if self._stokes:  # report (and accept on) the usual residual over Tp
                norm_b = self._flow_check(xi, norm_b, log)[0]
                self._stokes = False
            if norm_b < self.tol:
                self.model.set_state(self._sync_params(xi))
                self.model.save_state(self.odir + 'solution')
                output.write_flow_properties(self, xi)
                logger.info("Convergence achieved!")
                log.write("Convergence achieved!")
                success = True
                self._on_converged(xi)
        log.close()

        x = self._sync_params(xi)
        self.model.set_state(x)
        flow_properties = self.model.get_flow_properties() or {}
        properties = {**output.search_values(self, self.Tp, self.ax, self.ay, self.az), **flow_properties}
        return xi, success, norm_b, np.linalg.norm(x), properties

    def _flow_check(self, xi, steady_norm, log):
        """Steady solve: (norm, residual, G) of the usual residual over Tp at xi.
        The flow map moves a wave with a time error of order init_dt^2, which the one-step solution
        does not have. If the residual over Tp of a converged wave is this error (it falls to less
        than half with half the time step), norm is the one-step residual."""
        self._stokes = False
        residual, phi = self._evaluate(xi)
        norm = np.linalg.norm(residual)
        message = f"Steady solve: one-step residual {steady_norm:.5e}, residual over Tp {norm:.5e}"
        if self._searched() and steady_norm < self.tol <= norm:
            dt = self.model.init_dt
            self.model.init_dt = dt/2
            half = np.linalg.norm(self._evaluate(xi)[0])
            self.model.init_dt = dt
            message += f", {half:.5e} with half the time step"
            if half < 0.5*norm:
                norm = steady_norm
                self._wave_accepted = True
                message += ": time error of the flow map, wave accepted"
        self._stokes = True
        logger.info(message)
        log.write(message)
        return norm, residual, phi

    @staticmethod
    def _warn(log, message):
        logger.warning(message)
        log.write(message)

    def _on_converged(self, xi):
        """Save the converged solution, its time history (orbits / waves) and stability."""
        x, Tp, ax, ay, az = self.unpack_xi(xi)
        self.model.set_state(x)
        self.model.save_state(self.odir + 'solution')
        if self._searched():
            self.model.save_time_dependent_solution(x, Tp, ax, ay, az)
        if self.computeStability:
            # the residual over Tp of an accepted wave is the time error of the flow map, however large
            self.stability(xi, np.inf if self._wave_accepted else 1e-6)

    # ------------------------------------------------------------------
    # Analysis / output (implemented in stability.py and output.py)
    # ------------------------------------------------------------------
    def stability(self, xi, residual_tol=1e-6):
        """Floquet stability of a converged solution xi (see stability.py)."""
        stability_mod.stability(self, xi, residual_tol)

    def save_flow_properties(self, xi, filename="flow_properties.csv"):
        output.write_flow_properties(self, xi, filename)


for _old, _new in OLD_NAMES.items():  # solver.steady_dt = ... still works
    setattr(ECSSolver, _old, property(lambda self, name=_new: getattr(self, name),
                                      lambda self, value, name=_new: setattr(self, name, value)))
