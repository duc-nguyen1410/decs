"""
The main solver of DECS: finds equilibria, travelling waves and periodic orbits.

The idea
--------
Let the flow run from a state x for a time Tp, then apply the shift and the symmetry of the
solution we look for. Call the result G(x). The solution comes back to itself:

    x - G(x) = 0

The left side is called the residual. Newton's method starts from a guess and corrects it until
the residual is (almost) zero.

The unknowns
------------
    xi = [x, Tp, ax, ay, az]

x holds all grid values of the flow in one long vector. The period Tp and the shifts ax, ay, az
(fractions of the box) are part of xi only if the user asks to search for them. Each of them needs
one extra equation, the phase condition: the correction must not simply move the solution along
itself in time or in space.

How to read this file
---------------------
    1. Options            what the user can set
    2. The Newton loop    solve() and its steps: start here
    3. One Newton step    a linear system, solved by GMRES
    4. The unknowns       between xi and (x, Tp, ax, ay, az)
    5. The map G          and its derivatives
    6. Stokes preconditioning    a faster G for equilibria and travelling waves
    7. After convergence  output and stability

docs/how_newton_works.md explains the same steps in plain words, with the equations.
"""
import logging
import numpy as np
from decs.physics.symmetry import Symmetry, SymmetryGroup, as_symmetry
from . import krylov
from . import output
from . import stability as stability_mod
from .advdiff_precond import AdvDiffPreconditioner

logging.getLogger('solvers').setLevel(logging.WARNING)
logging.getLogger('subsystems').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Size of the small change of x used for derivatives, relative to the size of x. A smaller change
# drowns in round-off, a larger one is no longer linear. 1e-7 gave the smallest measured error.
EPS_REL = 1e-7
# The same for the parameter mu of a pseudo-arclength continuation.
MU_REL = 1e-6

# Earlier names of options. They still work, in params and as solver.<name>.
OLD_NAMES = {'steady_dt': 'stokes_precond_dt', 'steady_krylov_dim': 'stokes_krylov_dim',
             'salt_solve': 'advdiff_precond', 'krylov_reuse': 'krylov_recycle'}


class ECSSolver:
    """Finds a solution of `model` with Newton's method.

        solver = ECSSolver(model, {'tol': 1e-9, 'odir': 'my_run/'})
        xi, success, residual_norm, x_norm, properties = solver.solve(x0, Tp=1.0)
    """

    # ==================================================================
    # 1. Options
    # ==================================================================
    keep_recycled = False   # True: the vectors of krylov_recycle stay for the next solve (set by Continuation)

    def __init__(self, model, params=None):
        """model: a flow model of decs/physics/. params: dictionary of options; those left out keep the
        default values below. All options are explained in docs/ecs_solver.md."""
        params = {OLD_NAMES.get(name, name): value for name, value in (params or {}).items()}
        self.model = model
        self.sigma = Symmetry()  # symmetry of the solution: a Symmetry, a list of them or a SymmetryGroup
        self._set_basic_options(params.get)
        self._set_newton_options(params.get)
        self._set_stability_options(params.get)

    def _set_basic_options(self, option):
        """The options that most runs need. option(name, default) reads one of them."""
        self.odir = option('odir', 'ecs_output/')      # output folder
        self.model.odir = self.odir
        self.tol = option('tol', 1e-6)                 # converged when the residual is below this
        self.max_iter = option('max_iter', 20)         # maximum number of Newton steps
        self.krylov_dim = option('krylov_dim', 50)     # maximum number of GMRES vectors per step
        self.trust_radius = option('trust_radius', 1.0)  # longest correction allowed in the first step
        # for equilibria and travelling waves: Stokes preconditioning (part 6), and with it the
        # sparse solve for slowly diffusing scalars such as salt (advdiff_precond.py)
        self.stokes_precond_dt = option('stokes_precond_dt', None)
        self.advdiff_precond = option('advdiff_precond', False)
        # stability analysis of the converged solution
        self.computeStability = option('computeStability', False)

        # What to search for, and first values. solve() sets these again from its own arguments.
        self.Tsearch = option('Tsearch', 0)
        self.Rxsearch = option('Rxsearch', 0)
        self.Rysearch = option('Rysearch', 0)
        self.Rzsearch = option('Rzsearch', 0)
        self.Tp = option('Tp', 0.2)
        self.ax = option('ax', 0.0)
        self.ay = option('ay', 0.0)
        self.az = option('az', 0.0)

    def _set_newton_options(self, option):
        """Fine tuning of the Newton solver. The defaults are usually fine."""
        # output
        self.save_ecs_history = option('save_ecs_history', False)  # keep the state of every step
        self.save_log = option('save_log', True)
        self.log_filename = option('log_filename', 'output.log')
        # small changes used for derivatives
        self.eps_x = option('eps_x', None)  # size of the change of x (None: EPS_REL * ||x||)
        self.eps_t = option('eps_t', 1e-6)  # time step for d/dt
        # time step of the flow: with cfl_number (e.g. 0.3), solve() chooses a fixed step from the
        # initial guess. None: keep the init_dt of the model.
        self.cfl_number = option('cfl_number', None)
        # when GMRES may stop before krylov_dim vectors
        self.krylov_dim_min = option('krylov_dim_min', 20)
        self.gmres_min_error = option('gmres_min_error', 1e-20)
        self.gmres_rel_tol = option('gmres_rel_tol', None)  # relative residual (None: not used)
        # Krylov subspace recycling: number of vectors kept from earlier Newton steps (0: off)
        self.krylov_recycle = option('krylov_recycle', 0)
        # limits of the trust radius (the longest correction allowed)
        self.trust_radius_min = option('trust_radius_min', 1e-4)
        self.trust_radius_max = option('trust_radius_max', self.trust_radius)
        # maximum number of GMRES vectors with Stokes preconditioning (each one is much cheaper)
        self.stokes_krylov_dim = option('stokes_krylov_dim', 200)

        # used by the solver itself
        self.branch_step = None  # a continuation.BranchStep while mu is an unknown (part 4)
        self._stokes = False   # True while G is the single step of Stokes preconditioning
        self._recycle = None          # vectors kept for Krylov subspace recycling, of the flow map ...
        self._step_recycle = None     # ... and of the single step of Stokes preconditioning
        self._recycled_size = None    # length of these vectors
        self._advdiff = None   # the advection-diffusion preconditioner

    def _set_stability_options(self, option):
        """Options of the stability analysis (stability.py)."""
        self.stability_method = option('stability_method', 'arnoldi')  # or 'two-grid', 'evp', 'stokes'
        self.projectNeutralDrift = option('projectNeutralDrift', False)
        self.Nsave_modes = option('Nsave_modes', 5)  # save the N most unstable modes (None: all)
        # Arnoldi: at most Neigen vectors; stops earlier once the arnoldi_nconv leading modes are
        # accurate to arnoldi_tol (None: never)
        self.Neigen = option('Neigen', 50)
        self.arnoldi_tol = option('arnoldi_tol', None)
        self.arnoldi_nconv = option('arnoldi_nconv', 5)
        # start from states close to the wanted modes (None: random). With arnoldi_warm_start each
        # analysis leaves its leading modes here for the next one.
        self.stability_guess = option('stability_guess', None)
        self.arnoldi_warm_start = option('arnoldi_warm_start', False)
        # 'two-grid': size of the coarse grid (a factor or sizes), its time step (None: that of the
        # model) and its maximum number of vectors
        self.coarse_sizes = option('coarse_sizes', 1/2)
        self.coarse_dt = option('coarse_dt', None)
        self.coarse_krylov = option('coarse_krylov', 250)
        self._coarse = None        # the coarse model, kept for the next analysis (two_grid.py)
        self._coarse_basis = None  # its vectors, kept with arnoldi_warm_start
        # 'evp': find the eigenvalues nearest to this number
        self.evp_target = option('evp_target', 0.0)

    @property
    def sigma(self):
        """Symmetry of the solution: one Symmetry, or a SymmetryGroup of several that can be
        applied in any order. A list of Symmetry objects becomes a SymmetryGroup."""
        return self._sigma

    @sigma.setter
    def sigma(self, value):
        self._sigma = as_symmetry(value).for_model(self.model)

    @property
    def comm(self):
        """MPI communicator of the model (None without MPI). GMRES and Arnoldi keep their vectors
        on process 0 only (see krylov.py)."""
        return getattr(self.model, 'comm', None)

    # ==================================================================
    # 2. The Newton loop
    # ==================================================================
    def solve(self, x0, Tsearch=False, Rxsearch=False, Rysearch=False, Rzsearch=False,
              Tp=20.0, ax=0.0, ay=0.0, az=0.0, turn=None, branch_step=None):
        """Find a solution, starting from the state x0.

        Tsearch                       True: search for the period Tp (periodic orbits)
        Rxsearch, Rysearch, Rzsearch  True: search for the shift in x, y, z (travelling waves)
        Tp, ax, ay, az                first values; what is not searched stays fixed (shifts at 0)
        turn                          only in round domains: search for a wave that turns about the axis. The
                                      value is the first guess: the part of a full turn made in the time Tp
        branch_step                   only for Continuation: search for a parameter mu of the model too (part 4)

        Returns (xi, success, residual norm, ||x||, properties of the flow)."""
        if turn is not None and self.model.angle_letter == 'x':
            Rxsearch, ax = True, turn
        elif turn is not None:
            Rysearch, ay = True, turn
        self._set_unknowns(Tsearch, Rxsearch, Rysearch, Rzsearch, Tp, ax, ay, az)
        self.branch_step = branch_step
        self._prepare_preconditioners()
        self._check_input(x0)
        if self.cfl_number:
            self.model.init_dt = self.model.cfl_timestep(x0, self.Tp, self.cfl_number)
        self._open_log()

        xi = self.pack_xi(x0, self.Tp, self.ax, self.ay, self.az)
        residual, Gx = self._evaluate(xi)
        norm = np.linalg.norm(residual)
        success = False

        for i in range(self.max_iter):
            self._save_iterate(xi, i)
            if i == 0:
                self._report(f"Initialization, Residual norm: {norm:.5e}{self._parameter_text()}")

            if norm < self.tol and self._stokes:
                residual, Gx, norm = self._confirm_with_flow_map(xi, residual, Gx, norm)
            if norm < self.tol and not self._stokes:
                success = True
                break

            correction, gmres_error, self.trust_radius, (residual, Gx) = self.newton_step(xi, residual, Gx)
            xi += correction
            if self._stokes and self._gmres_stalled:
                self._continue_with_flow_map(f"GMRES did not reach its tolerance in "
                                             f"{self.stokes_krylov_dim} iterations")
                residual, Gx = self._evaluate(xi)
            norm = np.linalg.norm(residual)
            self._report_iteration(i, xi, norm, gmres_error)
        else:
            # All steps are used. The loop looks at the residual before each step, so the result of
            # the last step has not been looked at yet.
            if self._stokes:
                norm = self._flow_check(xi, norm)[0]
                self._stokes = False
            success = bool(norm < self.tol)
            if success:
                self._save_iterate(xi)

        if success:
            self._report("Convergence achieved!")
            self._on_converged(xi)
        self._log.close()
        result = self._result(xi, success, norm)
        self.branch_step = None
        return result

    def _set_unknowns(self, Tsearch, Rxsearch, Rysearch, Rzsearch, Tp, ax, ay, az):
        """Note what to search for, and the first values."""
        self.Tsearch, self.Rxsearch = int(bool(Tsearch)), int(bool(Rxsearch))
        self.Rysearch, self.Rzsearch = int(bool(Rysearch)), int(bool(Rzsearch))
        self.Tp = Tp
        self.ax = ax if Rxsearch else 0.0
        self.ay = ay if Rysearch else 0.0
        self.az = az if Rzsearch else 0.0

    def _prepare_preconditioners(self):
        """Set up the tools that make GMRES faster, as chosen in the options."""
        # Recycling: two stores, because vectors of the single step do not fit the flow map. Vectors of
        # the last solve are still useful at the next point of a continuation, if xi has the same length
        size = self.model.size() + self.Tsearch + self.Rxsearch + self.Rysearch + self.Rzsearch
        size += self.branch_step is not None
        if not self.keep_recycled or size != self._recycled_size:
            self._recycle, self._step_recycle = [
                krylov.KrylovRecycle(self.krylov_recycle) if self.krylov_recycle else None for _ in range(2)]
            self._recycled_size = size
        self._advdiff = None
        self._stokes = self.stokes_precond_dt is not None
        self._last_flow_norm = np.inf  # residual of the flow map at the last check (part 6)
        self._wave_accepted = False    # True: accepted although the flow map has a time error (part 6)
        if self._stokes:
            self._projection = self.sigma if isinstance(self.sigma, SymmetryGroup) else SymmetryGroup(self.sigma)
            if self.advdiff_precond:
                self._advdiff = AdvDiffPreconditioner(self.model, self.stokes_precond_dt, self._projection,
                                                      self._step_recycle)

    def _check_input(self, x0):
        """Stop with a clear message if the problem cannot be solved as asked."""
        if self._stokes and self.Tsearch:
            raise ValueError("stokes_precond_dt is for equilibria and travelling waves: it cannot be used "
                             "with a searched period.")
        N = self.model.size()
        if np.size(x0) != N:
            raise ValueError(f"Initial guess x0 has size {np.size(x0)}, but expected size is {N}.")

    def _save_iterate(self, xi, i=None):
        """Save the current state and its flow properties. Each step overwrites the last one, unless
        save_ecs_history is set and the step number i is given."""
        self.model.set_state(self._sync_params(xi))
        name = f'solution_iter_{i}' if self.save_ecs_history and i is not None else 'solution'
        self.model.save_state(self.odir + name)
        output.write_flow_properties(self, xi)

    def _result(self, xi, success, norm):
        """What solve() returns."""
        x = self._sync_params(xi)
        self.model.set_state(x)
        flow_properties = self.model.get_flow_properties() or {}
        properties = {**output.search_values(self, self.Tp, self.ax, self.ay, self.az), **flow_properties}
        return xi, success, norm, np.linalg.norm(x), properties

    # ---- messages, on the screen and in the log file ----
    def _open_log(self):
        self._log = output.RunLog(self)
        self._log.write_header(self)
        output.reset_flow_properties(self)  # a new CSV file for each run, like the log
        self._report("Starting Newton solver ...")

    def _report(self, message, warning=False):
        """Write a message on the screen and in the log file."""
        (logger.warning if warning else logger.info)(message)
        self._log.write(message)

    def _report_iteration(self, i, xi, norm, gmres_error):
        """Report the result of Newton step i and add it to the CSV files."""
        x_norm = np.linalg.norm(self._sync_params(xi))
        end = f"GMRES error: {gmres_error}, trust radius: {self.trust_radius}{self._parameter_text()}"
        logger.info(f"Iteration {i}, ||x||: {x_norm}, Residual: {norm}, {end}")
        self._log.write(f"Iteration {i}, Residual norm: {norm:.5e}, ||x||: {x_norm}, {end}")
        output.write_iteration_files(self, self.Tp, self.ax, self.ay, self.az, norm)

    def _parameter_text(self):
        """The searched period and shifts as text, for the messages."""
        return output.param_string(self, self.Tp, self.ax, self.ay, self.az)

    # ==================================================================
    # 3. One Newton step
    # ==================================================================
    def newton_step(self, xi, residual, Gx):
        """Find the correction dxi from the linear system J dxi = residual, where J is the
        derivative of G(x) - x. J is far too large to store, but GMRES only needs J times a vector,
        and each such product costs one run of the flow (_jacobian). The hookstep keeps the
        correction shorter than the trust radius, because the linear system is only valid near xi.

        Returns (dxi, error of the linear prediction, next trust radius, (residual, G) at xi + dxi)."""
        logger.info("Starting GMRES ...")
        if self._stokes:
            max_vectors, min_error = self.stokes_krylov_dim, 0.0
            rel_tol = self.gmres_rel_tol or 1e-3
            preconditioner = self._advdiff
            if preconditioner is not None:
                x, Tp, *shifts = self.unpack_xi(xi)
                preconditioner.update(x, [a/Tp for a in shifts])
            else:
                preconditioner = self._step_recycle
        else:
            max_vectors, min_error = self.krylov_dim, self.gmres_min_error
            rel_tol = self.gmres_rel_tol
            preconditioner = self._recycle

        # GMRES: Q, H, ... describe the linear system in the small space of the vectors it tried
        Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(
            self._jacobian(xi, Gx), residual, max_vectors, self.trust_radius,
            kmin=self.krylov_dim_min, min_error=min_error, comm=self.comm, rel_tol=rel_tol,
            reuse=preconditioner)

        # Stokes preconditioning: did GMRES use all its vectors without reaching the tolerance?
        # Only process 0 knows, so it tells the others.
        self._gmres_stalled = self._stokes and krylov.bcast_value(
            self.comm, krylov.linear_residual(H, beta, k) >= rel_tol if krylov.is_root(self.comm) else None)

        # Try the correction. If the residual falls less than predicted, try a shorter one.
        def evaluate(dxi):
            new_residual, new_Gx = self._evaluate(xi + dxi)
            return np.linalg.norm(new_residual), (new_residual, new_Gx)

        return krylov.trust_region_step(
            Q, H, k, beta, w, res_sq, self.trust_radius, np.linalg.norm(residual), evaluate,
            self.trust_radius_min, self.trust_radius_max, comm=self.comm)

    def _jacobian(self, xi, Gx):
        """Return a function that multiplies the Jacobian J by a vector v = [dx, dTp, dax, ...]:

            flow part          dG/dx dx - dx + dG/dTp dTp + dG/dax dax + ...
            phase conditions   (dx/dp) . dx, one number for each searched parameter p

        With a branch_step, v also has the change of mu: dG/dmu dmu is added to the flow part, and the
        last number is the condition of the branch step.

        The derivatives with respect to the parameters are the same for every v, so they are
        computed only once, here."""
        N = self.model.size()
        x0, Tp, ax, ay, az = self.unpack_xi(xi)
        parameter_derivatives = [(self._map_derivative(name, x0, Gx), np.conj(self._derivative(name, x0)))
                                 for name in self._searched()]
        step = self.branch_step
        if step is not None:
            # Changing mu builds the equations again, which is slow. So the model stays at mu + d_mu for all
            # the products below: this changes them only by a relative amount of about MU_REL.
            d_mu = MU_REL*np.linalg.norm(x0)
            self._set_mu(xi[-1] + d_mu)
            G_mu = self.return_map(x0, Tp, ax, ay, az)
            dG_dmu, Gx = (G_mu - Gx)/d_mu, G_mu

        def multiply(v):
            dx = v[:N]
            result = np.zeros_like(v)
            result[:N] = self.return_map_derivative(x0, dx, Gx, Tp, ax, ay, az) - dx
            for i, (dG_dp, dx_dp) in enumerate(parameter_derivatives):
                result[:N] += dG_dp*v[N+i]
                result[N+i] = np.matmul(dx_dp, dx)
            if step is not None:
                result[:N] += dG_dmu*v[-1]
                result[-1] = -step.along(dx, v[-1])
            return result
        return multiply

    # ==================================================================
    # 4. The unknowns xi = [x, (Tp), (ax), (ay), (az), (mu)]
    #
    # mu, a parameter of the model such as the Rayleigh number, is an unknown only in a pseudo-arclength
    # continuation. self.branch_step (continuation.BranchStep) then gives the unit in which mu is
    # stored in xi, and the one more equation that is needed.
    # ==================================================================
    def _searched(self):
        """Names of the searched parameters, in their order in xi."""
        flags = (('Tp', self.Tsearch), ('ax', self.Rxsearch), ('ay', self.Rysearch), ('az', self.Rzsearch))
        return [name for name, on in flags if on]

    def pack_xi(self, x, Tp, ax=0.0, ay=0.0, az=0.0):
        """(x, Tp, ax, ay, az) -> xi. Only the searched parameters are added to x. The others come from the
        options or from the last call of solve; a different value given here is not used."""
        values = {'Tp': Tp, 'ax': ax, 'ay': ay, 'az': az}
        for name, value in values.items():
            if value and name not in self._searched() and value != getattr(self, name):
                logger.warning(f"pack_xi: {name} = {value} is not used, because {name} is not searched. "
                               f"The solver works with {name} = {getattr(self, name)}. Set it with the option '{name}'.")
        mu = [] if self.branch_step is None else [self.branch_step.guess]
        return np.array(list(x) + [values[name] for name in self._searched()] + mu)

    def unpack_xi(self, xi):
        """xi -> (x, Tp, ax, ay, az). Parameters that are not searched keep their current value."""
        N = self.model.size()
        values = {'Tp': self.Tp, 'ax': self.ax, 'ay': self.ay, 'az': self.az}
        for i, name in enumerate(self._searched()):
            values[name] = xi[N+i]
        return xi[:N], values['Tp'], values['ax'], values['ay'], values['az']

    def _sync_params(self, xi):
        """Copy the period and the shifts from xi to self.Tp, self.ax, ..., and mu to the model. Returns x."""
        x, self.Tp, self.ax, self.ay, self.az = self.unpack_xi(xi)
        if self.branch_step is not None:
            self._set_mu(xi[-1])
        return x

    def _set_mu(self, scaled_mu):
        """Give the model the parameter value of a branch step, unless it has it already."""
        step = self.branch_step
        mu = float(scaled_mu*step.unit)
        if abs(mu - step.model_mu) > 1e-14*abs(mu):   # more than round-off
            self.model.set_param(step.name, mu)
            step.model_mu = mu

    # ==================================================================
    # 5. The map G and its derivatives
    # ==================================================================
    def return_map(self, x0, Tp: float, ax: float = 0, ay: float = 0, az: float = 0):
        """G(x0): run the flow for the time Tp, shift the result by (ax, ay, az) and apply the
        symmetry. During Stokes preconditioning a single time step replaces the flow (part 6)."""
        if self._stokes:
            return self._one_step_map(x0, ax, ay, az)
        x = self.model.flow_map(x0, Tp)
        shift = Symmetry(ax=ax, ay=ay, az=az)
        if shift.is_nontrivial():
            x = self.model.apply_symmetry(x, shift)
        return self._impose(self.sigma, x)

    def _impose(self, symmetry, x):
        """Apply one symmetry, or make x symmetric under a whole SymmetryGroup."""
        return symmetry.impose(self.model, x) if symmetry.is_nontrivial() else x

    def _evaluate(self, xi):
        """(residual, G(x)) at xi. The entries of the phase conditions are zero. With a branch_step the
        last entry says how far xi is from the distance ds."""
        x0, Tp, ax, ay, az = self.unpack_xi(xi)
        if self.branch_step is not None:
            self._set_mu(xi[-1])
        Gx = self.return_map(x0, Tp, ax, ay, az)
        residual = np.zeros_like(xi)
        residual[:self.model.size()] = -Gx + x0
        if self.branch_step is not None:
            residual[-1] = self.branch_step.condition(x0, xi[-1])
        return residual, Gx

    def residual(self, xi):
        """The residual x - G(x) at xi. It is zero for an exact solution."""
        return self._evaluate(xi)[0]

    def return_map_derivative(self, x_base, x_perturb, phi_base, Tp: float, ax: float = 0, ay: float = 0, az: float = 0):
        """How G changes when x_base changes along v = x_perturb: (G(x_base + eps v) - G(x_base))/eps.
        phi_base is G(x_base), which is already known."""
        norm_v = np.linalg.norm(x_perturb)
        if norm_v == 0:
            return np.zeros_like(x_perturb)
        epsilon = self._fd_step(x_base)/norm_v
        return (self.return_map(x_base + epsilon*x_perturb, Tp, ax, ay, az) - phi_base)/epsilon

    def _fd_step(self, x):
        """Size of the small change of x in return_map_derivative."""
        return self.eps_x or EPS_REL*max(np.linalg.norm(x), 1.0)

    def _derivative(self, name, x):
        """Derivative of a state x with respect to the parameter `name`: d/dt for the period Tp,
        Lx d/dx for the shift ax (which moves the state by ax*Lx), and the same for ay and az."""
        if name == 'Tp':
            return self.model.t_derivative(x, self.eps_t)
        derivative = {'ax': self.model.x_derivative, 'ay': self.model.y_derivative,
                      'az': self.model.z_derivative}[name]
        return self.model.direction(name[1]).length*derivative(x)

    def _map_derivative(self, name, x0, Gx):
        """Derivative of G(x0) with respect to the parameter `name`; Gx is G(x0).

        G shifts the state first and applies the symmetry sigma after that, so sigma can turn the
        direction of the shift. Example: with a mirror in x, a larger ax moves G(x0) to the other side."""
        if self._stokes:
            return self._impose(self._projection, self._drift(name, x0))
        if name == 'Tp':
            return self._derivative(name, Gx)
        if isinstance(self.sigma, SymmetryGroup):
            return self._impose(self.sigma, self._derivative(name, Gx))
        shifts = ('ax', 'ay', 'az')
        turned = self.sigma.directions(self.model.dim)[shifts.index(name)]
        return sum(sign*self._derivative(shift, Gx) for shift, sign in zip(shifts, turned) if sign)

    # ==================================================================
    # 6. Stokes preconditioning (option stokes_precond_dt)
    #
    # An equilibrium does not change under the flow, so it does not change under one single time
    # step either, however large. Newton can therefore use one large step as G. Each GMRES vector
    # then costs one time step instead of a whole run of the flow. For a travelling wave the step
    # is taken in the frame that moves with the wave, where the wave stands still.
    #
    # The result is always checked with the flow map. If the single step does not work, the solver
    # continues with the flow map.
    # ==================================================================
    def _one_step_map(self, x0, ax, ay, az):
        """G(x0) with one time step of size stokes_precond_dt instead of the flow."""
        x = self.model.step_map(x0, self.stokes_precond_dt)
        for name, shift in (('ax', ax), ('ay', ay), ('az', az)):
            if shift:
                x = x + shift*self._drift(name, x0)
        # A single symmetry is imposed as a group here: applying it only once leaves round-off in the
        # patterns that it forbids, and that costs GMRES vectors.
        return self._impose(self._projection, x)

    def _drift(self, name, x):
        """Effect of the moving frame: derivative of the single step with respect to the shift `name`.

        A wave that moves by the shift a during Tp obeys 0 = F(x) + (a/Tp) g, with g = L dx/dz. The
        step must therefore also carry g forward, but without the right-hand side of the equations."""
        g = self._derivative(name, x)
        return self.model.step_map(g, self.stokes_precond_dt, right_side=False)*self.stokes_precond_dt/self.Tp

    def _confirm_with_flow_map(self, xi, residual, Gx, norm):
        """The single step has converged: check the solution with the flow map.
        Returns (residual, G, norm) to go on with. Afterwards self._stokes is False if the solution
        is accepted, or if the flow map has to finish the work; otherwise the single step goes on."""
        flow_norm, flow_residual, flow_Gx = self._flow_check(xi, norm)
        accepted = flow_norm < self.tol
        no_progress = flow_norm >= self._last_flow_norm
        self._last_flow_norm = flow_norm
        if not accepted and not no_progress:
            return residual, Gx, norm
        if accepted:
            self._stokes = False
        else:
            self._continue_with_flow_map("the residual over Tp stopped decreasing")
        return flow_residual, flow_Gx, flow_norm

    def _continue_with_flow_map(self, reason):
        """Give up the single step and use the flow map for the rest of this solve."""
        self._report(f"Steady solve: {reason}; continuing with the flow map.", warning=True)
        self._stokes = False

    def _flow_check(self, xi, one_step_norm):
        """Residual of the flow map at xi. Returns (norm, residual, G).

        The flow map moves a wave with a small time error (of order init_dt^2) that the single step
        does not have. A converged wave can therefore keep a residual that is only this error. The
        test: with half the time step, the residual falls to less than half. Such a wave is
        accepted, and the norm of the single step is returned."""
        self._stokes = False
        residual, Gx = self._evaluate(xi)
        norm = np.linalg.norm(residual)
        message = f"Steady solve: one-step residual {one_step_norm:.5e}, residual over Tp {norm:.5e}"
        if self._searched() and one_step_norm < self.tol <= norm:
            dt = self.model.init_dt
            self.model.init_dt = dt/2
            norm_half_dt = np.linalg.norm(self._evaluate(xi)[0])
            self.model.init_dt = dt
            message += f", {norm_half_dt:.5e} with half the time step"
            if norm_half_dt < 0.5*norm:
                norm = one_step_norm
                self._wave_accepted = True
                message += ": time error of the flow map, wave accepted"
        self._stokes = True
        self._report(message)
        return norm, residual, Gx

    # ==================================================================
    # 7. After convergence
    # ==================================================================
    def _on_converged(self, xi):
        """Save the solution, its motion in time (orbits and waves) and its stability."""
        x, Tp, ax, ay, az = self.unpack_xi(xi)
        self.model.set_state(x)
        self.model.save_state(self.odir + 'solution')
        if self._searched():
            self.model.save_time_dependent_solution(x, Tp, ax, ay, az)
        if self.computeStability:
            # a wave accepted with a time error keeps a residual, however large: do not reject it
            self.stability(xi, np.inf if self._wave_accepted else 1e-6)

    def stability(self, xi, residual_tol=1e-6):
        """Growth rates of small disturbances of the solution xi (see stability.py). Skipped if its
        residual is above residual_tol."""
        stability_mod.stability(self, xi, residual_tol)

    def save_flow_properties(self, xi, filename="flow_properties.csv"):
        """Add the flow properties of xi (e.g. fluxes) to a CSV file."""
        output.write_flow_properties(self, xi, filename)


def _old_name(new):
    """A property that reads and writes the option `new`."""
    return property(lambda self: getattr(self, new), lambda self, value: setattr(self, new, value))


for _old, _new in OLD_NAMES.items():  # solver.steady_dt = ... still works
    setattr(ECSSolver, _old, _old_name(_new))
