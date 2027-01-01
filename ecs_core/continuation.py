"""
Follows a solution while a parameter of the problem changes, for example the Rayleigh number.

The idea
--------
A solution at one parameter value mu is a good first guess for the solution at a value nearby. So we
change mu in small steps and solve again with Newton's method after each step. The solutions found
in this way form a curve, called a branch. mu can be a model parameter ('Ra') or the size of the box
('Lx').

One step
--------
    1. predict          guess the next point of the branch from the last ones
    2. adjust the step  make the step ds longer or shorter until the guess is good, but not too good
    3. correct          solve with ECSSolver at the predicted mu, starting from the guess
    4. record           converged: save the point. Not converged: halve ds and try again

The first three points come from plain Newton solves at mu_start, mu_start + dmu and mu_start + 2 dmu.

Three ways to take the step
---------------------------
    natural     the step is a change of mu. Simple, but near a fold (a point where the branch turns
                back in mu) the solution changes very much for a small change of mu.
    arclength   the step is a distance along the branch, which counts the change of the solution x and
                the change of mu together. Where x changes fast, mu then changes slowly.
    pseudo-arclength   the step is the same distance, but Newton finds mu too. Needed near a fold.

The distance ds, called arclength, uses relative changes, so that x and mu can be added:

    ds^2 = (|dx| / |x|)^2 + (dmu / max(|mu|, |mu_ref|))^2

With the first two, the prediction fixes mu, and Newton corrects only x (and the period and shifts). Just
beyond a fold there is no solution at the predicted mu, and Newton fails. With 'pseudo-arclength', mu is one
more unknown of Newton, and the class BranchStep gives the one more equation that is needed.

The period Tp and the shifts ax, ay, az, if searched, are predicted in the same way as x.

How to read this file
---------------------
    1. Options
    2. The main loop      run_continuation: start here
    3. Predict            natural, tangent, quadratic
    4. Adjust the step
    5. Correct            the Newton solve
    6. The branch         the list of points found so far
    7. Restart            continue a run that has stopped
    BranchStep            the extra unknown and equation of 'pseudo-arclength'

docs/continuation.md shows how to use it.
"""
import os
import logging
import numpy as np
from . import output
from .multishoot import MultiShootECSSolver

logger = logging.getLogger(__name__)


class Continuation:
    """Follows a branch of solutions in the parameter mu_name.

        model.load_state('solution')     # a converged solution at mu_start
        cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
        cont.run_continuation(mu_start=0.6, dmu=-0.005, n_steps=500, mu_target=0.3)
    """

    # ==================================================================
    # 1. Options
    # ==================================================================
    def __init__(self, ECSSolver, params=None):
        """ECSSolver: a solver object (not the class), with its model. params: dictionary of options;
        those left out keep the default values below. See docs/continuation.md."""
        p = params or {}
        self.ECSSolver = ECSSolver
        ECSSolver.keep_recycled = True  # with krylov_recycle: each point starts with the vectors of the last
        # main settings
        self.mu_name = p.get('mu_name', 'Lx')
        self.continuation_type = p.get('continuation_type', 'arclength')  # or 'natural', 'pseudo-arclength'
        self.predictor = p.get('predictor', 'tangent')  # or 'quadratic'; not used by 'natural'
        if self.continuation_type not in ('natural', 'arclength', 'pseudo-arclength'):
            raise ValueError(f"Unknown continuation_type '{self.continuation_type}': use 'natural', 'arclength' "
                             "or 'pseudo-arclength'.")
        if self.continuation_type == 'pseudo-arclength' and isinstance(ECSSolver, MultiShootECSSolver):
            raise ValueError("'pseudo-arclength' does not work with multiple shooting. Use ECSSolver.")
        self.odir = p.get('odir', './')
        # what to search for besides x, and first values (as in ECSSolver.solve)
        self.Tsearch = p.get('Tsearch', False)
        self.Rxsearch = p.get('Rxsearch', False)
        self.Rysearch = p.get('Rysearch', False)
        self.Rzsearch = p.get('Rzsearch', False)
        self.Tp = p.get('Tp', 1.0)
        self.ax = p.get('ax', 0.0)
        self.ay = p.get('ay', 0.0)
        self.az = p.get('az', 0.0)
        # size of the step
        self.mu_ref = p.get('mu_ref', 1)          # smallest scale of mu in the arclength
        self.ds_min = p.get('ds_min', 1e-4)
        self.ds_max = p.get('ds_max', 0.01)
        self.guess_error_min = p.get('guess_error_min', 0.1)   # a guess is good if its residual lies
        self.guess_error_max = p.get('guess_error_max', 10.0)  # between these two numbers
        self.guesserrtarget = np.sqrt(self.guess_error_min*self.guess_error_max)
        self.Ndsadjust = p.get('Ndsadjust', 5)    # how often ds may be adjusted for one point
        # the branch: one entry per converged point in each list
        self.isearch = 0            # number of the next folder search-<i>/
        self.mu_history = []
        self.x_history = []
        self.s_history = []         # arclength from the first point
        self.norm_history = []
        self.dir_history = []       # folder search-<i>/ of each point (for restarts)
        self.Tp_history = []
        self.ax_history = []
        self.ay_history = []
        self.az_history = []

    # ==================================================================
    # 2. The main loop
    # ==================================================================
    def run_continuation(self, mu_start, dmu, n_steps=50, mu_target=None):
        """Follow the branch from the current state of the model, which should be a solution at mu_start.

        dmu        change of mu between the first three points; its sign gives the direction
        n_steps    number of points to compute, with the three first ones
        mu_target  stop earlier, as soon as mu reaches or crosses this value"""
        self._setup()
        logger.info(f"Starting {self.continuation_type.capitalize()} Continuation on {self.mu_name}...")
        ds = self._initialize(mu_start, dmu)
        self._continue(ds, n_steps - 3, mu_target)

    def _setup(self):
        """Tell the solver what to search for, and create the output folder."""
        solver = self.ECSSolver
        solver.Tsearch, solver.Rxsearch = self.Tsearch, self.Rxsearch
        solver.Rysearch, solver.Rzsearch = self.Rysearch, self.Rzsearch
        solver.Tp = self.Tp     # after a restart, a guess is judged before the first solve sets it
        # a relative change of mu makes no sense near mu = 0: divide by |mu_ref| at least
        self._mu_scale_min = abs(self.mu_ref) if abs(self.mu_ref) > 1e-12 else 1.0
        if solver.model.dist.comm.rank == 0:
            os.makedirs(self.odir, exist_ok=True)

    def _initialize(self, mu_start, dmu):
        """Compute the first three points, at mu_start, mu_start + dmu and mu_start + 2 dmu. The guess
        for each is the solution before it. Returns the first step ds: the distance between the last two."""
        mu = mu_start
        x = self.ECSSolver.model.get_state()
        for _ in range(3):
            sol, success, res, norm, properties = self.step_continuation(x, mu)
            if not success:
                raise RuntimeError(f"Failed to initialize continuation at mu={mu}")
            logger.info(f"Search {self.isearch-1}: Success | {self.mu_name} = {mu:.6f} | Res = {res:.2e}")
            x = self._record(mu, sol, norm, properties)
            mu += dmu

        ds = self._start_arclength()
        logger.info("Initial s")
        for i, s in enumerate(self.s_history):
            logger.info(f"s[{i}] == {s}")
        self._log_ds(ds)
        self.save_checkpoint(ds)
        return ds

    def _continue(self, ds, n_new, mu_target=None):
        """Add up to n_new points to the branch, starting with the step ds."""
        step = 0
        ds_limit = self.ds_max          # largest step to try; smaller after a failed solve
        while step < n_new:
            M = self.mu_history
            if mu_target is not None and (M[-1] - mu_target)*(M[-2] - mu_target) <= 0:
                logger.info("Reached or crossed target mu.")
                break

            self._log_ds(ds)
            if ds > self.ds_max:
                logger.info(f"ds ({ds:.4f}) exceeded ds_max ({self.ds_max}). Capping to ds_max.")
                ds = self.ds_max
            elif ds < self.ds_min:
                logger.info(f"ds ({ds:.4f}) dropped below ds_min ({self.ds_min}). Raising to ds_min.")
                ds = self.ds_min

            mu_pred, x_pred, ds = self._choose_step(ds, ds_limit)
            branch_step = self._branch_step(x_pred, mu_pred)
            sol, success, res, norm, properties = self.step_continuation(x_pred, mu_pred, branch_step)

            if success:
                if branch_step is not None:
                    mu_pred = float(sol[-1]*branch_step.unit)   # the value found by Newton
                self._record(mu_pred, sol, norm, properties)
                ds_actual = self._step_norm(self.x_history[-1], self.x_history[-2],
                                            self.mu_history[-1], self.mu_history[-2])
                self.s_history.append(self.s_history[-1] + ds_actual)
                ds = np.clip(ds*1.05, self.ds_min, self.ds_max)
                logger.info(f"Search {self.isearch-1}: Success | {self.mu_name} = {mu_pred:.6f} | "
                            f"Res = {res:.2e}")
                self.save_checkpoint(ds)
                step += 1
                ds_limit = self.ds_max
            else:
                logger.info(f"Step {step}: Failed. Reducing step size...")
                if np.isclose(ds, self.ds_min):
                    raise RuntimeError(f"Continuation stuck: Newton failed at minimum step size "
                                       f"ds_min={self.ds_min}")
                self._restore_searched()
                ds = max(ds*0.5, self.ds_min)
                ds_limit = ds           # or a small guess residual would make the step longer again

    # ==================================================================
    # 3. Predict: guess the next point from the last ones
    #
    # Each function returns (mu, x, {searched parameter: value}) of the guess, a step ds further.
    # M and X are the lists of mu and x of the points found so far.
    # ==================================================================
    def _predict(self, ds):
        """The guess of the chosen method."""
        if self.continuation_type == "natural":
            return self._predict_natural(ds)
        if self.predictor == 'quadratic':
            return self._predict_quadratic(ds)
        return self._predict_tangent(ds)

    def _predict_natural(self, ds):
        """Straight line through the last two points, as a function of mu. ds is a relative change of
        mu, so mu changes by ds * max(|mu|, |mu_ref|): the same scaling as in _step_norm."""
        M, X = self.mu_history, self.x_history
        dmu_prev = M[-1] - M[-2]
        if abs(dmu_prev) < 1e-14:
            raise RuntimeError("Parameter step collapsed in natural continuation.")
        dmu_step = ds*max(abs(M[-1]), self._mu_scale_min)*np.sign(dmu_prev)
        mu_pred = M[-1] + dmu_step
        x_pred = X[-1] + ((X[-1] - X[-2])/dmu_prev)*dmu_step
        searched = {}
        for name in self._searched():
            h = self._history(name)
            searched[name] = h[-1] + ((h[-1] - h[-2])/dmu_prev)*dmu_step
        return mu_pred, x_pred, searched

    def _predict_tangent(self, ds):
        """Straight line through the last two points, followed for the distance ds. The line through
        two points of the branch (a secant) stands for its tangent. mu keeps its direction."""
        M, X = self.mu_history, self.x_history
        dx = X[-1] - X[-2]
        dmu = M[-1] - M[-2]
        dsearched = {name: self._history(name)[-1] - self._history(name)[-2] for name in self._searched()}

        # length of the line between the two points; here the searched parameters count too
        length_sq = (np.linalg.norm(dx)/max(np.linalg.norm(X[-2]), 1e-12))**2 \
            + (dmu/max(abs(M[-1]), self._mu_scale_min))**2
        for name, d in dsearched.items():
            length_sq += (d/max(abs(self._history(name)[-2]), 1e-12))**2
        length = np.sqrt(length_sq)
        if length < 1e-14:
            raise RuntimeError("Tangent vector collapsed.")

        x_pred = X[-1] + ds*(dx/length)
        mu_pred = M[-1] + ds*(dmu/length)
        searched = {name: self._history(name)[-1] + ds*(d/length) for name, d in dsearched.items()}
        return mu_pred, x_pred, searched

    def _predict_quadratic(self, ds):
        """Parabola through the last three points, as a function of the arclength s. mu follows a
        parabola too, so it can turn back."""
        s_next = self.s_history[-1] + ds
        s_pts = self.s_history[-3:]
        mu_pred = quadratic_interpolate(self.mu_history[-3:], s_pts, s_next)
        x_pred = quadratic_interpolate(self.x_history[-3:], s_pts, s_next)
        searched = {name: quadratic_interpolate(self._history(name)[-3:], s_pts, s_next)
                    for name in self._searched()}
        return mu_pred, x_pred, searched

    # ==================================================================
    # 4. Adjust the step ds
    # ==================================================================
    def _choose_step(self, ds, ds_limit):
        """Predict the next point and look at the residual of this guess. Too large: Newton would
        probably fail, so make ds shorter. Very small: time is wasted, so make ds longer. Repeat at
        most Ndsadjust times. The step stays between ds_min and ds_limit.

        Returns (mu, x, ds) of the guess, and sets self.Tp, self.ax, ... to their guesses."""
        for _ in range(self.Ndsadjust):
            mu_pred, x_pred, searched = self._predict(ds)
            self._set_searched(searched)

            if self.Tsearch and searched['Tp'] <= 0:
                logger.info(f"Non-positive Tp predicted ({searched['Tp']}). Shrinking ds...")
                ds = max(ds*0.5, self.ds_min)
                continue

            guess_err = self.check_residual(x_pred, mu_pred)
            self._log_guess(ds, mu_pred, guess_err)

            if self.guess_error_min <= guess_err <= self.guess_error_max:
                break                                   # good guess
            elif guess_err < self.guess_error_min:
                if np.isclose(ds, ds_limit):
                    break                               # already at the largest step
                ds = np.clip(ds*1.15, self.ds_min, ds_limit)
            else:                                       # Newton would likely fail
                ds = np.clip(ds*(self.guesserrtarget/guess_err)**(1/3), self.ds_min, ds_limit)
        return mu_pred, x_pred, ds

    def check_residual(self, x_guess, mu_val):
        """Size of the residual x - G(x) of a guess at the parameter value mu_val, with the current
        self.Tp, self.ax, ... Zero for an exact solution. Costs one run of the flow over Tp."""
        self.set_parameter(mu_val)
        xi = self.ECSSolver.pack_xi(x_guess, self.Tp, self.ax, self.ay, self.az)
        return np.linalg.norm(self.ECSSolver.residual(xi))

    def _step_norm(self, x_curr, x_prev, mu_curr, mu_prev):
        """Distance between two points of the branch: the arclength at the top of this file."""
        x_norm_val = max(np.linalg.norm(x_prev), 1e-12)
        mu_norm_val = max(abs(mu_curr), self._mu_scale_min)
        return np.sqrt((np.linalg.norm(x_curr - x_prev)/x_norm_val)**2 +
                       ((mu_curr - mu_prev)/mu_norm_val)**2)

    def _log_ds(self, ds):
        """Report the step and its limits."""
        logger.info(f"dsmin == {self.ds_min}")
        logger.info(f"ds    == {ds}")
        logger.info(f"dsmax == {self.ds_max}")

    def _log_guess(self, ds, mu_pred, guess_err):
        """Report a predicted point and its residual."""
        self._log_ds(ds)
        for name in self._searched():
            logger.info(f"Predicted {name} = {getattr(self, name):.6f}")
        logger.info(f"Predicted {self.mu_name} = {mu_pred:.6f}")
        logger.info(f"guesserrmin == {self.guess_error_min}")
        logger.info(f"guesserr    == {guess_err}")
        logger.info(f"guesserrmax == {self.guess_error_max}")

    # ==================================================================
    # 5. Correct: the Newton solve
    # ==================================================================
    def _branch_step(self, x_pred, mu_pred):
        """The extra equation for a predicted point, or None if mu stays fixed."""
        if self.continuation_type != 'pseudo-arclength':
            return None
        mu = self.mu_history[-1]
        return BranchStep(self.mu_name, self.x_history[-1], mu, x_pred, mu_pred,
                          mu_scale=max(abs(mu), self._mu_scale_min))

    def step_continuation(self, x_guess, mu_val, branch_step=None):
        """Solve at the parameter value mu_val, starting from x_guess. With a BranchStep, mu_val is only
        the first guess and the solver finds mu too. The files go to
        odir/search-<isearch>/; the number isearch goes up by one only if the solve converges.
        Returns what ECSSolver.solve returns: (xi, success, residual norm, ||x||, properties)."""
        logger.info("")
        self.set_parameter(mu_val)
        search_dir = os.path.join(self.odir, f'search-{self.isearch}/')
        self.ECSSolver.odir = search_dir
        self.ECSSolver.model.odir = search_dir  # used when saving time-dependent solutions
        result = self.ECSSolver.solve(x0=x_guess,
                                      Tsearch=self.Tsearch, Rxsearch=self.Rxsearch,
                                      Rysearch=self.Rysearch, Rzsearch=self.Rzsearch,
                                      Tp=self.Tp,
                                      ax=self.ax if self.Rxsearch else 0.0,
                                      ay=self.ay if self.Rysearch else 0.0,
                                      az=self.az if self.Rzsearch else 0.0,
                                      branch_step=branch_step)
        if result[1]:
            self.isearch += 1
        return result

    def set_parameter(self, value):
        """Set mu in the model."""
        self.ECSSolver.model.set_param(self.mu_name, value)

    # ==================================================================
    # 6. The branch: the points found so far
    # ==================================================================
    def _searched(self):
        """Names of the searched parameters, in their order in xi."""
        flags = (('Tp', self.Tsearch), ('ax', self.Rxsearch), ('ay', self.Rysearch), ('az', self.Rzsearch))
        return [name for name, on in flags if on]

    def _history(self, name):
        """The list of the values of 'Tp', 'ax', 'ay' or 'az' along the branch."""
        return getattr(self, f'{name}_history')

    def _set_searched(self, values):
        """Set self.Tp, self.ax, ... from a dictionary {name: value}."""
        for name, value in values.items():
            setattr(self, name, value)

    def _restore_searched(self):
        """Set self.Tp, self.ax, ... back to the last converged point."""
        for name in self._searched():
            if self._history(name):
                setattr(self, name, self._history(name)[-1])

    def _record(self, mu, sol, norm, properties):
        """Add a converged point to the files and to the lists. sol is its xi. Returns its state x."""
        x, Tp, ax, ay, az = self.ECSSolver.unpack_xi(sol)
        self.save_mu(mu)
        self.save_flow_properties(mu, properties)
        self.mu_history.append(mu)
        self.x_history.append(x)
        self.norm_history.append(norm)
        self.dir_history.append(f'search-{self.isearch-1}/')
        values = {'Tp': Tp, 'ax': ax, 'ay': ay, 'az': az}
        for name in self._searched():
            setattr(self, name, values[name])
            self._history(name).append(values[name])
        return x

    def _start_arclength(self):
        """Measure the arclength from the last three points: s = 0 at the first of them. Returns the
        distance between the last two."""
        X, M = self.x_history, self.mu_history
        s1 = self._step_norm(X[-2], X[-3], M[-2], M[-3])
        s2 = self._step_norm(X[-1], X[-2], M[-1], M[-2])
        self.s_history = [0.0, s1, s1 + s2]
        return s2

    # ---- files (see output.py) ----
    def save_flow_properties(self, mu, properties, filename="flow_properties.csv"):
        """Add the point to the CSV file of the branch."""
        output.write_branch_point(self, mu, properties, filename)

    def save_mu(self, mu):
        """Write mu to mu.txt in the folder of the point."""
        output.write_mu(self.ECSSolver, mu)

    def save_checkpoint(self, ds):
        """Write odir/continuation_state.json, used by restart_continuation. ds: the next step."""
        output.write_continuation_state(self, ds)

    # ==================================================================
    # 7. Restart
    # ==================================================================
    def restart_continuation(self, n_steps=50, mu_target=None):
        """Go on with the continuation saved in self.odir: compute up to n_steps more points, and stop
        earlier as soon as mu reaches or crosses mu_target.

        With odir/continuation_state.json the run goes on with the same branch data and step. The trust
        radius and the start modes of the stability solve begin again from the options. Runs made
        before this file existed are rebuilt from odir/flow_properties.csv; their step ds is then
        estimated from the last two points."""
        self._setup()
        state = output.read_continuation_state(self)
        exact = state is not None
        if not exact:
            logger.info("No continuation_state.json found; rebuilding the branch from flow_properties.csv.")
            state = output.read_branch_csv(self)
        self._check_saved_branch(state)
        self._load_branch(state)

        if exact:
            self.s_history = list(state['s'])
            ds = state['ds']
        else:
            ds = self._start_arclength()
        logger.info(f"Restarting {self.continuation_type} continuation on {self.mu_name} from "
                    f"{len(self.mu_history)} points, last {self.mu_name} = {self.mu_history[-1]}, "
                    f"next search-{self.isearch}, ds = {ds}")
        self._continue(ds, n_steps, mu_target)

    def _check_saved_branch(self, state):
        """Stop with a clear message if the saved branch does not fit the options of this object."""
        if state['mu_name'] != self.mu_name:
            raise ValueError(f"Saved continuation is in '{state['mu_name']}', not '{self.mu_name}'.")
        missing = [name for name in self._searched() if name not in state]
        if missing:
            raise ValueError(f"Saved branch has no values for searched parameter(s) {missing}.")
        if len(state['mu']) < 3:
            raise RuntimeError(f"Need at least 3 converged points in {self.odir} to restart; "
                               f"found {len(state['mu'])}. Use run_continuation instead.")

    def _load_branch(self, state):
        """Fill the lists of the branch. The flow states x are loaded only for the last three points,
        which is all that the predictions need."""
        self.mu_history = list(state['mu'])
        self.dir_history = list(state['dirs'])
        for name in self._searched():
            self._history(name)[:] = list(state[name])
            setattr(self, name, state[name][-1])
        self.isearch = 1 + max(int(d.strip('/').split('-')[-1]) for d in self.dir_history)
        self.x_history, self.norm_history = [], []
        model = self.ECSSolver.model
        for mu, d in zip(self.mu_history[-3:], self.dir_history[-3:]):
            self.set_parameter(mu)
            model.load_state(os.path.join(self.odir, d, 'solution'))
            x = model.get_state()
            self.x_history.append(x)
            self.norm_history.append(np.linalg.norm(x))


def quadratic_interpolate(xn, sn, snew):
    """Value at snew of the parabola through three points: xn holds their values (numbers or arrays)
    and sn their positions (Lagrange interpolation)."""
    x = np.array(xn)
    s = np.array(sn)
    L0 = (snew - s[1])*(snew - s[2])/((s[0] - s[1])*(s[0] - s[2]))
    L1 = (snew - s[0])*(snew - s[2])/((s[1] - s[0])*(s[1] - s[2]))
    L2 = (snew - s[0])*(snew - s[1])/((s[2] - s[0])*(s[2] - s[1]))
    return L0*x[0] + L1*x[1] + L2*x[2]


class BranchStep:
    """One step of a pseudo-arclength continuation: what ECSSolver needs to search for mu too.

    One more unknown needs one more equation. Let (x1, mu1) be the last point of the branch and (x2, mu2) the
    predicted one. The new point must lie as far along the line between them as the prediction:

        t . (x - x2, mu - mu2) = 0,        t = (x2 - x1, mu2 - mu1), scaled to length 1

    Newton may move the point only at a right angle to this line. So it cannot slip back to points that are known,
    and there is a solution also where the branch turns back in mu.

    In xi, mu is stored in the unit mu_scale/|x1|. A relative change of mu then counts as much as the same relative
    change of x, as in the arclength."""

    def __init__(self, name, x1, mu1, x2, mu2, mu_scale):
        """name: the parameter; (x1, mu1): the last point; (x2, mu2): the predicted point,
        where the model is now; mu_scale: size of mu."""
        self.name = name
        self.unit = mu_scale/max(np.linalg.norm(x1), 1e-12)
        self.guess = mu2/self.unit           # mu of the prediction, as stored in xi
        self.x_guess = x2.copy()
        dx, dmu = x2 - x1, (mu2 - mu1)/self.unit
        length = np.sqrt(np.linalg.norm(dx)**2 + dmu**2)
        self.t_x, self.t_mu = dx/length, dmu/length
        self.model_mu = mu2                  # the value that the model has now; the solver keeps it up to date

    def along(self, dx, dmu):
        """How far a change (dx, dmu) goes along the line."""
        return np.dot(self.t_x, dx) + self.t_mu*dmu

    def condition(self, x, mu):
        """The left side of the extra equation at the point (x, mu)."""
        return self.along(x - self.x_guess, mu - self.guess)
