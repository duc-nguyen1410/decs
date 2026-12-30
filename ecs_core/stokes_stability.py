"""
Growth rates of a 2-D equilibrium without simulations (stability_method='stokes', experimental).

The idea
--------
A small disturbance u of an equilibrium that grows like exp(lambda t) satisfies

    A u = lambda M u

where M dx/dt = ... is the time derivative of the equations and A their linearised right-hand side. We
cannot solve this directly, but one implicit time step S of size dt = stokes_precond_dt (model.step_map)
gives two products at the cost of one step each:

    J v = DS(x) v - v = dt (M + dt L)^-1 A v
    C v = dt (M + dt L)^-1 M v

(L: the linear terms). Both contain the same factor, so A u = lambda M u becomes J u = lambda C u. Single
steps replace the simulations over Tp that the other methods need.

The steps
---------
1. Arnoldi on the coarse grid (coarse_sizes) gives the arnoldi_nconv leading modes, steady or
   oscillating. This tells which lambda to look for: the steady equations alone favour the lambda
   nearest zero.
2. All modes are refined together on the full grid (a Davidson iteration). Every round adds the residuals
   K (J u - lambda C u) of the modes to a common basis. K is an approximate inverse of J: the
   advection-diffusion preconditioner if advdiff_precond is on (advdiff_precond.py), else -1.
3. One or two simulations (flow maps) per mode check it. The residuals returned are those of the flow map.

A mode that the coarse grid misses is not found. docs/preconditioning.md says why the method is not
recommended in general.
"""
import copy
import logging
import numpy as np
from physics.symmetry import Symmetry, SymmetryGroup
from .arnoldi import neutral_basis
from .two_grid import _coarse_model, _mover
from .advdiff_precond import AdvDiffPreconditioner

logger = logging.getLogger(__name__)

TOL = 2e-5              # |J u - lambda C u| / |C u|, near the noise of the finite differences
MAX_VECTORS = 500       # all modes together


def stability_stokes(solver, xi, arnoldi):
    """Growth rates at the equilibrium xi. `arnoldi` is the function _stability_arnoldi of stability.py.
    Returns (growthrate, eigenvalues, ritz_vectors, res) as that function does."""
    _check_case(solver)
    model = solver.model
    x, Tp, *shifts = solver.unpack_xi(xi)

    # 1. the leading modes of the coarse grid
    coarse_model = _coarse_model(solver)
    to_coarse, to_fine = _mover(model, coarse_model), _mover(coarse_model, model)
    guess, coarse_modes = _find_coarse_modes(solver, coarse_model, to_coarse(x), Tp, arnoldi)
    # one mode of a complex pair is enough
    leading = [j for j in range(min(solver.arnoldi_nconv, guess.size)) if guess[j].imag >= 0]
    logger.info(f"Coarse grid {tuple(coarse_model.sizes)}: " + ', '.join(f'{guess[j]:.5g}' for j in leading))

    # 2. refined on the full grid
    equations = _SteadyEquations(solver, x)
    basis = _SteadyBasis(equations, x.size)
    for j in leading:
        basis.extend(to_fine(coarse_modes([j])[:, 0]))
    lam, modes = _refine(basis, [complex(guess[j]) for j in leading])

    # 3. checked with the flow map
    found = _check_with_flow_map(solver, x, Tp, shifts, equations, basis, lam, modes)
    logger.warning("stability_method='stokes' is experimental: a mode that the coarse grid misses is not "
                   "found. Confirm the stability with 'arnoldi' or 'two-grid'.")
    found.sort(key=lambda mode: -mode[0].real)
    growthrate = np.array([mode[0] for mode in found])
    return (growthrate, np.exp(growthrate*Tp), lambda cols: np.array([found[i][1] for i in cols]).T,
            np.array([mode[2] for mode in found]))


def _check_case(solver):
    """Stop with a clear message if the method does not apply."""
    model, dt = solver.model, solver.stokes_precond_dt
    if model.dim != 2 or solver._searched() or solver.comm.size > 1 or dt is None:
        raise ValueError("stability_method='stokes' is for 2-D equilibria, on one process, and needs "
                         "stokes_precond_dt; use 'arnoldi' or 'two-grid'.")
    # without constant forcing, a step from the zero state stays at zero
    if np.any(model.step_map(np.zeros(model.size()), dt)):
        raise ValueError("stability_method='stokes' needs a model without constant forcing.")


def _find_coarse_modes(solver, coarse_model, x_coarse, Tp, arnoldi):
    """Arnoldi on the coarse grid. Returns the growth rates, most unstable first, and a function that
    gives the modes of the columns asked for."""
    coarse_solver = copy.copy(solver)
    coarse_solver.model = coarse_model
    coarse_solver.stability_guess, coarse_solver.arnoldi_warm_start = None, False
    coarse_solver.arnoldi_tol, coarse_solver.projectNeutralDrift = 1e-4, True
    guess, _, vectors, _ = arnoldi(coarse_solver, coarse_solver.pack_xi(x_coarse, Tp))
    return guess, vectors


class _SteadyEquations:
    """The products J v and C v at the equilibrium x, the preconditioner K, and the removal of the shifts.

    A shifted equilibrium is an equilibrium too: for a shift e, J e = 0. These modes with lambda = 0 are
    known and only disturb the search. So the shifts E are taken out of the modes, and C E out of the
    equations."""

    def __init__(self, solver, x):
        self.model, self.dt, self.x = solver.model, solver.stokes_precond_dt, x
        self.K = lambda r: -r
        self.step = self.model.step_map(x, self.dt)
        if solver.advdiff_precond:
            advdiff = AdvDiffPreconditioner(self.model, self.dt, SymmetryGroup(Symmetry()))
            advdiff.update(x, (0.0, 0.0, 0.0))
            self.K = advdiff.preconditioner()
        self.h = 1e-7*(np.linalg.norm(x) or 1.0)  # size of the small change of x in J
        self.E = np.array(neutral_basis(solver, x)).reshape(-1, x.size).T
        self.CE = np.linalg.qr(np.array([self.C(e) for e in self.E.T]).reshape(-1, x.size).T)[0]

    def J(self, v):
        """J v, as a finite difference of two implicit steps."""
        a = self.h/np.linalg.norm(v)
        return (self.model.step_map(self.x + a*v, self.dt) - self.step)/a - v

    def C(self, v):
        """C v, by one step from a tiny state: so tiny that the nonlinear terms drop out."""
        a = 1e-12/np.linalg.norm(v)
        return self.dt*self.model.step_map(a*v, self.dt)/a

    def without_shifts(self, v):
        """v without its part along the shifts E."""
        return v - self.E @ (self.E.T @ v)

    def without_shift_equations(self, r):
        """r without its part along C E."""
        return r - self.CE @ (self.CE.T @ r)


class _SteadyBasis:
    """An orthonormal basis V with its images A = J V, B = C V, KA = K J V and KB = K C V, and the small
    matrices G = V^T KA and H = V^T KB. m is the number of vectors stored."""

    def __init__(self, equations, n):
        self.equations, self.m = equations, 0
        self.V, self.A, self.B, self.KA, self.KB = (np.zeros((n, MAX_VECTORS + 2), order='F')
                                                    for _ in range(5))
        self.G, self.H = np.zeros((MAX_VECTORS + 2,)*2), np.zeros((MAX_VECTORS + 2,)*2)

    def extend(self, v):
        """Add the real and imaginary parts of v, and their images (two implicit steps each). A part that
        is (almost) zero, or that the basis contains already, is left out."""
        eq, V = self.equations, self.V
        for part in (v.real, v.imag):
            size = np.linalg.norm(part)
            if size < 1e-8*np.linalg.norm(v):
                continue
            part = eq.without_shifts(part/size)
            # Twice: if little of the vector is left, the round-off of the first time is no longer small.
            for _ in range(2):
                part = part - V[:, :self.m] @ (V[:, :self.m].T @ part)
            left = np.linalg.norm(part)
            if left < 1e-10:
                continue
            m = self.m
            V[:, m] = part/left
            self.A[:, m] = eq.without_shift_equations(eq.J(V[:, m]))
            self.B[:, m] = eq.without_shift_equations(eq.C(V[:, m]))
            self.KA[:, m] = eq.without_shifts(eq.K(self.A[:, m]))
            self.KB[:, m] = eq.without_shifts(eq.K(self.B[:, m]))
            self.m = m = m + 1
            for reduced, images in ((self.G, self.KA), (self.H, self.KB)):  # the new column and row
                reduced[:m, m-1], reduced[m-1, :m] = V[:, :m].T @ images[:, m-1], V[:, m-1] @ images[:, :m]

    def eigenvalues(self):
        """All eigenvalues lambda of G y = lambda H y, and the vectors y as columns.

        It is solved for 1/lambda, so that a singular H does no harm: it gives 1/lambda = 0, an infinite
        lambda. Returns (lambda, usable, Y); usable is False for these."""
        m = self.m
        inverse, Y = np.linalg.eig(np.linalg.solve(self.G[:m, :m], self.H[:m, :m]))
        usable = np.abs(inverse) > 1e-14*np.abs(inverse).max()
        return 1/np.where(usable, inverse, 1), usable, Y


def _refine(basis, lam):
    """Extend the basis until all modes satisfy J u = lambda C u to the accuracy TOL.

    lam: list of the growth rates found on the coarse grid; it is updated. Returns (lam, modes), modes
    being the coefficients y of each mode in the basis."""
    modes, res = [None]*len(lam), np.full(len(lam), np.inf)
    while True:
        m = basis.m
        values, free, Y = basis.eigenvalues()
        for i in range(len(lam)):
            # each mode follows the eigenvalue nearest its last one, and no two modes take the same
            k = np.argmin(np.where(free, np.abs(values - lam[i]), np.inf))
            free[k] = False
            lam[i], modes[i] = values[k], Y[:, k]
            Cu = basis.B[:, :m] @ Y[:, k]
            res[i] = np.linalg.norm(basis.A[:, :m] @ Y[:, k] - lam[i]*Cu)/np.linalg.norm(Cu)
        late = np.flatnonzero(res > TOL)
        if late.size == 0 or m >= MAX_VECTORS:
            break
        corrections = [basis.KA[:, :m] @ modes[i] - lam[i]*(basis.KB[:, :m] @ modes[i]) for i in late]
        for v in corrections[:max((MAX_VECTORS - m)//2, 1)]:  # each one may add two vectors
            basis.extend(v)
        if basis.m == m:  # nothing new
            break
    logger.info(f"Steady equations: {basis.m} vectors, {2*basis.m} implicit steps")
    for l, r in zip(lam, res):
        logger.log(logging.INFO if r < TOL else logging.WARNING,
                   f"Mode {l:.6g}: residual {r:.1e} of the steady equations"
                   + ('' if r < TOL else ', NOT converged'))
    return lam, modes


def _check_with_flow_map(solver, x, Tp, shifts, equations, basis, lam, modes):
    """Measure the error |DG u - exp(lambda Tp) u| of each mode with the flow map, as the other methods do.
    Returns a list of (lambda, u, error); a complex mode is followed by its conjugate."""
    phi = solver.return_map(x, Tp, *shifts)

    def derivative(v):
        return solver.return_map_derivative(x, v, phi, Tp, *shifts)

    found = []
    for l, y in zip(lam, modes):
        u = basis.V[:, :basis.m] @ y
        u = u/np.linalg.norm(u)
        Du = equations.without_shifts(_apply_to_parts(derivative, u))
        res = np.linalg.norm(Du - np.exp(l*Tp)*u)
        logger.info(f"Mode {l:.6g}: relative residual {res/abs(np.exp(l*Tp)):.1e} of the flow map")
        found.append((l, u, res))
        if abs(l.imag) > 1e-8*abs(l):
            found.append((np.conj(l), u.conj(), res))
    return found


def _apply_to_parts(f, v):
    """f(v) for a real linear map f and a real or complex v: the parts are mapped one after the other."""
    if np.linalg.norm(v.imag) > 1e-10*np.linalg.norm(v):
        return f(v.real) + 1j*f(v.imag)
    return f(v.real) + 0j
