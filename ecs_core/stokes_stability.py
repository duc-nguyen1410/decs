"""
Growth rates of a 2-D equilibrium from the steady equations (stability_method='stokes', experimental).

With one implicit step S of size dt = stokes_precond_dt (model.step_map), the products
    J v = DS(x) v - v = dt (M + dt L)^-1 A v,      C v = dt (M + dt L)^-1 M v
turn A u = lambda M u (A: steady Jacobian) into J u = lambda C u: single steps replace flow maps.

1. Arnoldi on the coarse grid (coarse_sizes) gives the arnoldi_nconv leading modes, steady or
   oscillating, and so the lambda to look for: the steady equations alone favour the lambda nearest zero.
2. All modes are refined together on the full grid by a Davidson iteration: every step adds the
   preconditioned residuals K (J u - lambda C u) of the modes to a common basis. K is the advection-diffusion preconditioner
   if advdiff_precond is on (advdiff_precond.py), else -1.
3. One or two flow maps per mode check it; the residuals returned are those of the flow map.

A mode that the coarse grid misses is not found.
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


def _parts(f, v):
    """The real linear map f of a real or complex vector."""
    return f(v.real) + 1j*f(v.imag) if np.linalg.norm(v.imag) > 1e-10*np.linalg.norm(v) else f(v.real) + 0j


def stability_stokes(solver, xi, arnoldi):
    """Returns (growthrate, eigenvalues, ritz_vectors, res) as _stability_arnoldi, which is passed as `arnoldi`."""
    model, dt = solver.model, solver.stokes_precond_dt
    if model.dim != 2 or solver._searched() or solver.comm.size > 1 or dt is None:
        raise ValueError("stability_method='stokes' is for 2-D equilibria, on one process, and needs stokes_precond_dt; "
                         "use 'arnoldi' or 'two-grid'.")
    if np.any(model.step_map(np.zeros(model.size()), dt)):
        raise ValueError("stability_method='stokes' needs a model without constant forcing.")
    x, Tp, *shifts = solver.unpack_xi(xi)
    cmodel = _coarse_model(solver)
    down, up = _mover(model, cmodel), _mover(cmodel, model)
    csolver = copy.copy(solver)
    csolver.model, csolver.stability_guess, csolver.arnoldi_warm_start = cmodel, None, False
    csolver.arnoldi_tol, csolver.projectNeutralDrift = 1e-4, True
    guess, _, vectors, _ = arnoldi(csolver, csolver.pack_xi(down(x), Tp))
    leading = [j for j in range(min(solver.arnoldi_nconv, guess.size)) if guess[j].imag >= 0]
    logger.info(f"Coarse grid {tuple(cmodel.sizes)}: " + ', '.join(f'{guess[j]:.5g}' for j in leading))

    K, S = (lambda r: -r), model.step_map(x, dt)
    if solver.advdiff_precond:
        salt = AdvDiffPreconditioner(model, dt, SymmetryGroup(Symmetry()))
        salt.update(x, (0.0, 0.0, 0.0))
        K = salt.preconditioner()
    h = 1e-7*(np.linalg.norm(x) or 1.0)

    def J(v):
        a = h/np.linalg.norm(v)
        return (model.step_map(x + a*v, dt) - S)/a - v

    def C(v):                                   # from a tiny state: the nonlinear terms drop out
        a = 1e-12/np.linalg.norm(v)
        return dt*model.step_map(a*v, dt)/a

    E = np.array(neutral_basis(solver, x)).reshape(-1, x.size).T    # J E = 0: the shifts are taken out of u, C E out of the equations
    CE = np.linalg.qr(np.array([C(e) for e in E.T]).reshape(-1, x.size).T)[0]
    clean = lambda v: v - E @ (E.T @ v)
    rows = lambda r: r - CE @ (CE.T @ r)

    V, A, B, KA, KB = (np.zeros((x.size, MAX_VECTORS + 2), order='F') for _ in range(5))
    G, H, m = np.zeros((MAX_VECTORS + 2,)*2), np.zeros((MAX_VECTORS + 2,)*2), 0

    def extend(v):                              # by the real and imaginary parts of v
        nonlocal m
        for part in (v.real, v.imag):
            size = np.linalg.norm(part)
            if size < 1e-8*np.linalg.norm(v):
                continue
            part = clean(part/size)
            for _ in range(2):
                part = part - V[:, :m] @ (V[:, :m].T @ part)
            left = np.linalg.norm(part)
            if left < 1e-10:
                continue
            V[:, m] = part/left
            A[:, m], B[:, m] = rows(J(V[:, m])), rows(C(V[:, m]))
            KA[:, m], KB[:, m] = clean(K(A[:, m])), clean(K(B[:, m]))
            m += 1
            for reduced, images in ((G, KA), (H, KB)):
                reduced[:m, m-1], reduced[m-1, :m] = V[:, :m].T @ images[:, m-1], V[:, m-1] @ images[:, :m]

    lam = [complex(guess[j]) for j in leading]
    modes, res = [None]*len(lam), np.full(len(lam), np.inf)
    for j in leading:
        extend(up(vectors([j])[:, 0]))
    while True:
        # V^T K J V y = lambda V^T K C V y, solved for 1/lambda; each mode follows the value nearest its last one
        inverse, Y = np.linalg.eig(np.linalg.solve(G[:m, :m], H[:m, :m]))
        free = np.abs(inverse) > 1e-14*np.abs(inverse).max()
        values = 1/np.where(free, inverse, 1)
        for i in range(len(lam)):
            k = np.argmin(np.where(free, np.abs(values - lam[i]), np.inf))
            free[k] = False
            lam[i], modes[i] = values[k], Y[:, k]
            Cu = B[:, :m] @ Y[:, k]
            res[i] = np.linalg.norm(A[:, :m] @ Y[:, k] - lam[i]*Cu)/np.linalg.norm(Cu)
        late = np.flatnonzero(res > TOL)
        if late.size == 0 or m >= MAX_VECTORS:
            break
        before = m
        new = [KA[:, :m] @ modes[i] - lam[i]*(KB[:, :m] @ modes[i]) for i in late]
        for v in new[:max((MAX_VECTORS - m)//2, 1)]:
            extend(v)
        if m == before:
            break
    logger.info(f"Steady equations: {m} vectors, {2*m} implicit steps")
    for l, r in zip(lam, res):
        logger.log(logging.INFO if r < TOL else logging.WARNING,
                   f"Mode {l:.6g}: residual {r:.1e} of the steady equations" + ('' if r < TOL else ', NOT converged'))

    phi = solver.return_map(x, Tp, *shifts)
    found = []
    for l, y in zip(lam, modes):
        u = V[:, :m] @ y
        u = u/np.linalg.norm(u)
        Du = clean(_parts(lambda v: solver.return_map_derivative(x, v, phi, Tp, *shifts), u))
        res = np.linalg.norm(Du - np.exp(l*Tp)*u)
        logger.info(f"Mode {l:.6g}: relative residual {res/abs(np.exp(l*Tp)):.1e} of the flow map")
        found.append((l, u, res))
        if abs(l.imag) > 1e-8*abs(l):
            found.append((np.conj(l), u.conj(), res))
    logger.warning("stability_method='stokes' is experimental: a mode that the coarse grid misses is not found. "
                   "Confirm the stability with 'arnoldi' or 'two-grid'.")
    found.sort(key=lambda mode: -mode[0].real)
    growthrate = np.array([mode[0] for mode in found])
    return (growthrate, np.exp(growthrate*Tp), lambda cols: np.array([found[i][1] for i in cols]).T,
            np.array([mode[2] for mode in found]))
