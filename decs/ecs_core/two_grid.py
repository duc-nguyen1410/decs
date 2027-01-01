"""
Growth rates with the help of a coarser grid (stability_method='two-grid').

The idea
--------
We look for the leading eigenvalues mu of the linearised return map DG (see stability.py). Every product
DG v costs one simulation on the full grid. But the slow modes of a flow are mostly large-scale, and a
coarser grid of the same model describes large scales nearly as well, at a fraction of the cost. So the
coarse grid is used to find the modes and to correct them, and the fine grid only to measure their error.

The steps (a Davidson iteration)
--------------------------------
1. Arnoldi on the coarse grid. Its leading modes, moved to the fine grid, are the first basis V.
2. The best modes (mu, u) that can be combined from V, and their true errors on the fine grid,
   the residuals r = DG u - mu u (the Rayleigh-Ritz method).
3. Add the correction -M^-1 r of one mode to V, kept orthogonal to the leading modes; back to 2 until all
   r are small.

M^-1 stands for the inverse of DG - s, with s = mu, which we cannot compute. It is approximated: small
scales decay during Tp, so DG v ~ 0 there, and only the large scales need the coarse grid. Let R cut a
state to the coarse grid, P fill it up with zeros again (decs.tools.change_grid), and DG_c be the linearised
return map on the coarse grid. Then

    M^-1 v = P (DG_c - s)^-1 R v - (v - P R v)/s

Each pass of 2-3 needs one simulation (flow map) on the fine grid, two for a complex mode. The coarse grid
only decides how fast this converges, not the result: the residuals are those of the fine grid. A mode
that the coarse grid does not have at all can be missed, however.

For the same reason the coarse basis of one point of a continuation serves the next one as it is (with
arnoldi_warm_start): step 1 is replaced by the modes of the previous point.

Only the return map is used, so the method applies to equilibria, traveling waves and (relative) periodic
orbits of every model.

How to read this file
---------------------
    1. The iteration           stability_two_grid() and its steps: start here
    2. The correction          M^-1 and its use
    3. The two grids           the coarse model, and moving states between the grids
    4. The map and the basis   DG on one grid, and the vectors V with their images

docs/preconditioning.md explains the options and shows measurements.

MPI: as in stability.py, the bases are stored on rank 0 (the first process) only.
"""
import copy
import logging
import os
import numpy as np
import scipy.linalg
from decs.tools.change_grid import change_grid
from .arnoldi import add_to_history, arnoldi, neutral_basis, ritz, start_history, start_vector
from .krylov import is_root, bcast_value, bcast_array

logger = logging.getLogger(__name__)


# ======================================================================
# 1. The iteration
# ======================================================================
def stability_two_grid(solver, xi):
    """Leading eigenvalues of DG at the solution xi, with corrections from the coarse grid.

    Uses at most Neigen vectors on the fine grid. Stops once the arnoldi_nconv leading modes have a
    relative residual below arnoldi_tol (None: 1e-5).
    Returns (growthrate, eigenvalues, ritz_vectors, res) as _stability_arnoldi in stability.py."""
    comm, model = solver.comm, solver.model
    nconv, tol = solver.arnoldi_nconv, solver.arnoldi_tol or 1e-5
    x0, Tp, *shifts = solver.unpack_xi(xi)

    # the two grids
    coarse_model = _coarse_model(solver)
    to_coarse, to_fine = _mover(model, coarse_model), _mover(coarse_model, model)
    _set_coarse_time_step(solver, coarse_model, x0, to_coarse)
    fine = _Level(solver, model, x0, Tp, shifts)
    coarse = _Level(solver, coarse_model, to_coarse(x0), Tp, shifts)

    # the first modes, and the coarse basis used for the corrections
    basis = _Basis(fine, model.size(), solver.Neigen, comm)
    kept = _usable_coarse_basis(solver, coarse_model.sizes, Tp)
    if kept is not None:
        coarse_basis = _start_from_previous_point(solver, kept, coarse, basis, to_fine, Tp)
    else:
        coarse_basis = _start_from_coarse_arnoldi(solver, coarse, basis, to_coarse, to_fine, Tp)

    history = os.path.join(solver.odir, 'stability', 'coarse_history.csv')
    if is_root(comm):
        start_history(history, 'fine_maps,coarse_maps', nconv)
    while True:
        lam, mu, Y, res = basis.ritz(Tp)
        n = min(nconv, basis.m)  # the basis may still have fewer vectors than wanted modes
        relative = res[:n]/np.abs(mu[:n])
        if is_root(comm):
            add_to_history(history, [fine.maps, coarse.maps], lam, relative, nconv)
        logger.info(f"Coarse-preconditioned stability: {fine.maps} fine and {coarse.maps} coarse flow maps, "
                    f"max relative residual of the {nconv} leading modes {relative.max():.2e}")
        open_modes = np.where(relative >= tol)[0]
        converged = open_modes.size == 0
        if converged:
            break
        correction = _correction(basis, coarse_basis, to_coarse, to_fine, mu[:n], Y, open_modes[0])
        if not _add_correction(basis, correction):  # Neigen vectors used, or no new direction
            logger.warning(f"Coarse-preconditioned stability not converged after {fine.maps} fine flow maps: "
                           f"relative residuals {', '.join(f'{v:.1e}' for v in relative)} "
                           f"(tolerance {tol:.0e}).")
            break

    def ritz_vectors(cols):
        return basis.combine(Y[:, np.asarray(cols, dtype=int)])

    solver._coarse_basis = None
    if solver.arnoldi_warm_start:  # the leading modes start the next analysis (continuation)
        solver.stability_guess = list(ritz_vectors(range(n)).T)
        built = fine.maps if kept is None else kept.maps
        # If this analysis needed many more flow maps than the one that built the coarse basis, the basis
        # is too old. It is then not kept, and the next analysis builds a new one.
        if converged and fine.maps <= 1.5*built:
            solver._coarse_basis = _Kept(coarse_basis, coarse_model.sizes, Tp, built)
    return lam, mu, ritz_vectors, res


def _usable_coarse_basis(solver, sizes, Tp):
    """The coarse basis kept from the previous analysis (_Kept), or None if a new one must be built."""
    kept = solver._coarse_basis
    if solver.arnoldi_warm_start and solver.stability_guess is not None and kept is not None \
            and kept.fits(sizes, Tp):
        return kept
    return None


def _start_from_coarse_arnoldi(solver, coarse, basis, to_coarse, to_fine, Tp):
    """First analysis: find the leading modes by Arnoldi on the coarse grid, to a loose tolerance, and put
    them into the fine `basis`. Returns the coarse basis, which is kept for the corrections."""
    nconv, model, comm = solver.arnoldi_nconv, coarse.solver.model, solver.comm

    def found(H, k):
        _, mu, res, _ = ritz(H, Tp)
        return k >= 2*nconv and np.max(res[:nconv]/np.abs(mu[:nconv])) < 1e-3

    guess = solver.stability_guess
    if guess is not None:
        guess = [to_coarse(np.asarray(v)) for v in guess]
    start = start_vector(model.size(), guess) if is_root(comm) else None
    Q, H = arnoldi(coarse.derivative, start, solver.coarse_krylov, coarse.project, comm, found)
    # room for the vectors that the corrections will add
    coarse_basis = _Basis(coarse, model.size(), solver.coarse_krylov + 10*solver.Neigen, comm)
    coarse_basis.load_arnoldi(Q, H)
    del Q  # it is large, and coarse_basis has its own copy

    lam, mu, Y, _ = coarse_basis.ritz(Tp)
    logger.info(f"Coarse grid {tuple(model.sizes)}: {coarse_basis.m} vectors, leading growth rates "
                + ', '.join(f'{v:.6g}' for v in lam[:nconv]))
    for j in range(min(nconv, coarse_basis.m)):
        if mu[j].imag >= 0:  # one mode of a complex pair is enough: extend() adds both parts of it
            basis.extend(to_fine(coarse_basis.combine(Y[:, j])))
    return coarse_basis


def _start_from_previous_point(solver, kept, coarse, basis, to_fine, Tp):
    """Next point of a continuation: put the modes of the previous point into the fine `basis`. Returns
    the coarse basis of the previous point. Its images DG_c V are the old ones: that is good enough,
    because only the corrections use them."""
    nconv, model = solver.arnoldi_nconv, coarse.solver.model
    coarse_basis = kept.basis
    coarse_basis.level = coarse
    if coarse_basis.m > solver.coarse_krylov:
        coarse_basis.reduce(solver.coarse_krylov)
    for u in solver.stability_guess:
        basis.extend(np.asarray(u))

    # Another mode may have moved up among the leading ones since then. Measure some coarse modes again at
    # this point, and add a leading one if the fine basis does not contain it (more than half is missing).
    n_checked = max(2*nconv, 6)
    check = _Basis(coarse, model.size(), 2*n_checked, solver.comm)
    _, mu, Y, _ = coarse_basis.ritz(Tp)
    for j in range(min(n_checked, coarse_basis.m)):
        if mu[j].imag >= 0:
            check.extend(coarse_basis.combine(Y[:, j]))
    _, mu, Y, _ = check.ritz(Tp)
    for j in range(min(nconv, check.m)):
        if mu[j].imag >= 0:
            u = to_fine(check.combine(Y[:, j]))
            missing = u - basis.combine(basis.coefficients(u))
            if np.linalg.norm(missing) > 0.5*np.linalg.norm(u):
                basis.extend(u)
    logger.info(f"Coarse grid {tuple(model.sizes)}: {coarse_basis.m} vectors of the previous point, "
                f"{coarse.maps} new flow maps")
    return coarse_basis


class _Kept:
    """The coarse basis of one analysis, kept for the next one. maps: number of fine flow maps of the
    analysis that built it."""

    def __init__(self, basis, sizes, Tp, maps):
        # basis.level refers to the solver. Without this line the memory of the last Newton solve (its
        # factorisation and vectors) would stay in use.
        basis.level = None
        self.basis, self.sizes, self.Tp, self.maps = basis, tuple(sizes), Tp, maps

    def fits(self, sizes, Tp):
        """True if the basis can be used on the coarse grid `sizes` with the period Tp."""
        return self.sizes == tuple(sizes) and abs(Tp - self.Tp) < 0.1*self.Tp


# ======================================================================
# 2. The correction
# ======================================================================
def _correction(basis, coarse_basis, to_coarse, to_fine, mu, Y, t):
    """Correction of the leading mode number t: -M^-1 r, r its residual, made orthogonal to the leading
    modes (Jacobi-Davidson form). mu: the leading eigenvalues; Y: their coefficients in the basis.
    Returns a real vector for a real mode, else a complex one."""
    real = abs(mu[t].imag) <= 1e-12*abs(mu[t])
    s, y = (mu[t].real, Y[:, t].real) if real else (mu[t], Y[:, t])
    u = basis.combine(y)
    r = basis.images(y) - s*u

    def precondition(v):  # M^-1 v
        v_coarse = to_coarse(v)
        return to_fine(_solve_coarse(coarse_basis, v_coarse, s)) - (v - to_fine(v_coarse))/s

    # The correction must bring something new, so it stays orthogonal to the leading modes X. Of a complex
    # pair, one mode is enough: its real and imaginary parts span both.
    X = [u]
    for j in range(mu.size):
        if j == t or mu[j].imag < 0 or abs(mu[j] - np.conj(s)) <= 1e-12*abs(s):
            continue
        z = basis.combine(Y[:, j])
        X += [z.real, z.imag] if mu[j].imag > 0 else [z.real]
    Mr, MX = precondition(r), np.array([precondition(z) for z in X]).T
    X = np.array(X).T
    # -M^-1 r plus the combination of M^-1 X that makes the sum orthogonal to X
    return -Mr + MX @ np.linalg.lstsq(X.conj().T @ MX, X.conj().T @ Mr, rcond=None)[0]


def _add_correction(basis, correction):
    """Add the correction (for a complex one, both parts) to the basis; False if nothing was added."""
    added = basis.add(correction.real)
    if np.iscomplexobj(correction):
        added = basis.add(correction.imag) or added
    return added


def _solve_coarse(basis, b, s, tol=0.1, max_new=40):
    """(DG_c - s)^-1 b, where DG_c is known only on the stored coarse basis; outside it, DG_c is taken as 0.
    While the error is above tol |b|, the basis is extended with it, by at most max_new vectors (twice as
    many if b or s is complex)."""
    for i in range(max_new + 1):
        c = basis.coefficients(b)
        y = np.linalg.solve(basis.G[:basis.m, :basis.m] - s*np.eye(basis.m), c)
        error = b - basis.images(y) + s*basis.combine(y)
        if np.linalg.norm(error) <= tol*np.linalg.norm(b) or i == max_new or not basis.add(error.real):
            break
        if np.iscomplexobj(error):
            basis.add(error.imag)
    return basis.combine(y) - (b - basis.combine(c))/s


# ======================================================================
# 3. The two grids
# ======================================================================
def coarse_grid(sizes, coarse, smallest=16):
    """The coarse grid of `sizes`: `coarse` itself if it is a grid, else that fraction of the points in
    each direction (even, and not below `smallest`: a direction with few points is kept)."""
    if np.ndim(coarse) > 0:
        return tuple(coarse)
    return tuple(min(n, max(2*round(n*coarse/2), smallest)) for n in sizes)


def _coarse_model(solver):
    """The solver's model on its coarse grid. It is built once and built again only if the grid or a
    parameter has changed."""
    model, sizes = solver.model, coarse_grid(solver.model.sizes, solver.coarse_sizes)
    if len(sizes) != model.dim or any(c > f for c, f in zip(sizes, model.sizes)):
        raise ValueError(f"coarse_sizes must be a fraction (e.g. 1/2) or a grid no finer than "
                         f"{tuple(model.sizes)}; got {sizes}")
    params = dict(model.params, init_dt=solver.coarse_dt or model.init_dt)
    key = (type(model), repr(sorted(params.items(), key=lambda item: item[0])), tuple(sizes),
           tuple(model.bounds))
    if solver._coarse is None or solver._coarse[0] != key:
        solver._coarse = (key, type(model)(params, tuple(sizes), model.bounds, model.bounded, model.dealias,
                                           comm=model.comm))
    coarse = solver._coarse[1]
    for name in ('use_CFL', 'CFL_cadence', 'CFL_safety', 'CFL_threshold', 'CFL_min_change', 'CFL_max_change',
                 'CFL_max_dt'):
        setattr(coarse, name, getattr(model, name))
    return coarse


def _set_coarse_time_step(solver, coarse_model, x0, to_coarse):
    """Give the coarse model the CFL number of the fine grid (the CFL number tells how many grid cells the
    flow crosses in one step). A coarser grid then takes larger steps. Not done if the user gave coarse_dt,
    if the step adapts itself (use_CFL), or if the first field of the model is not a velocity."""
    model = solver.model
    if not solver.coarse_dt and not model.use_CFL and len(model.fields[0].tensorsig) > 0:
        frequency, coarse_frequency = model.cfl_frequency(x0), coarse_model.cfl_frequency(to_coarse(x0))
        if coarse_frequency > 0:
            coarse_model.init_dt = model.init_dt*frequency/coarse_frequency


def _mover(old, new):
    """A function that moves a real or complex state vector from the grid of model `old` to that of `new`."""
    def move(v):
        if np.iscomplexobj(v):
            return move(v.real) + 1j*move(v.imag)
        old.set_state(v)
        return change_grid(old, new)
    return move


# ======================================================================
# 4. The map and the basis
# ======================================================================
class _Level:
    """The linearised return map DG at the state x, on the grid of `model`, without the neutral directions.
    maps counts the products with DG, i.e. the simulations."""

    def __init__(self, solver, model, x, Tp, shifts):
        self.solver = copy.copy(solver)  # same options and maps, on this grid
        self.solver.model = model
        self.x, self.args, self.maps = x, (Tp, *shifts), 0
        self.phi = self.solver.return_map(x, *self.args)
        self.neutral = neutral_basis(self.solver, x) if solver.projectNeutralDrift else []

    def project(self, v):
        """v without its part along the neutral directions."""
        for u in self.neutral:
            v = v - u*np.vdot(u, v)
        return v

    def derivative(self, v):
        """DG v: one simulation."""
        self.maps += 1
        return self.solver.return_map_derivative(self.x, v, self.phi, *self.args)

    def apply(self, v):
        """DG v with the neutral directions removed before and after."""
        return self.project(self.derivative(self.project(v)))


class _Basis:
    """An orthonormal basis V, its images W = A V (A is the map of `level`) and the small matrix
    G = V^T W, which is A as seen by the basis. m is the number of vectors stored, capacity the maximum.
    V and W are stored on rank 0; G and all vectors passed in and out are the same on every rank."""

    def __init__(self, level, n, capacity, comm):
        self.level, self.comm, self.m, self.capacity = level, comm, 0, capacity
        self.G = np.zeros((capacity, capacity))
        self.V = self.W = None
        if is_root(comm):
            self.V = np.zeros((n, capacity), order='F')
            self.W = np.zeros((n, capacity), order='F')

    def load_arnoldi(self, Q, H):
        """Start from the result of arnoldi, A Q[:, :k] = Q H (Q, H on rank 0)."""
        if is_root(self.comm):
            k = np.count_nonzero(np.any(Q[:, :-1] != 0, axis=0))  # fewer than H has if it closed early
            self.V[:, :k], self.W[:, :k] = Q[:, :k], Q @ H[:, :k]
            self.G[:k, :k] = H[:k, :k]
        self.m = bcast_value(self.comm, k if is_root(self.comm) else None)
        self.G = bcast_array(self.comm, self.G)

    def _on_root(self, f):
        """The array f(), computed on rank 0 and sent to every rank."""
        return bcast_array(self.comm, f() if is_root(self.comm) else None)

    def coefficients(self, v):
        """V^T v: how much of each basis vector is in v."""
        return self._on_root(lambda: self.V[:, :self.m].T @ v)

    def combine(self, y):
        """V y: the vector with the coefficients y."""
        return self._on_root(lambda: self.V[:, :self.m] @ y)

    def images(self, y):
        """W y = A (V y), without a new simulation."""
        return self._on_root(lambda: self.W[:, :self.m] @ y)

    def add(self, v):
        """Add the real vector v and its image (one simulation). Returns False, and adds nothing, if the
        basis contains v already or is full."""
        if self.m == self.capacity:
            return False
        v = self.level.project(v)
        norm = np.linalg.norm(v)
        # Take out what the basis contains already. Twice: if little of v is left, the round-off of the
        # first time is no longer small compared with it.
        for _ in range(2):
            v = v - self.combine(self.coefficients(v))
        left = np.linalg.norm(v)
        if not left > 1e-8*norm:  # written this way, it also refuses a NaN
            return False
        v = v/left
        w = self.level.apply(v)
        m = self.m
        if is_root(self.comm):
            self.V[:, m], self.W[:, m] = v, w
            self.G[:m+1, m] = self.V[:, :m+1].T @ w
            self.G[m, :m] = v @ self.W[:, :m]
        self.G = bcast_array(self.comm, self.G)
        self.m = m + 1
        return True

    def extend(self, u):
        """Add u, or the real and imaginary parts of a complex u."""
        self.add(u.real)
        if np.iscomplexobj(u) and np.linalg.norm(u.imag) > 1e-10*np.linalg.norm(u):
            self.add(u.imag)

    def reduce(self, k):
        """Keep only the k modes with the largest |eigenvalue| of G (k+1 if a complex pair would be cut).
        The Schur form of G gives an orthonormal basis of the space that these modes span."""
        if is_root(self.comm):
            G = self.G[:self.m, :self.m]
            smallest = np.sort(np.abs(np.linalg.eigvals(G)))[-k]*(1 - 1e-10)
            T, Z, k = scipy.linalg.schur(G, sort=lambda re, im: np.hypot(re, im) >= smallest)
            for B in (self.V, self.W):  # in place, by blocks of rows: no second copy of the basis
                for i in range(0, B.shape[0], 4096):
                    B[i:i+4096, :k] = B[i:i+4096, :self.m] @ Z[:, :k]
            self.G[:k, :k] = T[:k, :k]
        self.m = bcast_value(self.comm, k)
        self.G = bcast_array(self.comm, self.G)

    def ritz(self, Tp):
        """The best approximate modes in the basis, most unstable first (Rayleigh-Ritz method). Returns
        (growth rates, eigenvalues mu, eigenvectors of G as columns, residuals |A u - mu u|)."""
        out = None
        if is_root(self.comm):
            m = self.m
            mu, Y = scipy.linalg.eig(self.G[:m, :m])
            with np.errstate(divide='ignore'):  # mu = 0 gives the growth rate -infinity
                lam = np.log(mu)/Tp
            order = np.argsort(-lam.real, kind='stable')
            lam, mu, Y = lam[order], mu[order], Y[:, order]
            res = np.array([np.linalg.norm(self.W[:, :m] @ y - s*(self.V[:, :m] @ y))
                            for s, y in zip(mu, Y.T)])
            out = lam, mu, Y, res
        return bcast_value(self.comm, out)
