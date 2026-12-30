"""
Stability with a coarse-grid preconditioner (stability_method='two-grid'): the leading eigenvalues
of the linearised return map DG by a Davidson iteration whose corrections are computed on a
coarser grid of the same model.

The slow modes of a flow are mostly large-scale, and small scales decay over Tp (DG v ~ 0 there).
With R / P = spectral truncation / zero padding (tools.change_grid) and DG_c the linearised return
map on the coarse grid, (DG - s)^-1 is approximated by

    M^-1 v = P (DG_c - s)^-1 R v - (v - P R v)/s

1. Arnoldi on the coarse grid; its leading modes, moved to the fine grid, are the first subspace V.
2. Rayleigh-Ritz on V gives (mu, u) and the true residual r = DG u - mu u of the leading modes.
3. V is extended by -M^-1 r, kept orthogonal to the leading modes; back to 2 until r is small.

Each pass of 2-3 needs one flow map of the fine grid (two for a complex mode). The coarse grid only
decides how fast this converges, not the result: residuals are those of the fine-grid DG. A mode that
the coarse grid does not have at all can be missed, however.

For the same reason the coarse basis of one point of a continuation serves the next one as it is (with
arnoldi_warm_start): step 1 is replaced by the modes of the previous point.

Only the return map is used, so it applies to equilibria, traveling waves and (relative) periodic
orbits of every model. MPI: as in stability.py, the bases are stored on rank 0 only.
"""
import copy
import logging
import os
import numpy as np
import scipy.linalg
from tools.change_grid import change_grid
from .arnoldi import arnoldi, neutral_basis, ritz, start_vector
from .krylov import is_root, bcast_value, bcast_array

logger = logging.getLogger(__name__)


class _Level:
    """The return map linearised about x on the grid of `model`, without the neutral directions."""

    def __init__(self, solver, model, x, Tp, shifts, neutral_basis):
        self.solver = copy.copy(solver)        # same options and maps, on this grid
        self.solver.model = model
        self.x, self.args, self.maps = x, (Tp, *shifts), 0
        self.phi = self.solver.return_map(x, *self.args)
        self.neutral = neutral_basis(self.solver, x) if solver.projectNeutralDrift else []

    def project(self, v):
        for u in self.neutral:
            v = v - u*np.vdot(u, v)
        return v

    def derivative(self, v):
        self.maps += 1
        return self.solver.return_map_derivative(self.x, v, self.phi, *self.args)

    def apply(self, v):
        return self.project(self.derivative(self.project(v)))


class _Basis:
    """Orthonormal basis V, its images W = A V and G = V^T W. V and W are stored on rank 0; G and
    all vectors passed in and out are the same on every rank."""

    def __init__(self, level, n, capacity, comm):
        self.level, self.comm, self.m, self.capacity = level, comm, 0, capacity
        self.G = np.zeros((capacity, capacity))
        self.V = self.W = None
        if is_root(comm):
            self.V = np.zeros((n, capacity), order='F')
            self.W = np.zeros((n, capacity), order='F')

    def load_arnoldi(self, Q, H):
        """Start from an Arnoldi factorisation A Q[:, :k] = Q H (Q, H on rank 0)."""
        if is_root(self.comm):
            k = np.count_nonzero(np.any(Q[:, :-1] != 0, axis=0))   # fewer than H has if it closed early
            self.V[:, :k], self.W[:, :k] = Q[:, :k], Q @ H[:, :k]
            self.G[:k, :k] = H[:k, :k]
        self.m = bcast_value(self.comm, k if is_root(self.comm) else None)
        self.G = bcast_array(self.comm, self.G)

    def _on_root(self, f):
        return bcast_array(self.comm, f() if is_root(self.comm) else None)

    def coefficients(self, v):
        return self._on_root(lambda: self.V[:, :self.m].T @ v)

    def combine(self, y):
        return self._on_root(lambda: self.V[:, :self.m] @ y)

    def images(self, y):
        return self._on_root(lambda: self.W[:, :self.m] @ y)

    def add(self, v):
        """Append v (real) and its image; False if v is in the span already or the basis is full."""
        if self.m == self.capacity:
            return False
        v = self.level.project(v)
        norm = np.linalg.norm(v)
        for _ in range(2):
            v = v - self.combine(self.coefficients(v))
        left = np.linalg.norm(v)
        if not left > 1e-8*norm:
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
        """Append u, or the real and imaginary parts of a complex u."""
        self.add(u.real)
        if np.iscomplexobj(u) and np.linalg.norm(u.imag) > 1e-10*np.linalg.norm(u):
            self.add(u.imag)

    def reduce(self, k):
        """Keep only the invariant subspace of G of its k eigenvalues of largest modulus (k+1 if a pair is cut)."""
        if is_root(self.comm):
            G = self.G[:self.m, :self.m]
            smallest = np.sort(np.abs(np.linalg.eigvals(G)))[-k]*(1 - 1e-10)
            T, Z, k = scipy.linalg.schur(G, sort=lambda re, im: np.hypot(re, im) >= smallest)
            for B in (self.V, self.W):         # in place, by blocks of rows
                for i in range(0, B.shape[0], 4096):
                    B[i:i+4096, :k] = B[i:i+4096, :self.m] @ Z[:, :k]
            self.G[:k, :k] = T[:k, :k]
        self.m = bcast_value(self.comm, k)
        self.G = bcast_array(self.comm, self.G)

    def ritz(self, Tp):
        """(growth rates, multipliers, eigenvectors of G, residuals |A u - mu u|), most unstable first."""
        out = None
        if is_root(self.comm):
            m = self.m
            mu, Y = scipy.linalg.eig(self.G[:m, :m])
            with np.errstate(divide='ignore'):
                lam = np.log(mu)/Tp
            i = np.argsort(-lam.real, kind='stable')
            lam, mu, Y = lam[i], mu[i], Y[:, i]
            res = np.array([np.linalg.norm(self.W[:, :m] @ y - s*(self.V[:, :m] @ y)) for s, y in zip(mu, Y.T)])
            out = lam, mu, Y, res
        return bcast_value(self.comm, out)


class _Kept:
    """The coarse basis of one analysis for the next one; maps: fine flow maps of the analysis that built it."""

    def __init__(self, basis, sizes, Tp, maps):
        basis.level = None                     # it refers to the solver: the memory of its last Newton solve would stay in use
        self.basis, self.sizes, self.Tp, self.maps = basis, tuple(sizes), Tp, maps

    def fits(self, sizes, Tp):
        return self.sizes == tuple(sizes) and abs(Tp - self.Tp) < 0.1*self.Tp


def _solve_coarse(basis, b, s, tol=0.1, max_new=40):
    """(DG_c - s)^-1 b by Galerkin projection on the stored coarse basis, which is extended with the
    residual until that is below tol |b|; outside the basis DG_c is taken as 0."""
    for i in range(max_new + 1):
        c = basis.coefficients(b)
        y = np.linalg.solve(basis.G[:basis.m, :basis.m] - s*np.eye(basis.m), c)
        rho = b - basis.images(y) + s*basis.combine(y)
        if np.linalg.norm(rho) <= tol*np.linalg.norm(b) or i == max_new or not basis.add(rho.real):
            break
        if np.iscomplexobj(rho):
            basis.add(rho.imag)
    return basis.combine(y) - (b - basis.combine(c))/s


def coarse_grid(sizes, coarse, smallest=16):
    """The coarse grid of `sizes`: `coarse` itself if it is a grid, else that fraction of the points in
    each direction (even, and not below `smallest`: a direction with few points is kept)."""
    if np.ndim(coarse) > 0:
        return tuple(coarse)
    return tuple(min(n, max(2*round(n*coarse/2), smallest)) for n in sizes)


def _coarse_model(solver):
    """The solver's model on its coarse grid, rebuilt only when something changes."""
    model, sizes = solver.model, coarse_grid(solver.model.sizes, solver.coarse_sizes)
    if len(sizes) != model.dim or any(c > f for c, f in zip(sizes, model.sizes)):
        raise ValueError(f"coarse_sizes must be a fraction (e.g. 1/2) or a grid no finer than {tuple(model.sizes)}; got {sizes}")
    params = dict(model.params, init_dt=solver.coarse_dt or model.init_dt)
    key = (type(model), repr(sorted(params.items(), key=lambda kv: kv[0])), tuple(sizes), tuple(model.bounds))
    if solver._coarse is None or solver._coarse[0] != key:
        solver._coarse = (key, type(model)(params, tuple(sizes), model.bounds, model.bounded, model.dealias, comm=model.comm))
    coarse = solver._coarse[1]
    for name in ('use_CFL', 'CFL_cadence', 'CFL_safety', 'CFL_threshold', 'CFL_min_change', 'CFL_max_change', 'CFL_max_dt'):
        setattr(coarse, name, getattr(model, name))
    return coarse


def _mover(old, new):
    """The map of a real or complex vector from the grid of the model `old` to that of `new`."""
    def move(v):
        if np.iscomplexobj(v):
            return move(v.real) + 1j*move(v.imag)
        old.set_state(v)
        return change_grid(old, new)
    return move


def stability_two_grid(solver, xi):
    """Leading eigenvalues of DG by the coarse-grid preconditioned Davidson iteration. At most Neigen
    fine-grid vectors; stops once the arnoldi_nconv leading modes have relative residual below
    arnoldi_tol (None: 1e-5). Returns (growthrate, eigenvalues, ritz_vectors, res) as _stability_arnoldi."""
    comm, model, root = solver.comm, solver.model, is_root(solver.comm)
    nev, tol = solver.arnoldi_nconv, solver.arnoldi_tol or 1e-5
    x0, Tp, *shifts = solver.unpack_xi(xi)
    cmodel = _coarse_model(solver)

    down, up = _mover(model, cmodel), _mover(cmodel, model)
    if not solver.coarse_dt and not model.use_CFL and len(model.fields[0].tensorsig) > 0:
        freq, cfreq = model.cfl_frequency(x0), cmodel.cfl_frequency(down(x0))
        if cfreq > 0:                          # the CFL number of the fine grid
            cmodel.init_dt = model.init_dt*freq/cfreq
    fine = _Level(solver, model, x0, Tp, shifts, neutral_basis)
    coarse = _Level(solver, cmodel, down(x0), Tp, shifts, neutral_basis)

    basis = _Basis(fine, model.size(), solver.Neigen, comm)
    guess, kept = solver.stability_guess, solver._coarse_basis
    warm = solver.arnoldi_warm_start and guess is not None and kept is not None and kept.fits(cmodel.sizes, Tp)
    if warm:
        # modes of the previous point, and its coarse basis with the old images: only the corrections use them
        cbasis = kept.basis
        cbasis.level = coarse
        if cbasis.m > solver.coarse_krylov:
            cbasis.reduce(solver.coarse_krylov)
        for u in guess:
            basis.extend(np.asarray(u))
        # a mode that has moved up among the leading ones since then: p coarse modes at this point
        p = max(2*nev, 6)
        check = _Basis(coarse, cmodel.size(), 2*p, comm)
        _, mu, Y, _ = cbasis.ritz(Tp)
        for j in range(min(p, cbasis.m)):
            if mu[j].imag >= 0:
                check.extend(cbasis.combine(Y[:, j]))
        _, mu, Y, _ = check.ritz(Tp)
        for j in range(min(nev, check.m)):
            if mu[j].imag >= 0:
                u = up(check.combine(Y[:, j]))
                if np.linalg.norm(u - basis.combine(basis.coefficients(u))) > 0.5*np.linalg.norm(u):
                    basis.extend(u)
        logger.info(f"Coarse grid {tuple(cmodel.sizes)}: {cbasis.m} vectors of the previous point, "
                    f"{coarse.maps} new flow maps")
    else:
        # leading modes of the coarse grid to a loose tolerance; the basis is kept for the corrections
        def found(H, k):
            _, mu, res, _ = ritz(H, Tp)
            return k >= 2*nev and np.max(res[:nev]/np.abs(mu[:nev])) < 1e-3
        if guess is not None:
            guess = [down(np.asarray(v)) for v in guess]
        r = start_vector(cmodel.size(), guess) if root else None
        Q, H = arnoldi(coarse.derivative, r, solver.coarse_krylov, coarse.project, comm, found)
        cbasis = _Basis(coarse, cmodel.size(), solver.coarse_krylov + 10*solver.Neigen, comm)
        cbasis.load_arnoldi(Q, H)
        del Q
        lam, mu, Y, _ = cbasis.ritz(Tp)
        logger.info(f"Coarse grid {tuple(cmodel.sizes)}: {cbasis.m} vectors, leading growth rates "
                    + ', '.join(f'{v:.6g}' for v in lam[:nev]))
        for j in range(min(nev, cbasis.m)):
            if mu[j].imag >= 0:
                basis.extend(up(cbasis.combine(Y[:, j])))

    history = os.path.join(solver.odir, 'stability', 'coarse_history.csv')
    if root:
        os.makedirs(os.path.dirname(history), exist_ok=True)
        with open(history, 'w') as f:
            f.write('fine_maps,coarse_maps,' + ','.join(f'lambda_real_{i},lambda_imag_{i},residual_{i}'
                                                        for i in range(nev)) + '\n')
    while True:
        lam, mu, Y, res = basis.ritz(Tp)
        n = min(nev, basis.m)
        rel = res[:n]/np.abs(mu[:n])
        if root:
            cells = [f'{lam[i].real:.10e},{lam[i].imag:.10e},{rel[i]:.3e}' for i in range(n)] + [',,']*(nev - n)
            with open(history, 'a') as f:
                f.write(f'{fine.maps},{coarse.maps},' + ','.join(cells) + '\n')
        logger.info(f"Coarse-preconditioned stability: {fine.maps} fine and {coarse.maps} coarse flow maps, "
                    f"max relative residual of the {nev} leading modes {rel.max():.2e}")
        open_modes = np.where(rel >= tol)[0]
        converged = open_modes.size == 0
        if converged:
            break
        # correction of the first mode that has not converged
        t = open_modes[0]
        real = abs(mu[t].imag) <= 1e-12*abs(mu[t])
        s, y = (mu[t].real, Y[:, t].real) if real else (mu[t], Y[:, t])
        u = basis.combine(y)
        r = basis.images(y) - s*u

        def precondition(v):
            vc = down(v)
            return up(_solve_coarse(cbasis, vc, s)) - (v - up(vc))/s

        X = [u]                                # the correction stays orthogonal to the leading modes
        for j in range(n):
            if j == t or mu[j].imag < 0 or abs(mu[j] - np.conj(s)) <= 1e-12*abs(s):
                continue
            z = basis.combine(Y[:, j])
            X += [z.real, z.imag] if mu[j].imag > 0 else [z.real]
        Mr, MX = precondition(r), np.array([precondition(z) for z in X]).T
        X = np.array(X).T
        d = -Mr + MX @ np.linalg.lstsq(X.conj().T @ MX, X.conj().T @ Mr, rcond=None)[0]
        added = basis.add(d.real)
        if not real:
            added = basis.add(d.imag) or added
        if not added:                          # Neigen vectors used, or no new direction
            logger.warning(f"Coarse-preconditioned stability not converged after {fine.maps} fine flow maps: "
                           f"relative residuals {', '.join(f'{v:.1e}' for v in rel)} (tolerance {tol:.0e}).")
            break

    ritz_vectors = lambda cols: basis.combine(Y[:, np.asarray(cols, dtype=int)])
    solver._coarse_basis = None
    if solver.arnoldi_warm_start:              # leading modes: start of the next analysis (continuation)
        solver.stability_guess = list(ritz_vectors(range(n)).T)
        built = kept.maps if warm else fine.maps
        if converged and fine.maps <= 1.5*built:   # else the coarse basis is too old: the next analysis builds a new one
            solver._coarse_basis = _Kept(cbasis, cmodel.sizes, Tp, built)
    return lam, mu, ritz_vectors, res
