"""
Sparse salinity solve, preconditioner of Newton with one implicit step (ECSSolver options steady_dt
and salt_solve).

The step inverts the linear terms only; the flow of the state, u.grad(s), is explicit. Salinity
diffuses slowly, so this term is large and GMRES stalls (docs/preconditioning.md). Here the salinity
part of A = DG - I is inverted with the flow included,

    dt*(kappa*lap - (U + u).grad) z_s = [1 - dt*(kappa*lap - U.grad)] v_s - dt*v_u.grad(s),   z = -v otherwise

(U background velocity, u the velocity and s the salinity of the state, v_u the velocity part of v).
The left-hand side is a sparse matrix on the grid (third-order upwind-biased, second-order diffusion),
factorised once per Newton step. It only steers GMRES: the linear system stays the spectral one.

Imposed symmetries: the unknowns are the values at one grid point per group orbit, so a group of 8
leaves 1/8 of them, which makes the factorisation much cheaper in 3-D. On the patterns the symmetries
forbid, DG = 0 and A = -1, hence z = -v there.

MPI: factorised and applied on rank 0, like all the Krylov algebra (krylov.py).
"""
import logging
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from physics.symmetry import _affine_map
from .krylov import is_root

logger = logging.getLogger(__name__)


def orbit_basis(sizes, sigma):
    """(E, kept): sparse E with orthonormal columns, one per orbit of the grid points under the group
    sigma, so that E E^T projects a scalar on the symmetric fields, and one grid point of each orbit."""
    dim, n = len(sizes), int(np.prod(sizes))
    axes = [0, 1, 2] if dim == 3 else [0, 2]
    points = np.indices(sizes).reshape(dim, n)
    images, signs = np.arange(n)[None], np.ones((1, n))
    for g, order in zip(sigma.generators, sigma.group_orders(dim)):
        L, b = _affine_map(g, dim, False)               # (sigma s)(p) = sz*s(L p + b)
        L = L[np.ix_(axes, axes)]*np.array(sizes, dtype=object)[:, None]
        shift = b[axes]*np.array(sizes, dtype=object)
        if any(v % N for row in L for v, N in zip(row, sizes)) or any(v % 1 for v in shift):
            raise ValueError(f"salt_solve: the symmetry {g} does not map grid points to grid points; "
                             "move the state so that its shifts are 0 or 1/2 (tools/symmetry_search.py).")
        target = (L//np.array(sizes, dtype=object)).astype(int) @ points + shift.astype(int)[:, None]
        p = np.ravel_multi_index(tuple(target % np.array(sizes)[:, None]), sizes)
        powers = [(images, signs)]
        for _ in range(order - 1):
            powers.append((p[powers[-1][0]], g.sz*powers[-1][1]))
        images, signs = (np.concatenate(a) for a in zip(*powers))
    first = images.min(axis=0)                          # the point that represents the orbit
    same = images == first
    sign = np.where(same, signs, -2).max(axis=0)
    free = sign == np.where(same, signs, 2).min(axis=0)  # otherwise s = -s = 0 at this point
    kept, col, count = np.unique(first[free], return_inverse=True, return_counts=True)
    E = sp.csr_matrix((sign[free]/np.sqrt(count[col]), (np.flatnonzero(free), col)), (n, kept.size))
    return E, kept


def nested_order(A, coordinates, leaf=64):
    """Nested-dissection order of the sparse matrix A, given the coordinates of its unknowns: cut at
    the median of the direction with the smallest separator, the unknowns of one half that touch the
    other. In 3-D the factors need far less memory than with the orderings of SuperLU."""
    A = (abs(A) + abs(A).T).tocsr()
    A.data[:] = 1
    inside, out = np.zeros(A.shape[0], dtype=bool), []

    def cut(nodes):
        best = None
        if nodes.size > leaf:
            rows = A[nodes]
            for c in coordinates:
                half = c[nodes] < np.median(c[nodes])
                inside[nodes[half]] = True
                separator = ~half & ((rows @ inside) > 0)
                inside[nodes[half]] = False
                if half.any() and (best is None or separator.sum() < best[1].sum()):
                    best = half, separator
        if best is None or best[1].sum() > nodes.size/3:
            out.append(nodes)
            return
        half, separator = best
        cut(nodes[half])
        cut(nodes[~half & ~separator])
        out.append(nodes[separator])

    cut(np.arange(A.shape[0]))
    return np.concatenate(out)


class SaltSolve:
    """v -> z above, sigma the SymmetryGroup imposed. Same interface as krylov.KrylovReuse; with one
    (reuse), z is only used for the part of v its stored vectors do not cover."""

    def __init__(self, model, dt, sigma, reuse=None):
        if model.bounded or not hasattr(model, 'salt_diffusivity'):
            raise ValueError(f"salt_solve is not available for {type(model).__name__}: it needs periodic "
                             "directions and the attribute salt_diffusivity.")
        self.model, self.dt, self.reuse = model, dt, reuse
        self.sizes, self.lengths = tuple(model.sizes), tuple(model.bounds)
        self.dim, self.n = model.dim, int(np.prod(model.sizes))
        self.U = np.zeros((self.dim,) + self.sizes)
        if model.shear_velocity is not None:
            U = model.shear_velocity.evaluate()
            U.change_scales(1)
            self.U += U.allgather_data('g')
        self.E, self.points = orbit_basis(self.sizes, sigma)

    def _shifts(self, ax, offsets):
        """Matrices that take the neighbour j points further in direction ax."""
        n, idx = self.n, np.arange(self.n).reshape(self.sizes)
        return {j: sp.csr_matrix((np.ones(n), (idx.ravel(), np.roll(idx, -j, ax).ravel())), (n, n)) for j in offsets}

    def _advection(self, U):
        """Upwind-biased U.grad as a sparse matrix."""
        out = sp.csr_matrix((self.n, self.n))
        for ax in range(self.dim):
            h, V, E = self.lengths[ax]/self.sizes[ax], U[ax].ravel(), self._shifts(ax, (-2, -1, 0, 1, 2))
            out = out + sp.diags(np.maximum(V, 0)/(6*h)) @ (2*E[1] + 3*E[0] - 6*E[-1] + E[-2])
            out = out + sp.diags(np.minimum(V, 0)/(6*h)) @ (-E[2] + 6*E[1] - 3*E[0] - 2*E[-1])
        return out

    def _laplacian(self):
        out = sp.csr_matrix((self.n, self.n))
        for ax in range(self.dim):
            E = self._shifts(ax, (-1, 0, 1))
            out = out + (E[1] + E[-1] - 2*E[0])/(self.lengths[ax]/self.sizes[ax])**2
        return out

    def update(self, x, shifts):
        """Factorise at the state x; shifts = (ax, ay, az)/Tp of a travelling wave (its moving frame)."""
        if not is_root(self.model.comm):
            return
        t, n, dim = time.time(), self.n, self.dim
        q = x[:(dim + 2)*n].reshape((dim + 2,) + self.sizes)
        shifts = (shifts[0], shifts[2]) if dim == 2 else shifts
        u = q[:dim] - np.reshape([a*L for a, L in zip(shifts, self.lengths)], (dim,) + (1,)*dim)
        kappa_lap, AU = self.model.salt_diffusivity*self._laplacian(), self._advection(self.U)
        self.rhs = (sp.identity(n) - self.dt*(kappa_lap - AU)).tocsr()
        # the small shift makes the constant (zero for a salinity perturbation) invertible
        C = (self.E.T @ (kappa_lap - AU - self._advection(u) - 1e-7*sp.identity(n)) @ self.E).tocsr()
        self.order = nested_order(C, np.array(np.unravel_index(self.points, self.sizes)))
        self.lu = splu(C[self.order][:, self.order].tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True))
        s_hat = np.fft.rfftn(q[dim + 1])
        self.grad_s = [np.fft.irfftn(1j*k*s_hat, self.sizes, axes=tuple(range(dim))).ravel() for k in self._wavenumbers()]
        logger.info(f"Salinity solve: {C.shape[0]} unknowns for {n} grid points, factorised in "
                    f"{time.time() - t:.1f} s ({12*(self.lu.L.nnz + self.lu.U.nnz)/1e9:.2f} GB)")

    def _wavenumbers(self):
        """Wavenumber arrays of rfftn, one per direction, without the Nyquist modes."""
        out = []
        for ax, (N, L) in enumerate(zip(self.sizes, self.lengths)):
            k = np.fft.rfftfreq(N, 1/N) if ax == self.dim - 1 else np.fft.fftfreq(N, 1/N)
            k[N//2] = 0
            out.append((2*np.pi/L*k).reshape([-1 if a == ax else 1 for a in range(self.dim)]))
        return out

    def _drop_nyquist(self, f):
        F = np.fft.rfftn(f.reshape(self.sizes))
        for ax, N in enumerate(self.sizes):
            F[tuple(N//2 if a == ax else slice(None) for a in range(self.dim))] = 0
        return np.fft.irfftn(F, self.sizes, axes=tuple(range(self.dim))).ravel()

    def store(self, Z, W):
        if self.reuse is not None:
            self.reuse.store(Z, W)

    def preconditioner(self):
        n, dim, E = self.n, self.dim, self.E
        salt = slice((dim + 1)*n, (dim + 2)*n)

        def apply(v):
            z = -v
            s = v[salt] - v[salt].mean()
            carried = sum(v[a*n:(a + 1)*n]*g for a, g in enumerate(self.grad_s))
            b = E.T @ (self.rhs @ s - self.dt*(carried - carried.mean()))
            y = np.empty(b.size)
            y[self.order] = self.lu.solve(b[self.order])/self.dt
            y = E @ y
            z[salt] += E @ (E.T @ s) + self._drop_nyquist(y - y.mean())
            return z
        return apply if self.reuse is None else self.reuse.preconditioner(apply)
