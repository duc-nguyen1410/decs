"""
Sparse salinity solve, preconditioner of Newton with one implicit step (ECSSolver options steady_dt
and salt_solve).

The step inverts the linear terms only; the flow of the state, u.grad(s), is explicit. Salinity
diffuses slowly, so this term is large and GMRES stalls (docs/preconditioning.md). Here the salinity
part of A = DG - I is inverted with the flow included,

    dt*(kappa*lap - (U + u).grad) z_s = [1 - dt*(kappa*lap - U.grad)] v_s - dt*v_u.grad(s),   z = -v otherwise

(U background velocity, u the velocity and s the salinity of the state, v_u the velocity part of v).
Any other scalar that the flow carries and that diffuses slowly can be treated in the same way: one
such solve for each entry of model.slow_scalars (physics/base.py).
The left-hand side is a sparse matrix on the grid (third-order upwind-biased, diffusion from the nearest
neighbours), factorised once per Newton step. z may be periodic or bounded by walls with s = 0. It only steers GMRES: the linear system stays the spectral one.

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


def difference_matrices(z, walls=None, period=None):
    """Sparse matrices (D+, D-, D2) on the points z of one direction: first derivative, third order, biased
    to the left (for a flow in +z) and to the right, and second derivative from the two neighbours.
    Either periodic, or between two walls (the wall positions) on which the function is zero."""
    N = z.size
    nodes = np.concatenate([z - period, z, z + period]) if walls is None else np.array([walls[0], *z, walls[1]])
    first, out = N if walls is None else 1, []
    for offsets, m in (((-2, -1, 0, 1), 1), ((-1, 0, 1, 2), 1), ((-1, 0, 1), 2)):
        A = sp.lil_matrix((N, N))
        for i in range(N):
            near = [j for j in (first + i + o for o in offsets) if 0 <= j < nodes.size]     # shorter next to a wall
            h = nodes[near] - z[i]
            scale = abs(h).max()
            target = np.zeros(len(near))
            target[m] = m/scale**m                      # d^m/dz^m of (z/scale)^m
            for j, w in zip(near, np.linalg.solve(np.vander(h/scale, increasing=True).T, target)):
                if walls is None:
                    A[i, j % N] += w
                elif 0 < j <= N:
                    A[i, j - 1] = w
        out.append(A.tocsr())
    return out


def orbit_basis(sizes, sigma, bounded=False):
    """(E, kept): sparse E with orthonormal columns, one per orbit of the grid points under the group
    sigma, so that E E^T projects a scalar on the symmetric fields, and one grid point of each orbit."""
    # bounded: walls in z, where z -> -z is the mirror at mid-height and maps point j to N - 1 - j
    dim, n = len(sizes), int(np.prod(sizes))
    axes = [0, 1, 2] if dim == 3 else [0, 2]
    points = np.indices(sizes).reshape(dim, n)
    images, signs = np.arange(n)[None], np.ones((1, n))
    for g, order in zip(sigma.generators, sigma.group_orders(dim, bounded)):
        L, b = _affine_map(g, dim, bounded)               # (sigma s)(p) = sz*s(L p + b)
        L = L[np.ix_(axes, axes)]*np.array(sizes, dtype=object)[:, None]
        shift = b[axes]*np.array(sizes, dtype=object)
        if bounded and g.sz == -1:
            shift[-1] = -1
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
        if not model.slow_scalars:
            raise ValueError(f"salt_solve is not available for {type(model).__name__}: the model names no "
                             "slowly diffusing scalars (slow_scalars).")
        self.model, self.dt, self.reuse = model, dt, reuse
        self.sizes, self.lengths = tuple(model.sizes), tuple(model.bounds)
        self.dim, self.n = model.dim, int(np.prod(model.sizes))
        self.U = np.zeros((self.dim,) + self.sizes)
        if model.shear_velocity is not None:
            U = model.shear_velocity.evaluate()
            U.change_scales(1)
            self.U += U.allgather_data('g')
        self.fourier = tuple(range(self.dim - 1 if model.bounded else self.dim))    # the periodic directions
        self.E, self.points = orbit_basis(self.sizes, sigma, model.bounded)
        names, start = [f.name for f in model.fields], np.cumsum([0] + [self.dim if f.tensorsig else 1 for f in model.fields])
        self.scalars = [(slice(start[i]*self.n, (start[i] + 1)*self.n), kappa)     # (place in the state, diffusivity)
                        for i, kappa in ((names.index(name), k) for name, k in model.slow_scalars.items())]

        # difference matrices of each direction, on the whole grid
        self.D = []
        for ax, (N, L) in enumerate(zip(self.sizes, self.lengths)):
            if model.bounded and ax == self.dim - 1:
                z = np.ravel(model.bases[-1].global_grid(model.dist, scale=1))
                one = difference_matrices(z, walls=(0, L))
                # derivative of the Chebyshev series, for the gradient of the state
                V = np.polynomial.chebyshev.chebvander(2*z/L - 1, N - 1)
                dV = np.polynomial.chebyshev.chebval(2*z/L - 1, np.polynomial.chebyshev.chebder(np.eye(N)))*2/L
                self.dz = np.linalg.solve(V.T, dV).T
            else:
                one = difference_matrices(np.arange(N)*L/N, period=L)
            before, after = sp.identity(int(np.prod(self.sizes[:ax]))), sp.identity(int(np.prod(self.sizes[ax + 1:])))
            self.D.append([sp.kron(sp.kron(before, A), after, format='csr') for A in one])

    def _advection(self, U):
        """Upwind-biased U.grad as a sparse matrix."""
        return sum(sp.diags(np.maximum(V.ravel(), 0)) @ left + sp.diags(np.minimum(V.ravel(), 0)) @ right
                   for V, (left, right, _) in zip(U, self.D))

    def _gradient(self, s):
        """Gradient of a scalar of the state, as accurate as the model."""
        F, out = np.fft.rfftn(s.reshape(self.sizes), axes=self.fourier), []
        for ax in self.fourier:
            N, L = self.sizes[ax], self.lengths[ax]
            k = np.fft.rfftfreq(N, 1/N) if ax == self.fourier[-1] else np.fft.fftfreq(N, 1/N)
            k[N//2] = 0                                 # no Nyquist mode
            ik = (2j*np.pi/L*k).reshape([-1 if a == ax else 1 for a in range(self.dim)])
            out.append(np.fft.irfftn(ik*F, [self.sizes[a] for a in self.fourier], axes=self.fourier).ravel())
        if self.model.bounded:
            out.append((s.reshape(self.sizes) @ self.dz.T).ravel())
        return out

    def update(self, x, shifts):
        """Factorise at the state x; shifts = (ax, ay, az)/Tp of a travelling wave (its moving frame)."""
        if not is_root(self.model.comm):
            return
        t, n, dim = time.time(), self.n, self.dim
        shifts = (shifts[0], shifts[2]) if dim == 2 else shifts
        u = x[:dim*n].reshape((dim,) + self.sizes) - np.reshape([a*L for a, L in zip(shifts, self.lengths)], (dim,) + (1,)*dim)
        lap, AU, Au = sum(second for _, _, second in self.D), self._advection(self.U), self._advection(u)
        self.solves = []                                # (place, right-hand side, order, factors, gradient) of each scalar
        for place, kappa in self.scalars:
            rhs = (sp.identity(n) - self.dt*(kappa*lap - AU)).tocsr()
            # the small shift makes the constant (zero for a perturbation of the scalar) invertible
            C = (self.E.T @ (kappa*lap - AU - Au - 1e-7*sp.identity(n)) @ self.E).tocsr()
            order = nested_order(C, np.array(np.unravel_index(self.points, self.sizes)))
            lu = splu(C[order][:, order].tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True))
            self.solves.append((place, rhs, order, lu, self._gradient(x[place])))
        logger.info(f"Salinity solve: {C.shape[0]} unknowns for {n} grid points, {len(self.solves)} scalar(s), factorised in "
                    f"{time.time() - t:.1f} s ({sum(12*(f[3].L.nnz + f[3].U.nnz) for f in self.solves)/1e9:.2f} GB)")

    def _drop_nyquist(self, f):
        shape = [self.sizes[a] for a in self.fourier]
        F = np.fft.rfftn(f.reshape(self.sizes), axes=self.fourier)
        for ax in self.fourier:
            F[tuple(self.sizes[ax]//2 if a == ax else slice(None) for a in range(self.dim))] = 0
        return np.fft.irfftn(F, shape, axes=self.fourier).ravel()

    def store(self, Z, W):
        if self.reuse is not None:
            self.reuse.store(Z, W)

    def preconditioner(self):
        n, E = self.n, self.E
        # periodic in all directions: the mean of a scalar is fixed, and constants are singular
        fluctuation = (lambda f: f) if self.model.bounded else (lambda f: f - f.mean())

        def apply(v):
            z = -v
            for place, rhs, order, lu, grad in self.solves:
                s = fluctuation(v[place])
                carried = sum(v[a*n:(a + 1)*n]*g for a, g in enumerate(grad))
                b = E.T @ (rhs @ s - self.dt*fluctuation(carried))
                y = np.empty(b.size)
                y[order] = lu.solve(b[order])/self.dt
                y = E @ y
                z[place] += E @ (E.T @ s) + self._drop_nyquist(fluctuation(y))
            return z
        return apply if self.reuse is None else self.reuse.preconditioner(apply)
