"""
Advection-diffusion preconditioner: makes GMRES converge when something such as salt diffuses very slowly
(ECSSolver options stokes_precond_dt and advdiff_precond).

The idea
--------
With Stokes preconditioning, Newton uses one large implicit time step (newton.py, part 6). The step
inverts the linear terms only. The transport by the flow of the state, u.grad(s), is explicit. For a
scalar s that diffuses slowly (salinity, or temperature at high Pr: model.slow_scalars, decs/physics/base.py)
this term is large, and GMRES stalls (docs/preconditioning.md).

GMRES solves a system with the matrix A = DG - I, G being the single step. A preconditioner gives it a
cheap approximation z of A^-1 v. Here the part of the slow scalar is inverted with the flow included:

    dt*(kappa*lap - (U + u).grad) z_s = [1 - dt*(kappa*lap - U.grad)] v_s - dt*v_u.grad(s)

and z = -v for all other fields. U is the background velocity, u the velocity and s the scalar of the
state, kappa its diffusivity, v_u and v_s the velocity and scalar parts of v. There is one such solve for
each slow scalar.

The left-hand side is a sparse matrix on the grid. It uses finite differences: third-order upwind-biased
for the advection, the nearest neighbours for the diffusion. It is factorised once per Newton step. z may
be periodic or bounded by walls with s = 0. The finite differences are less accurate than the model, but
they only steer GMRES: the linear system stays the spectral one, and so does the solution.

Imposed symmetries: they make the values at some grid points copies of the values at others. Such a set of
points is called an orbit. The unknowns are the values at one grid point per orbit, so a group of 8
symmetries leaves 1/8 of them, which makes the factorisation much cheaper in 3-D. On the patterns the
symmetries forbid, DG = 0 and A = -1, hence z = -v there.

How to read this file
---------------------
    1. The preconditioner    class AdvDiffPreconditioner: start here
    2. Its tools             finite differences, symmetry orbits, order of elimination

MPI: factorised and applied on rank 0, like all the Krylov algebra (krylov.py).
"""
import logging
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from decs.physics.symmetry import _affine_map
from .krylov import is_root

logger = logging.getLogger(__name__)


# ======================================================================
# 1. The preconditioner
# ======================================================================
class AdvDiffPreconditioner:
    """The map v -> z above. Used in three steps: create it once, call update(x, shifts) at every new state
    x, and then preconditioner() returns the function v -> z.

    model: the flow model; dt: the size of the single step; sigma: the SymmetryGroup imposed.
    reuse: optional, a krylov.KrylovRecycle; z is then only used for the part of v that its stored vectors
    do not cover. The interface is the same as that of KrylovRecycle."""

    def __init__(self, model, dt, sigma, reuse=None):
        if not model.slow_scalars:
            raise ValueError(f"advdiff_precond is not available for {type(model).__name__}: the model names "
                             "no slowly diffusing scalars (slow_scalars).")
        if model.is_curved:
            raise ValueError("advdiff_precond works in boxes only.")
        self.model, self.dt, self.reuse = model, dt, reuse
        self.sizes, self.lengths = tuple(model.sizes), tuple(model.bounds)
        self.dim, self.n = model.dim, int(np.prod(model.sizes))  # n: number of grid points
        self.U = np.zeros((self.dim,) + self.sizes)  # background velocity
        if model.shear_velocity is not None:
            U = model.shear_velocity.evaluate()
            U.change_scales(1)
            self.U += U.allgather_data('g')
        self.fourier = tuple(range(self.dim - 1 if model.bounded else self.dim))  # the periodic directions
        self.E, self.points = orbit_basis(self.sizes, sigma, model.bounded)
        self.scalars = self._locate_scalars()
        self.D = self._box_differences()

    def _locate_scalars(self):
        """[(place in the state vector, diffusivity)] of each slow scalar."""
        # the state holds the fields one after the other; a vector field takes dim blocks of n values
        fields = self.model.fields
        names = [f.name for f in fields]
        start = np.cumsum([0] + [self.dim if f.tensorsig else 1 for f in fields])
        return [(slice(start[i]*self.n, (start[i] + 1)*self.n), kappa)
                for i, kappa in ((names.index(name), k) for name, k in self.model.slow_scalars.items())]

    def _box_differences(self):
        """difference_matrices of each direction, for functions on the whole grid."""
        model, matrices = self.model, []
        for ax, (N, L) in enumerate(zip(self.sizes, self.lengths)):
            if model.bounded and ax == self.dim - 1:
                z = np.ravel(model.bases[-1].global_grid(model.dist, scale=1))
                walls = model.bases[-1].bounds  # (0, L), or for example (-1, 1)
                one = difference_matrices(z, walls=walls)
                # derivative of the Chebyshev series, for the gradient of the state
                cheb = np.polynomial.chebyshev
                s = 2*(z - walls[0])/L - 1  # from -1 to 1
                V = cheb.chebvander(s, N - 1)
                dV = cheb.chebval(s, cheb.chebder(np.eye(N)))*2/L
                self.dz = np.linalg.solve(V.T, dV).T
            else:
                one = difference_matrices(np.arange(N)*L/N, period=L)
            # the same matrix along every grid line of this direction
            before = sp.identity(int(np.prod(self.sizes[:ax])))
            after = sp.identity(int(np.prod(self.sizes[ax + 1:])))
            matrices.append([sp.kron(sp.kron(before, A), after, format='csr') for A in one])
        return matrices

    def update(self, x, shifts):
        """Build and factorise the matrix of each slow scalar at the state x. shifts = (ax, ay, az)/Tp of a
        travelling wave: the equations are solved in the frame that moves with it."""
        if not is_root(self.model.comm):
            return
        t, n, dim = time.time(), self.n, self.dim
        shifts = (shifts[0], shifts[2]) if dim == 2 else shifts
        frame_velocity = np.reshape([a*L for a, L in zip(shifts, self.lengths)], (dim,) + (1,)*dim)
        u = x[:dim*n].reshape((dim,) + self.sizes) - frame_velocity
        lap = sum(second for _, _, second in self.D)
        AU, Au = self._advection(self.U), self._advection(u)  # U.grad and u.grad
        self.solves = []  # (place, right-hand side, order, factors, gradient) of each scalar
        for place, kappa in self.scalars:
            rhs = (sp.identity(n) - self.dt*(kappa*lap - AU)).tocsr()
            # the small shift makes the constant (zero for a perturbation of the scalar) invertible
            C = (self.E.T @ (kappa*lap - AU - Au - 1e-7*sp.identity(n)) @ self.E).tocsr()
            order = nested_order(C, np.array(np.unravel_index(self.points, self.sizes)))
            lu = splu(C[order][:, order].tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True))
            self.solves.append((place, rhs, order, lu, self._gradient(x[place])))
        memory = sum(12*(f[3].L.nnz + f[3].U.nnz) for f in self.solves)/1e9  # 8 bytes a number, 4 its index
        logger.info(f"Advection-diffusion preconditioner: {C.shape[0]} unknowns for {n} grid points, "
                    f"{len(self.solves)} scalar(s), factorised in {time.time() - t:.1f} s ({memory:.2f} GB)")

    def preconditioner(self):
        """The function v -> z at the state of the last update."""
        n, E = self.n, self.E
        # periodic in all directions: the mean of a scalar is fixed, and constants are singular
        fluctuation = (lambda f: f) if self.model.bounded else (lambda f: f - f.mean())

        def apply(v):
            z = -v
            for place, rhs, order, lu, grad in self.solves:
                s = fluctuation(v[place])
                carried = sum(v[a*n:(a + 1)*n]*g for a, g in enumerate(grad))  # v_u.grad(s)
                b = E.T @ (rhs @ s - self.dt*fluctuation(carried))
                y = np.empty(b.size)
                y[order] = lu.solve(b[order])/self.dt
                y = E @ y
                # E E^T s, the symmetric part of v_s, is replaced by the solution; the rest stays -v_s
                z[place] += E @ (E.T @ s) + self._drop_nyquist(fluctuation(y))
            return z
        return apply if self.reuse is None else self.reuse.preconditioner(apply)

    def store(self, Z, W):
        """Hand new GMRES vectors Z and their images W to the store of Krylov subspace recycling, if any."""
        if self.reuse is not None:
            self.reuse.store(Z, W)

    def _advection(self, U):
        """U.grad as a sparse matrix. Upwind: each point uses more of the side that the flow comes from."""
        return sum(sp.diags(np.maximum(V.ravel(), 0)) @ left + sp.diags(np.minimum(V.ravel(), 0)) @ right
                   for V, (left, right, _) in zip(U, self.D))

    def _gradient(self, s):
        """Gradient of a scalar of the state, as accurate as the model: a list with one array for each
        direction."""
        F, out = np.fft.rfftn(s.reshape(self.sizes), axes=self.fourier), []
        for ax in self.fourier:
            N, L = self.sizes[ax], self.lengths[ax]
            k = np.fft.rfftfreq(N, 1/N) if ax == self.fourier[-1] else np.fft.fftfreq(N, 1/N)
            k[N//2] = 0  # no Nyquist mode (the shortest wave of the grid)
            ik = (2j*np.pi/L*k).reshape([-1 if a == ax else 1 for a in range(self.dim)])
            out.append(np.fft.irfftn(ik*F, [self.sizes[a] for a in self.fourier], axes=self.fourier).ravel())
        if self.model.bounded:
            out.append((s.reshape(self.sizes) @ self.dz.T).ravel())
        return out

    def _drop_nyquist(self, f):
        """f without the Nyquist modes, the shortest waves of the grid in the periodic directions."""
        shape = [self.sizes[a] for a in self.fourier]
        F = np.fft.rfftn(f.reshape(self.sizes), axes=self.fourier)
        for ax in self.fourier:
            F[tuple(self.sizes[ax]//2 if a == ax else slice(None) for a in range(self.dim))] = 0
        return np.fft.irfftn(F, shape, axes=self.fourier).ravel()


# ======================================================================
# 2. Its tools
# ======================================================================
def difference_matrices(z, walls=None, period=None):
    """Finite differences on the points z of one direction, as three sparse matrices (D+, D-, D2):

        D+   first derivative, third order, with more points on the left (for a flow in +z)
        D-   the same with more points on the right (for a flow in -z)
        D2   second derivative from the two neighbours

    Either periodic (give the period), or between two walls (give their positions), on which the function
    is zero."""
    N = z.size
    # the points and their neighbours beyond the ends: periodic copies, or the walls
    if walls is None:
        nodes = np.concatenate([z - period, z, z + period])
    else:
        nodes = np.array([walls[0], *z, walls[1]])
    first, out = N if walls is None else 1, []  # nodes[first] is z[0]
    for offsets, m in (((-2, -1, 0, 1), 1), ((-1, 0, 1, 2), 1), ((-1, 0, 1), 2)):  # m-th derivative
        A = sp.lil_matrix((N, N))
        for i in range(N):
            # the points used, fewer next to a wall
            near = [j for j in (first + i + o for o in offsets) if 0 <= j < nodes.size]
            # weights that are exact for 1, z, z^2, ...; distances are divided by the largest one (scale)
            h = nodes[near] - z[i]
            scale = abs(h).max()
            target = np.zeros(len(near))
            target[m] = m/scale**m  # d^m/dz^m of (z/scale)^m
            for j, w in zip(near, np.linalg.solve(np.vander(h/scale, increasing=True).T, target)):
                if walls is None:
                    A[i, j % N] += w
                elif 0 < j <= N:  # the walls themselves are left out: the function is zero there
                    A[i, j - 1] = w
        out.append(A.tocsr())
    return out


def orbit_basis(sizes, sigma, bounded=False):
    """The orbits of the grid points under the symmetry group sigma: an orbit is the set of points that the
    symmetries map onto each other. bounded: walls in z. Returns (E, kept):

        E      sparse matrix with orthonormal columns, one per orbit; E E^T projects a scalar on the
               symmetric fields
        kept   one grid point of each orbit"""
    dim, n = len(sizes), int(np.prod(sizes))
    points = np.indices(sizes).reshape(dim, n)
    # images[g, p]: the point to which the group element g maps the point p; signs: the sign of s there
    images, signs = np.arange(n)[None], np.ones((1, n))
    for g, order in zip(sigma.generators, sigma.group_orders(dim, bounded)):
        p = _mapped_points(g, points, sizes, bounded)
        powers = [(images, signs)]
        for _ in range(order - 1):
            powers.append((p[powers[-1][0]], g.sz*powers[-1][1]))
        images, signs = (np.concatenate(a) for a in zip(*powers))
    first = images.min(axis=0)  # the point that represents the orbit
    same = images == first
    sign = np.where(same, signs, -2).max(axis=0)
    free = sign == np.where(same, signs, 2).min(axis=0)  # otherwise s = -s = 0 at this point
    kept, col, count = np.unique(first[free], return_inverse=True, return_counts=True)
    E = sp.csr_matrix((sign[free]/np.sqrt(count[col]), (np.flatnonzero(free), col)), (n, kept.size))
    return E, kept


def _mapped_points(g, points, sizes, bounded):
    """Number of the grid point to which the symmetry g maps each of the `points` (one column each)."""
    dim = len(sizes)
    axes = [0, 1, 2] if dim == 3 else [0, 2]
    L, b = _affine_map(g, dim, bounded)  # (sigma s)(p) = sz*s(L p + b), p in fractions of the box
    # the same map in units of grid points; dtype=object keeps the fractions exact
    L = L[np.ix_(axes, axes)]*np.array(sizes, dtype=object)[:, None]
    shift = b[axes]*np.array(sizes, dtype=object)
    if bounded and g.sz == -1:
        # with walls in z, z -> -z is the mirror at mid-height and maps point j to N - 1 - j
        shift[-1] = -1
    if any(v % N for row in L for v, N in zip(row, sizes)) or any(v % 1 for v in shift):
        raise ValueError(f"advdiff_precond: the symmetry {g} does not map grid points to grid points; "
                         "move the state so that its shifts are 0 or 1/2 (decs/tools/symmetry_search.py).")
    target = (L//np.array(sizes, dtype=object)).astype(int) @ points + shift.astype(int)[:, None]
    return np.ravel_multi_index(tuple(target % np.array(sizes)[:, None]), sizes)


def nested_order(A, coordinates, leaf=64):
    """Order in which to eliminate the unknowns of the sparse matrix A, given their coordinates, so that its
    factors stay small (nested dissection).

    The unknowns are cut into two halves at the median of one direction. The unknowns of one half that touch
    the other form the separator, and come last: without them the halves do not know of each other and can
    be eliminated separately. The direction with the smallest separator is taken, and each half is cut again
    in the same way, down to `leaf` unknowns. In 3-D the factors need far less memory than with the
    orderings of SuperLU."""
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
        if best is None or best[1].sum() > nodes.size/3:  # few unknowns, or no good cut
            out.append(nodes)
            return
        half, separator = best
        cut(nodes[half])
        cut(nodes[~half & ~separator])
        out.append(nodes[separator])

    cut(np.arange(A.shape[0]))
    return np.concatenate(out)
