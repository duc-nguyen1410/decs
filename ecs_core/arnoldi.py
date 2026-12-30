"""Arnoldi iteration, its Ritz values and start vector, and the neutral directions projected out:
shared by the stability methods (stability.py, two_grid.py). Vectors exist on rank 0 only."""
import numpy as np
import scipy.linalg
from .krylov import is_root, bcast_value, bcast_array


def neutral_basis(solver, x_base):
    """Orthonormal basis of the neutral directions of x_base: spatial shifts
    (d/dx, d/dy in 3-D, d/dz if the model is invariant under z shifts) and, for orbits, d/dt."""
    model = solver.model
    if np.linalg.norm(x_base) < 1e-6:
        return []
    candidates = [model.x_derivative(x_base)]
    if model.dim == 3:
        candidates.append(model.y_derivative(x_base))
    if not model.bounded and model.z_shift_symmetry:
        candidates.append(model.z_derivative(x_base))
    if solver.Tsearch:
        candidates.append(model.t_derivative(x_base, solver.eps_t))

    basis = []
    for u in candidates:
        norm_u = np.linalg.norm(u)
        if norm_u <= 1e-12:
            continue
        u = u/norm_u
        for u_prev in basis:  # Gram-Schmidt against the directions kept so far
            u = u - np.vdot(u_prev, u)*u_prev
        norm_u = np.linalg.norm(u)
        if norm_u > 1e-12:
            basis.append(u/norm_u)
    return basis


def arnoldi(matvec, r, n, project=None, comm=None, converged=None):
    """n Arnoldi steps on matvec from start vector r (MGS). If project is given,
    it is applied to the start vector and to each operator input and output.
    Returns (Q, H) with Q (len(r), n+1), H (n+1, n); stops early if the
    Krylov subspace closes (remaining columns stay zero).
    converged(H, k), called on rank 0 after step k with the (k+1, k) Hessenberg matrix, stops
    the iteration when it returns True; Q and H are then cut to (len(r), k+1) and (k+1, k).
    MPI (comm): r is only read on rank 0, Q and H are None on the other ranks; matvec and
    project are called on every rank with the vector broadcast from rank 0."""
    root = is_root(comm)
    Q = H = None
    if root:
        if project is not None:
            r = project(r)
        Q = np.zeros((r.size, n+1))
        H = np.zeros((n+1, n))
        Q[:, 0] = r/np.linalg.norm(r)
    for k in range(1, n+1):
        q_in = bcast_array(comm, Q[:, k-1] if root else None)
        if project is not None:
            v = project(matvec(project(q_in)))
        else:
            v = matvec(q_in)
        closed = stop = False
        if root:
            for j in range(k):
                H[j, k-1] = np.vdot(Q[:, j], v)
                v = v - H[j, k-1]*Q[:, j]
            H[k, k-1] = np.linalg.norm(v)
            if H[k, k-1] < 1e-12:
                logger.info(f"Arnoldi Krylov subspace closed at step {k}")
                closed = True
            else:
                Q[:, k] = v/H[k, k-1]
                stop = converged is not None and converged(H[:k+1, :k], k)
        closed, stop = bcast_value(comm, (closed, stop))
        if closed:
            break
        if stop:
            if root:
                Q, H = Q[:, :k+1], H[:k+1, :k]
            break
    return Q, H


def ritz(H_, Tp):
    """Ritz values of the (k+1, k) Hessenberg matrix H_, most unstable first: (growthrate,
    eigenvalues, residuals |h_{k+1,k} y_k|, eigenvectors of H_[:k] as columns)."""
    eigenvalues, Y = scipy.linalg.eig(H_[0:-1, :])
    with np.errstate(divide='ignore'):
        growthrate = np.log(eigenvalues)/Tp
    res = np.abs(H_[-1, :] @ Y)
    idx = np.argsort(growthrate.real)[::-1]
    return growthrate[idx], eigenvalues[idx], res[idx], Y[:, idx]


def start_vector(n, guess=None, noise=1e-4):
    """Arnoldi start vector of length n: random, or, with guess (state vectors close to the
    wanted modes, real or complex), a random combination of their real and imaginary parts
    plus `noise` (relative) of the random vector, so that modes missing from the guess are
    still found. The random vector is drawn first in both cases (np.random.seed reproduces it)."""
    r = np.random.rand(n)
    if guess is None or len(guess) == 0:
        return r
    g = np.zeros(n)
    for v in guess:
        v = np.asarray(v)
        if v.size != n:
            raise ValueError(f"stability_guess: vector of length {v.size}, the state has {n} "
                             "(interpolate modes from another grid with tools.change_grid)")
        for part in (v.real, v.imag):
            norm = np.linalg.norm(part)
            if norm > 0:
                g += np.random.uniform(0.5, 1.0)*part/norm
    return g/np.linalg.norm(g) + noise*r/np.linalg.norm(r)
