"""
Arnoldi iteration: finds the largest eigenvalues of a matrix that is too big to be stored.

The idea
--------
We want eigenvalues of a matrix A (here the linearised flow map DG, see stability.py). We cannot store
A, but we can compute A v for a vector v, at the cost of one simulation. Start from a random vector and
multiply by A again and again: the result turns towards the eigenvectors with the largest eigenvalues.
Arnoldi keeps all the vectors on the way, not only the last one. They span the Krylov subspace. As the
columns of a matrix Q they are orthonormal, and

    A Q[:, :k] = Q[:, :k+1] H

with a small (k+1, k) matrix H, the Hessenberg matrix. The eigenvalues of its first k rows are close to
eigenvalues of A, the largest ones first. They are called Ritz values.

This file holds what the stability methods share (stability.py, two_grid.py, stokes_stability.py):

    arnoldi           builds Q and H
    ritz              eigenvalues from H, with their errors
    start_vector      the first vector
    neutral_basis     directions that are taken out of the analysis (shifts of the solution)
    start_history, add_to_history    the progress file

MPI: the vectors Q and the matrix H exist on rank 0 (the first process) only.
"""
import logging
import os
import numpy as np
import scipy.linalg
from .krylov import is_root, bcast_value, bcast_array

logger = logging.getLogger(__name__)


def arnoldi(matvec, r, n, project=None, comm=None, converged=None):
    """At most n Arnoldi steps for the matrix A, from the start vector r. Returns (Q, H).

    matvec(v)        returns A v
    project(v)       optional: removes unwanted directions. It is applied to the start vector and to the
                     input and output of every matvec
    converged(H, k)  optional: called on rank 0 after step k with the (k+1, k) matrix H; returning True
                     stops the iteration

    Q has the shape (len(r), n+1) and H (n+1, n). After a stop by `converged` they are cut to the k steps
    done: (len(r), k+1) and (k+1, k). If the Krylov subspace closes (A v brings no new direction) the
    iteration also stops, and the remaining columns stay zero.

    MPI (comm): r is only read on rank 0, and Q and H are None on the other ranks. matvec and project are
    called on every rank, with the vector sent from rank 0."""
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
            # Modified Gram-Schmidt: take out of v what the earlier vectors already contain, one by one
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
        closed, stop = bcast_value(comm, (closed, stop))  # all ranks must leave the loop together
        if closed:
            break
        if stop:
            if root:
                Q, H = Q[:, :k+1], H[:k+1, :k]
            break
    return Q, H


def ritz(H_, Tp):
    """Approximate eigenvalues from the (k+1, k) matrix H_ of arnoldi, most unstable first.

    Returns (growth rates, eigenvalues mu, residuals, eigenvectors of H_[:k] as columns). The growth rate
    is ln(mu)/Tp. The residual |h_{k+1,k} y_k| is the size of A u - mu u for the eigenvector u = Q y. It
    comes for free: no further product with A is needed."""
    eigenvalues, Y = scipy.linalg.eig(H_[0:-1, :])
    with np.errstate(divide='ignore'):  # mu = 0 gives the growth rate -infinity
        growthrate = np.log(eigenvalues)/Tp
    res = np.abs(H_[-1, :] @ Y)
    idx = np.argsort(growthrate.real)[::-1]
    return growthrate[idx], eigenvalues[idx], res[idx], Y[:, idx]


def start_vector(n, guess=None, noise=1e-4):
    """Start vector of length n for arnoldi.

    Without guess: random, so that it contains a part of every mode. With guess (a list of state vectors
    close to the wanted modes, real or complex): a random combination of their real and imaginary parts,
    plus `noise` (relative) of the random vector, so that modes missing from the guess are still found.
    The random vector is drawn first in both cases (np.random.seed reproduces it)."""
    r = np.random.rand(n)
    if guess is None or len(guess) == 0:
        return r
    combination = np.zeros(n)
    for v in guess:
        v = np.asarray(v)
        if v.size != n:
            raise ValueError(f"stability_guess: vector of length {v.size}, the state has {n} "
                             "(interpolate modes from another grid with decs.tools.change_grid)")
        for part in (v.real, v.imag):
            norm = np.linalg.norm(part)
            if norm > 0:
                combination += np.random.uniform(0.5, 1.0)*part/norm
    return combination/np.linalg.norm(combination) + noise*r/np.linalg.norm(r)


def neutral_basis(solver, x_base):
    """Orthonormal basis (a list of vectors) of the neutral directions of the solution x_base.

    Along a neutral direction the solution turns into another copy of itself, so a disturbance neither
    grows nor decays. These are the shifts (d/dx, in 3-D d/dy, and d/dz if the model does not change
    under shifts in z) and, for orbits, the motion along the orbit, d/dt."""
    model = solver.model
    if np.linalg.norm(x_base) < 1e-6:  # the zero state: a shift does nothing
        return []
    shifts = [letter for letter in model.letters if model.direction(letter).can_shift]
    if not model.z_shift_symmetry:
        shifts = [letter for letter in shifts if letter != 'z']
    derivative = {'x': model.x_derivative, 'y': model.y_derivative, 'z': model.z_derivative}
    candidates = [derivative[letter](x_base) for letter in shifts]
    if solver.Tsearch:
        candidates.append(model.t_derivative(x_base, solver.eps_t))

    basis = []
    for u in candidates:
        norm_u = np.linalg.norm(u)
        if norm_u <= 1e-12:  # the solution does not depend on this direction
            continue
        u = u/norm_u
        for u_prev in basis:  # Gram-Schmidt against the directions kept so far
            u = u - np.vdot(u_prev, u)*u_prev
        norm_u = np.linalg.norm(u)
        if norm_u > 1e-12:
            basis.append(u/norm_u)
    return basis


def start_history(path, counters, nconv):
    """Create the progress file `path` (CSV) and write its header: the names `counters`, then growth rate
    (real and imaginary part) and relative residual of each of the nconv leading modes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(counters + ',' + ','.join(f'lambda_real_{i},lambda_imag_{i},residual_{i}'
                                          for i in range(nconv)) + '\n')


def add_to_history(path, counts, growthrate, relative, nconv):
    """Add one row to the progress file: the numbers `counts`, then growth rate and relative residual of
    the leading modes. In the first steps there are fewer modes than nconv: their cells stay empty."""
    cells = [f'{growthrate[i].real:.10e},{growthrate[i].imag:.10e},{relative[i]:.3e}'
             for i in range(relative.size)]
    cells += [',,']*(nconv - relative.size)
    with open(path, 'a') as f:
        f.write(','.join(str(count) for count in counts) + ',' + ','.join(cells) + '\n')
