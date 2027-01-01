"""
Is a solution stable? This file computes the growth rates of small disturbances of a converged solution.

The idea
--------
Disturb the solution x a little, by v, and let the flow run for the time Tp. The disturbance becomes
DG v, where DG is the linearised flow map (a matrix, never stored). For an eigenvector v of DG,

    DG v = mu v,      mu = exp(lambda Tp)

so the disturbance is multiplied by mu, called the Floquet multiplier, and lambda is its growth rate. If
the real part of any lambda is positive, the disturbance grows and the solution is unstable.

The default method is Arnoldi iteration (arnoldi.py). It needs only products DG v, each one a simulation,
and finds the largest mu, i.e. the most unstable modes. Optionally the neutral directions (shifts of the
solution, which neither grow nor decay) are taken out first.

How to read this file
---------------------
    1. The analysis      stability() and its steps: start here
    2. Arnoldi           the default method
    3. Eigenvalue problem of the equations    for tests on small grids

Two more methods have their own files: two_grid.py and stokes_stability.py. docs/stability.md explains
the options and the output files.

MPI: as in GMRES (krylov.py), the Arnoldi basis Q, the Hessenberg matrix and the Ritz vectors (the
approximate eigenvectors) exist on rank 0 only. Every rank runs the time stepper on the vector sent from
rank 0, so all ranks apply DG to the same vector. Only the Ritz vectors of the modes that are saved are
formed (Nsave_modes of them), not all Neigen.
"""
import os
import logging
import numpy as np
import scipy.io
import scipy.linalg
from decs.physics.symmetry import Symmetry
from decs.physics.base import EVPTooLargeError
from .krylov import is_root, bcast_value, bcast_array
from .arnoldi import add_to_history, arnoldi, neutral_basis, ritz, start_history, start_vector
from .two_grid import stability_two_grid
from .stokes_stability import stability_stokes

logger = logging.getLogger(__name__)


# ======================================================================
# 1. The analysis
# ======================================================================
def stability(solver, xi, residual_tol=1e-6):
    """Growth rates and unstable modes of the converged solution xi, by solver.stability_method:

        'arnoldi'   Arnoldi iteration on the linearised flow map (any solution type)
        'two-grid'  the same matrix, with corrections from a coarser grid (any solution type; two_grid.py)
        'evp'       the model's eigenvalue problem (equilibria and traveling waves only)
        'stokes'    experimental, 2-D equilibria: coarse-grid modes refined with single implicit steps
                    (stokes_stability.py)

    Writes into the folder stability/ of solver.odir, most unstable mode first:

        growthrate.mtx         growth rates lambda, of all computed modes (at most Neigen)
        eigenvalues.mtx        Floquet multipliers exp(lambda Tp), of the same modes
        residual.mtx           their errors (Ritz residuals; not for 'evp')
        unstable_mode_<i>      the unstable modes (real part), i = 0 the most unstable: all of them, or
                               only the solver.Nsave_modes most unstable
        unstable_mode_<i>_imag the imaginary part, for complex modes

    Skipped, with a warning, if the residual over Tp is not below residual_tol."""
    model = solver.model
    comm = model.dist.comm
    norm = np.linalg.norm(solver.residual(xi))
    if norm >= residual_tol:
        logger.warning(f'Stability skipped, no growth rates written: the residual over Tp, {norm:.2e}, '
                       f'is not below {residual_tol:.0e}. Converge the solution again, or pass a larger '
                       f'residual_tol to stability().')
        return
    # earlier names of the methods still work
    method = {'coarse': 'two-grid', 'steady': 'stokes'}.get(solver.stability_method, solver.stability_method)
    logger.info(f'Solving linear stability problem around converged solution ({method}) ...')
    out_dir = os.path.join(solver.odir, 'stability')
    if comm.rank == 0:
        os.makedirs(out_dir, exist_ok=True)

    # A disturbance need not have the symmetry of the solution. Take the imposed symmetry away (a single
    # Symmetry, or every generator of a SymmetryGroup), and put the original object back at the end.
    original_symmetry = solver.sigma
    solver.sigma = Symmetry()
    try:
        growthrate, eigenvalues, eigenvectors, res = _find_modes(solver, xi, method)
        if comm.rank == 0:
            _write_growth_rates(out_dir, growthrate, eigenvalues, res)
        _save_unstable_modes(model, out_dir, growthrate, eigenvectors, solver.Nsave_modes)
    finally:
        solver.sigma = original_symmetry
    logger.info('Done!')


def _find_modes(solver, xi, method):
    """Run the chosen method. Returns (growth rates, multipliers, eigenvectors, residuals), most unstable
    first. eigenvectors is a matrix with one mode per column, or a function that forms the modes asked
    for; residuals is None for 'evp'."""
    if method == 'arnoldi':
        return _stability_arnoldi(solver, xi)
    if method == 'two-grid':
        return stability_two_grid(solver, xi)
    if method == 'evp':
        return _stability_evp(solver, xi)
    if method == 'stokes':
        return stability_stokes(solver, xi, _stability_arnoldi)
    raise ValueError(f"Unknown stability_method '{method}': use 'arnoldi', 'two-grid', 'evp' or 'stokes'.")


def _write_growth_rates(out_dir, growthrate, eigenvalues, res):
    """Write the .mtx files (Matrix Market format, read with scipy.io.mmread)."""
    scipy.io.mmwrite(os.path.join(out_dir, 'eigenvalues.mtx'), eigenvalues.reshape(1, -1))
    scipy.io.mmwrite(os.path.join(out_dir, 'growthrate.mtx'), growthrate.reshape(1, -1))
    if res is not None:
        scipy.io.mmwrite(os.path.join(out_dir, 'residual.mtx'), [res])


def _save_unstable_modes(model, out_dir, growthrate, eigenvectors, nsave):
    """Save the unstable modes (at most nsave) as states of the model. Called on every rank."""
    unstable = np.where(growthrate.real > 0.0)[0]
    if unstable.size == 0:
        return
    keep = modes_to_save(growthrate, nsave)
    logger.info(f"There are {unstable.size} unstable modes; saving {keep.size}.")
    if callable(eigenvectors):  # all methods but 'evp': the modes are formed only now, on demand
        modes = eigenvectors(keep)
    else:
        comm = model.dist.comm
        modes = comm.bcast(eigenvectors[:, keep] if comm.rank == 0 else None, root=0)
    for i, mode in enumerate(modes.T):
        model.save_state(filename=os.path.join(out_dir, f'unstable_mode_{i}'),
                         state_vector=mode.real)
        if np.any(mode.imag):  # complex mode: save_state keeps real data only
            model.save_state(filename=os.path.join(out_dir, f'unstable_mode_{i}_imag'),
                             state_vector=mode.imag)


def modes_to_save(growthrate, nsave=None):
    """Indices of the unstable modes (Re(growthrate) > 0) to save, most unstable first; at most nsave of
    them (None: all). A complex pair counts as two modes, so an odd nsave can cut a pair: its partner is
    the complex conjugate and carries no new information."""
    unstable = np.where(growthrate.real > 0.0)[0]
    unstable = unstable[np.argsort(-growthrate.real[unstable], kind='stable')]
    return unstable if nsave is None else unstable[:max(int(nsave), 0)]


# ======================================================================
# 2. Arnoldi
# ======================================================================
def _stability_arnoldi(solver, xi):
    """Arnoldi on the linearised flow map DG: its Ritz values are the Floquet multipliers.

    Returns (growthrate, eigenvalues, ritz_vectors, res), most unstable first, on every rank.
    ritz_vectors(cols) returns the modes of those columns (complex, shape (N, len(cols))) on every rank.
    All ranks must call it together: rank 0 forms the modes from its Arnoldi basis, only those asked for."""
    comm = solver.comm
    root = is_root(comm)
    x0, Tp, ax, ay, az = solver.unpack_xi(xi)
    phi_base = solver.return_map(x0, Tp, ax, ay, az)
    project = _neutral_projection(solver, x0) if solver.projectNeutralDrift else None

    def apply_DG(v):
        return solver.return_map_derivative(x0, v, phi_base, Tp, ax, ay, az)

    # The start vector is drawn on rank 0 only (numpy's global generator, so np.random.seed reproduces
    # it), and arnoldi sends it to the others: every rank perturbs with the same vector.
    start = start_vector(solver.model.size(), solver.stability_guess) if root else None
    if solver.stability_guess is not None:
        logger.info(f"Arnoldi start from {len(solver.stability_guess)} guess mode(s)")

    Q, H = arnoldi(apply_DG, start, solver.Neigen, project, comm, _stopping_test(solver, Tp))

    small_vectors, summary = None, None
    if root:
        growthrate, eigenvalues, res, small_vectors = ritz(H, Tp)
        summary = (growthrate, eigenvalues, res)
        if H.shape[1] < solver.Neigen:
            logger.info(f"Arnoldi converged after {H.shape[1]} of at most {solver.Neigen} iterations")
    growthrate, eigenvalues, res = bcast_value(comm, summary)

    def ritz_vectors(cols):
        modes = None
        if root:
            Y = small_vectors[:, np.asarray(cols, dtype=int)]
            # real and imaginary parts separately: no complex copy of the whole basis
            modes = np.matmul(Q[:, 0:-1], Y.real) + 1j*np.matmul(Q[:, 0:-1], Y.imag)
        return bcast_array(comm, modes)

    if solver.arnoldi_warm_start:  # the leading modes start the next analysis (continuation)
        leading = range(min(solver.arnoldi_nconv, len(growthrate)))
        solver.stability_guess = list(ritz_vectors(leading).T)

    return growthrate, eigenvalues, ritz_vectors, res


def _neutral_projection(solver, x0):
    """A function that removes the neutral directions of the solution x0 from a vector."""
    basis = neutral_basis(solver, x0)

    def project(v):
        v = v.copy()
        for u in basis:
            v -= u*np.vdot(u, v)
        return v
    return project


def _stopping_test(solver, Tp):
    """The test that arnoldi calls on rank 0 after every step. It adds one row to
    stability/arnoldi_history.csv, with growth rate and relative Ritz residual of the arnoldi_nconv leading
    modes. It returns True once all these residuals are below arnoldi_tol (None: never)."""
    nconv = solver.arnoldi_nconv
    history = os.path.join(solver.odir, 'stability', 'arnoldi_history.csv')
    if is_root(solver.comm):
        start_history(history, 'step', nconv)

    def converged(H, k):
        growthrate, eigenvalues, res, _ = ritz(H, Tp)
        relative = res[:nconv]/np.abs(eigenvalues[:nconv])
        add_to_history(history, [k], growthrate, relative, nconv)
        if solver.arnoldi_tol is None or k < nconv:
            return False
        logger.info(f"Arnoldi step {k}: max relative residual of the {nconv} leading modes "
                    f"{relative.max():.2e}")
        return relative.max() < solver.arnoldi_tol
    return converged


# ======================================================================
# 3. Eigenvalue problem of the equations
# ======================================================================
def _stability_evp(solver, xi):
    """Growth rates from the model's eigenvalue problem (EVP) about the steady solution, without any
    simulation. A traveling wave is steady in the frame that moves with it, at the speed c = a L / Tp for
    each searched shift a. With projectNeutralDrift, the neutral shift modes are dropped and Neigen other
    modes are returned. If the problem does not fit into memory, Arnoldi is used instead."""
    if solver.Tsearch:
        raise ValueError("stability_method='evp' needs a steady base state (equilibrium or traveling "
                         "wave); use 'arnoldi' for periodic and relative periodic orbits.")
    model = solver.model
    x0, Tp, ax, ay, az = solver.unpack_xi(xi)
    shifts = [ax, ay, az] if model.dim == 3 else [ax, az]
    frame_velocity = [a*L/Tp for a, L in zip(shifts, model.bounds)]
    exclude = neutral_basis(solver, x0) if solver.projectNeutralDrift else None
    try:
        growthrate, eigenvectors = model.solve_evp(x0, N=solver.Neigen, target=solver.evp_target,
                                                   frame_velocity=frame_velocity, exclude=exclude)
    except EVPTooLargeError as exc:
        logger.warning(f"{exc} Falling back to Arnoldi for this stability analysis.")
        return _stability_arnoldi(solver, xi)
    return growthrate, np.exp(growthrate*Tp), eigenvectors, None
