"""
Linear (Floquet) stability of a converged solution: Arnoldi iteration on the
linearised flow map DG, optionally with the neutral (drift) directions projected out.

MPI: as in GMRES (krylov.py), the Arnoldi basis Q, the Hessenberg matrix and the Ritz
vectors exist on rank 0 only; every rank runs the time stepper on the vector broadcast
from rank 0, so all ranks apply DG to the same vector. Only the Ritz vectors of the modes
that are saved are formed (Nsave_modes of them), not all Neigen.
"""
import os
import logging
import numpy as np
import scipy.io
import scipy.linalg
from physics.symmetry import Symmetry
from physics.base import EVPTooLargeError
from .krylov import is_root, bcast_value, bcast_array
from .arnoldi import arnoldi, neutral_basis, ritz, start_vector
from .two_grid import stability_two_grid
from .stokes_stability import stability_stokes

logger = logging.getLogger(__name__)


def modes_to_save(growthrate, nsave=None):
    """Indices of the unstable modes (Re(growthrate) > 0) to save, most unstable first; at most nsave of
    them (None: all). A complex pair counts as two modes, so an odd nsave can cut a pair: its partner is
    the complex conjugate and carries no new information."""
    unstable = np.where(growthrate.real > 0.0)[0]
    unstable = unstable[np.argsort(-growthrate.real[unstable], kind='stable')]
    return unstable if nsave is None else unstable[:max(int(nsave), 0)]


def stability(solver, xi, residual_tol=1e-6):
    """Linear stability of the converged solution xi, by solver.stability_method:
        'arnoldi' : Arnoldi iteration on the linearised flow map (any solution type);
        'two-grid': the same operator, with corrections from a coarser grid (any solution type; two_grid.py);
        'evp'     : the model's eigenvalue problem (equilibria and traveling waves only);
        'stokes'  : experimental, 2-D equilibria: coarse-grid modes refined with single implicit steps (stokes_stability.py).
    Saves stability/{eigenvalues,growthrate}.mtx (Floquet multipliers exp(lambda Tp) and
    growth rates lambda, most unstable first), residual.mtx (Arnoldi Ritz residuals) and the
    unstable modes in solver.odir/stability: unstable_mode_<i> (real part) and, for complex modes,
    unstable_mode_<i>_imag -- all of them, or only the solver.Nsave_modes most unstable (i = 0 is the most
    unstable). The eigenvalue files always list all Neigen modes. Skipped, with a warning, if the residual
    over Tp is not below residual_tol."""
    model = solver.model
    comm = model.dist.comm
    norm = np.linalg.norm(solver.residual(xi))
    if norm >= residual_tol:
        logger.warning(f'Stability skipped, no growth rates written: the residual over Tp, {norm:.2e}, is not below '
                       f'{residual_tol:.0e}. Converge the solution again, or pass a larger residual_tol to stability().')
        return
    method = {'coarse': 'two-grid', 'steady': 'stokes'}.get(solver.stability_method, solver.stability_method)  # earlier names
    logger.info(f'Solving linear stability problem around converged solution ({method}) ...')
    out_dir = os.path.join(solver.odir, 'stability')
    if comm.rank == 0:
        os.makedirs(out_dir, exist_ok=True)

    original_symmetry = solver.sigma
    # full stability: no symmetry constraint on perturbations (removes a single Symmetry and
    # every generator of a SymmetryGroup; the original object is restored below)
    solver.sigma = Symmetry()
    try:
        if method == 'arnoldi':
            growthrate, eigenvalues, eigenvectors, res = _stability_arnoldi(solver, xi)
        elif method == 'two-grid':
            growthrate, eigenvalues, eigenvectors, res = stability_two_grid(solver, xi)
        elif method == 'evp':
            growthrate, eigenvalues, eigenvectors, res = _stability_evp(solver, xi)
        elif method == 'stokes':
            growthrate, eigenvalues, eigenvectors, res = stability_stokes(solver, xi, _stability_arnoldi)
        else:
            raise ValueError(f"Unknown stability_method '{method}': use 'arnoldi', 'two-grid', 'evp' or 'stokes'.")

        if comm.rank == 0:
            scipy.io.mmwrite(os.path.join(out_dir, 'eigenvalues.mtx'), eigenvalues.reshape(1, -1))
            scipy.io.mmwrite(os.path.join(out_dir, 'growthrate.mtx'), growthrate.reshape(1, -1))
            if res is not None:
                scipy.io.mmwrite(os.path.join(out_dir, 'residual.mtx'), [res])

        unstable = np.where(growthrate.real > 0.0)[0]
        if unstable.size > 0:
            keep = modes_to_save(growthrate, solver.Nsave_modes)
            logger.info(f"There are {unstable.size} unstable modes; saving {keep.size}.")
            if callable(eigenvectors):      # Arnoldi, coarse: Ritz vectors formed on rank 0 on demand
                modes = eigenvectors(keep)
            else:
                modes = comm.bcast(eigenvectors[:, keep] if comm.rank == 0 else None, root=0)
            for i, mode in enumerate(modes.T):
                model.save_state(filename=os.path.join(out_dir, f'unstable_mode_{i}'),
                                 state_vector=mode.real)
                if np.any(mode.imag):       # complex mode: save_state keeps real data only
                    model.save_state(filename=os.path.join(out_dir, f'unstable_mode_{i}_imag'),
                                     state_vector=mode.imag)
    finally:
        solver.sigma = original_symmetry
    logger.info('Done!')


def _stability_arnoldi(solver, xi):
    """Arnoldi on the linearised flow map DG: Ritz values are the Floquet multipliers.
    Returns (growthrate, eigenvalues, ritz_vectors, res), most unstable first, on every rank.
    ritz_vectors(cols) is collective and returns the Ritz vectors of those columns (complex,
    shape (N, len(cols))) on every rank: they are formed on rank 0 from its Arnoldi basis,
    only for the modes asked for."""
    comm = solver.comm
    root = is_root(comm)
    x0, Tp, ax, ay, az = solver.unpack_xi(xi)
    phi_base = solver.return_map(x0, Tp, ax, ay, az)
    project = None
    if solver.projectNeutralDrift:
        basis = neutral_basis(solver, x0)

        def project(v):
            v = v.copy()
            for u in basis:
                v -= u*np.vdot(u, v)
            return v

    apply_DG = lambda v: solver.return_map_derivative(x0, v, phi_base, Tp, ax, ay, az)
    # start vector drawn on rank 0 only (numpy's global generator, so np.random.seed
    # reproduces it) and broadcast by arnoldi: every rank perturbs with the same vector
    r = start_vector(solver.model.size(), solver.stability_guess) if root else None
    if solver.stability_guess is not None:
        logger.info(f"Arnoldi start from {len(solver.stability_guess)} guess mode(s)")

    # after every step (rank 0): one row of stability/arnoldi_history.csv with the growth rate and
    # relative Ritz residual of the nconv leading modes, then the arnoldi_tol test
    nconv = solver.arnoldi_nconv
    history = os.path.join(solver.odir, 'stability', 'arnoldi_history.csv')
    if root:
        os.makedirs(os.path.dirname(history), exist_ok=True)
        with open(history, 'w') as f:
            f.write('step,' + ','.join(f'lambda_real_{i},lambda_imag_{i},residual_{i}'
                                       for i in range(nconv)) + '\n')

    def converged(H_k, k):
        lam, mu, res_k, _ = ritz(H_k, Tp)
        rel = res_k[:nconv]/np.abs(mu[:nconv])     # relative Ritz residuals of the leading modes
        cells = [f'{lam[i].real:.10e},{lam[i].imag:.10e},{rel[i]:.3e}' for i in range(rel.size)]
        cells += [',,']*(nconv - rel.size)          # fewer modes than nconv in the first steps
        with open(history, 'a') as f:
            f.write(f'{k},' + ','.join(cells) + '\n')
        if solver.arnoldi_tol is None or k < nconv:
            return False
        logger.info(f"Arnoldi step {k}: max relative residual of the {nconv} leading modes {rel.max():.2e}")
        return rel.max() < solver.arnoldi_tol

    Q, H_ = arnoldi(apply_DG, r, solver.Neigen, project, comm, converged)

    eigvecs_H, summary = None, None
    if root:
        growthrate, eigenvalues, res, eigvecs_H = ritz(H_, Tp)  # residuals |h_{m+1,m} y_m|
        summary = (growthrate, eigenvalues, res)
        if H_.shape[1] < solver.Neigen:
            logger.info(f"Arnoldi converged after {H_.shape[1]} of at most {solver.Neigen} iterations")
    growthrate, eigenvalues, res = bcast_value(comm, summary)

    def ritz_vectors(cols):
        modes = None
        if root:
            Y = eigvecs_H[:, np.asarray(cols, dtype=int)]
            # real and imaginary parts separately: no complex copy of the whole basis
            modes = np.matmul(Q[:, 0:-1], Y.real) + 1j*np.matmul(Q[:, 0:-1], Y.imag)
        return bcast_array(comm, modes)

    if solver.arnoldi_warm_start:   # leading modes: start of the next analysis (continuation)
        solver.stability_guess = list(ritz_vectors(range(min(nconv, len(growthrate)))).T)

    return growthrate, eigenvalues, ritz_vectors, res


def _stability_evp(solver, xi):
    """Eigenvalues lambda of the model's EVP about the steady base state (traveling waves
    in their co-moving frame, c = a L / Tp per searched shift). With projectNeutralDrift,
    the neutral shift modes are dropped and Neigen other modes are returned."""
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
