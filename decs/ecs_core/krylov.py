"""
Solves the linear system of a Newton step with GMRES, and keeps the step inside a trust region.

The problem
-----------
A Newton step needs the vector dx with

    A dx = b

A is a large matrix that nobody has written down. We can only ask for the product A v with a chosen
vector v, and each product is expensive (one run of the flow). In newton.py, A is the derivative of
G(x) - x and b is the residual x - G(x). Nothing in this file knows that: A enters as a function
matvec(v), so everything here can be tested with small matrices (tests/test_krylov.py).

GMRES: solve it with few products
---------------------------------
Try the vector b first, then what A makes of it, then what A makes of that, and so on. The space of
all combinations of b, A b, A (A b), ... is called a Krylov space. GMRES looks for the best dx in
this space, the one that makes ||A dx - b|| smallest, and adds one vector (one product) at a time.
Often far fewer vectors than unknowns are enough.

The vectors are made orthonormal (perpendicular, of length 1) and stored as the columns of Q. What A
does to them is stored in a small matrix H. This turns the large problem into a small one:

    Q (n, k+1)   the orthonormal vectors; the first one is Q[:, 0] = -b/||b||
    H (k+1, k)   what A does to them: A Q[:, :k] = Q H   (a Hessenberg matrix: zero below the
                 first subdiagonal)
    w (k,)       the unknowns of the small problem: dx = Q[:, :k] w
    beta         ||b||
    res_sq       ||A dx - b||^2 = ||H w + beta e1||^2, with e1 = (1, 0, 0, ...)

n is the number of unknowns and k the number of GMRES vectors. The plus sign in the last line is
there because Q starts with -b instead of b. Q is orthonormal, so lengths are the same in the large
and in the small problem: ||dx|| = ||w||.

The hookstep and the trust region: do not step too far
------------------------------------------------------
The flow is nonlinear, so the linear system describes it only near the current state. We trust it up
to a distance called the trust radius. The hookstep is the best dx with ||dx|| <= radius. After the
step we compare the true residual with the one the linear system predicted, and choose the next
radius from that.

How to read this file
---------------------
    1. GMRES                       gmres_hookstep: start here
    2. The small problem           hookstep, linear_residual
    3. The trust region            trust_region_step
    4. Krylov subspace recycling   use the vectors of earlier solves again
    5. MPI                         send values from process 0 to the others

MPI
---
With several processes (comm given, comm.size > 1), only process 0 ("rank 0", the root) stores Q, H,
w and res_sq and computes with them; they are None on the others. Three rules keep the processes
together:

    - matvec and evaluate run the flow on all processes, so every process must call them
      ("collective" calls), with the same vector: process 0 sends it to the others first.
    - Every decision that changes what happens next (stop GMRES, shrink the radius) is taken on
      process 0 and sent to the others.
    - A function whose description says "collective" must be called by every process.

The vectors therefore take n*(k+1) numbers of memory on process 0 and nothing on the others, however
many processes there are. With comm None or a single process this is plain serial numpy.
"""
import logging
import numpy as np
import scipy.optimize

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# 1. GMRES
# ----------------------------------------------------------------------
def gmres_hookstep(matvec, b, kmax, radius, kmin=1, min_error=0.0, comm=None, rel_tol=None, reuse=None):
    """Solve A dx = b approximately, with ||dx|| <= radius. The solution is dx = Q[:, :k] w.

    matvec     function that returns A v. Collective: called on every process with the same v
    b          right-hand side, only read on process 0
    kmax       largest number of vectors
    radius     trust radius
    kmin       smallest number of vectors before one of the two tests below may stop GMRES
    min_error  stop when res_sq, the squared error of the step inside the trust region, is below this
    rel_tol    stop when ||A dx - b||/||b|| without trust region (linear_residual) is below this
    reuse      a KrylovRecycle or another preconditioner with the same methods (part 4)

    Returns (Q, H, k, beta, w, res_sq), see the top of this file. Q has the shape (n, k+1). With
    several processes only k is known on all of them; the rest is None except on process 0.

    With a preconditioner M^-1 (an approximate inverse of A), A is multiplied by better vectors: P[:, k-1] is
    M^-1 Q[:, k-1], made orthonormal to the earlier columns of P, and A P = Q H. This is called
    flexible GMRES. The step is dx = P w, still with ||dx|| = ||w||, so the trust region works as
    before. P, of shape (n, k), is then returned in place of Q."""
    root = is_root(comm)
    Q = H = beta = w = res_sq = None
    if root:
        r = -b
        beta = np.linalg.norm(r)
        Q = np.zeros((b.size, kmax+1), order='F')  # by columns: orthogonalize is several times faster
        H = np.zeros((kmax+1, kmax))
        Q[:, 0] = r/beta if beta > 0 else r
        # u is normal to all columns of H[:k+1, :k], with u[0] = 1. The part of beta e1 that no w can
        # remove lies along u, so the relative residual is 1/||u||. Each vector adds one entry to u.
        u = np.zeros(kmax+1)
        u[0] = 1.0
        precondition = reuse.preconditioner() if reuse is not None else None
        if precondition is not None:
            P = np.zeros((b.size, kmax), order='F')

    for k in range(1, kmax+1):
        # the next vector to multiply by A
        z = Q[:, k-1] if root else None
        if root and precondition is not None:
            z = precondition(z)
            for _ in range(2):  # twice: M^-1 v is nearly dependent if A has neutral directions
                z, h = orthogonalize(P, k-1, z)
                z = z/h[k-1]
            P[:, k-1] = z
        v = matvec(bcast_array(comm, z))

        # the part of the product that is new becomes the next column of Q
        stop = False
        if root:
            v, h = orthogonalize(Q, k, v)
            H[:k+1, k-1] = h
            closed = h[k] == 0      # nothing new: the solution lies in the vectors found so far
            if not closed:
                Q[:, k] = v/h[k]
            if rel_tol is not None:
                if not closed:
                    u[k] = -np.dot(h[:k], u[:k])/h[k]
                    rel = 1/np.linalg.norm(u[:k+1])
                # If A has a neutral direction, round-off can make this quick value too small, but not
                # too large. So the slower linear_residual has to confirm it before GMRES stops.
                if closed or rel < rel_tol:
                    rel = linear_residual(H, beta, k)
                logger.info(f"GMRES iteration {k}, relative residual: {rel:.5e}")
                stop = kmin <= k and rel < rel_tol
            stop = stop or closed
            # the hookstep is only needed for the min_error test and at the last step
            if min_error > 0 or stop or k == kmax:
                w, res_sq = hookstep(H, beta, k, radius)
                # NOTE: res_sq is the *squared* residual of the linear system (logged as "residual norm")
                logger.info(f"GMRES iteration {k}, residual norm: {np.abs(res_sq):.5e}")
                stop = stop or (kmin <= k and np.abs(res_sq) < min_error)
        if bcast_value(comm, stop):
            break

    if root and reuse is not None:
        basis = (Q if precondition is None else P)[:, :k]
        reuse.store(basis.copy(), Q[:, :k+1] @ H[:k+1, :k])  # the vectors and A times the vectors
        if precondition is not None:
            return basis, H, k, beta, w, res_sq
    return (Q[:, :k+1] if root else None), H, k, beta, w, res_sq


def orthogonalize(Q, k, v):
    """Remove from v its parts along the first k columns of Q, one after the other (modified
    Gram-Schmidt). Returns (v, h): h[:k] are the parts removed and h[k] is the length of what is left.
    The returned v is not scaled to length 1."""
    h = np.zeros(k+1)
    for j in range(k):
        h[j] = np.matmul(np.conj(Q[:, j]), v)
        v = v - h[j]*Q[:, j]
    h[k] = np.linalg.norm(v)
    return v, h


# ----------------------------------------------------------------------
# 2. The small problem: k unknowns instead of n
# ----------------------------------------------------------------------
def hookstep(H, beta, k, radius):
    """The best step inside the trust region: the w that makes ||H[:k+1, :k] w + beta e1||^2 smallest,
    with ||w|| <= radius. Returns (w, this smallest value).

    With the singular value decomposition H = U D V^T and p = -beta U^T e1, the solution is
    w = V (D p/(D^2 + mu)). mu = 0 gives the full step. If that is too long, mu > 0 is the number for
    which ||w|| = radius."""
    F = H[:k+1, :k]
    if not np.isfinite(F).all():     # the flow blew up; an error here would stop process 0 alone
        return np.zeros(k), np.nan
    U, D, Vt = np.linalg.svd(F, full_matrices=False)
    p = -beta*U[0]
    # Singular values at the level of round-off belong to neutral directions: no step along them.
    keep = D > k*np.finfo(float).eps*D[0]
    D, Vt, p = D[keep], Vt[keep], p[keep]

    def length(mu):
        return np.linalg.norm(D*p/(D**2 + mu))

    mu = 0.0
    if length(0.0) > radius:
        mu_max = 2*np.linalg.norm(D*p)/radius    # here the step is certainly short enough
        mu = scipy.optimize.brentq(lambda m: 1/length(m) - 1/radius, 0.0, mu_max, xtol=1e-300, rtol=1e-14)
    w = Vt.T @ (D*p/(D**2 + mu))
    r = F @ w
    r[0] += beta
    return w, r @ r


def linear_residual(H, beta, k):
    """How well k vectors can solve the linear system without a trust region: the smallest possible
    ||A dx - b||/||b||. It is 1 at the start and 0 for an exact solution."""
    beta_e1 = np.zeros(k+1)
    beta_e1[0] = beta
    y = np.linalg.lstsq(H[:k+1, :k], -beta_e1, rcond=None)[0]
    return np.linalg.norm(np.matmul(H[:k+1, :k], y) + beta_e1)/beta if beta > 0 else 0.0


# ----------------------------------------------------------------------
# 3. The trust region
# ----------------------------------------------------------------------
def trust_region_step(Q, H, k, beta, w, res_sq, radius, b_norm, evaluate,
                      radius_min, radius_max, comm=None):
    """Try the step dx = Q[:, :k] w. While the true residual does not fall by at least 1 %, halve the
    radius (as long as it is above radius_min) and try the shorter hookstep; this needs no new GMRES vectors. Then
    choose the radius of the next Newton step.

    Q, H, k, beta, w, res_sq  from gmres_hookstep; all but k are only read on process 0
    b_norm                    true residual before the step
    evaluate                  evaluate(dx) returns (true residual after the step, extra). Collective.
                              extra is anything the caller wants back for the accepted step

    The next radius depends on ratio = true / predicted decrease of the residual:
        ratio > 0.75 and the step was limited by the radius   double it (at most radius_max)
        ratio < 0.25                                          halve it
        otherwise                                             keep it

    Returns (dx, res_sq of the step, next radius, extra), on every process."""
    root = is_root(comm)
    b_norm = bcast_value(comm, b_norm)
    dx = bcast_array(comm, np.matmul(Q[:, 0:k], w) if root else None)
    new_norm, extra = evaluate(dx)
    new_norm = bcast_value(comm, new_norm)

    # 'not <=' instead of '>': also true if the flow blew up and new_norm is nan
    while not new_norm <= 0.99*b_norm and radius > radius_min:
        radius = 0.5*radius
        if root:
            w, res_sq = hookstep(H, beta, k, radius)
        dx = bcast_array(comm, np.matmul(Q[:, 0:k], w) if root else None)
        new_norm, extra = evaluate(dx)
        new_norm = bcast_value(comm, new_norm)

    decision = None
    if root:
        predicted = b_norm - np.sqrt(max(res_sq, 0.0))
        ratio = (b_norm - new_norm)/predicted if predicted > 0 else 0.0
        on_boundary = np.linalg.norm(w) >= 0.99*radius
        if ratio > 0.75 and on_boundary:
            radius_next = min(2.0*radius, radius_max)
        elif ratio < 0.25:
            radius_next = 0.5*radius
        else:
            radius_next = radius
        logger.info(f"Trust region: used {radius:.4g}, actual/predicted reduction {ratio:.3f}, "
                    f"next {radius_next:.4g}")
        decision = (np.abs(res_sq), radius_next)
    error, radius_next = bcast_value(comm, decision)
    return dx, error, max(radius_next, radius_min), extra


# ----------------------------------------------------------------------
# 4. Krylov subspace recycling (option krylov_recycle)
# ----------------------------------------------------------------------
class KrylovRecycle:
    """Uses the vectors of earlier linear solves to make the next one shorter.

    A changes little from one Newton step to the next. So the products of earlier steps, W = A Z for
    the vectors Z, still tell roughly how to undo A: whatever part of a vector v lies in the space of
    the columns of W, we know what A was applied to. On the rest we use that A is close to -1 on
    everything that decays during Tp (A = DG - I, and DG is small there). Together:

        M^-1 v = Z W^+ v - (v - W W^+ v)        (W^+: pseudo-inverse of W)

    This is close to A^-1 on the columns of W, and costs no product with A. It only chooses better
    vectors for GMRES: the residual that GMRES makes small is still the true one of the linear system.

    Kept on process 0 only: at most nmax pairs (z, A z), the latest ones."""

    def __init__(self, nmax, rcond=1e-6):
        """nmax: number of pairs kept. rcond: directions of W weaker than rcond times the strongest
        one are left out."""
        self.nmax, self.rcond = nmax, rcond
        self.Z = self.W = None

    def store(self, Z, W):
        """Add the pairs (Z, W = A Z), one per column, and forget the oldest ones beyond nmax."""
        if self.Z is not None:
            Z, W = np.hstack([self.Z, Z]), np.hstack([self.W, W])
        self.Z, self.W = Z[:, -self.nmax:], W[:, -self.nmax:]

    def preconditioner(self, rest=None):
        """The function v -> M^-1 v, or `rest` (None: no preconditioner) if nothing is stored yet.
        rest: another preconditioner for the part of v outside the columns of W, used instead of -1
        (AdvDiffPreconditioner)."""
        if self.Z is None:
            return rest
        # W^+ = (W^T W)^+ W^T needs only the small matrix W^T W; its eigenvalues are the squares of the
        # strengths of the directions of W
        Z, W = self.Z, self.W
        gram = W.T @ W
        norms = np.sqrt(np.diag(gram))
        d2, V = np.linalg.eigh(gram/np.outer(norms, norms))
        keep = d2 > self.rcond**2*d2[-1]       # directions repeated in several solves are used once
        V = V[:, keep]/norms[:, None]
        inverse = (V/d2[keep]) @ V.T

        def apply(v):
            c = inverse @ (W.T @ v)   # W c is the part of v in the space of W ...
            r = v - W @ c             # ... and r the rest
            return Z @ c + (rest(r) if rest else -r)
        return apply


# ----------------------------------------------------------------------
# 5. MPI: send values from process 0 to the others
#
# comm is an mpi4py communicator, or anything with the same rank, size, bcast and Bcast.
# ----------------------------------------------------------------------
def is_root(comm):
    """True on process 0, and always without MPI (comm None)."""
    return comm is None or comm.rank == 0


def _parallel(comm):
    """True if there is more than one process."""
    return comm is not None and comm.size > 1


def bcast_value(comm, value):
    """The value of process 0, on every process. For small Python objects: numbers, flags, short
    arrays. Collective."""
    return comm.bcast(value, root=0) if _parallel(comm) else value


def bcast_array(comm, a):
    """The numpy array of process 0, on every process; the others pass None. For large arrays: the
    numbers are sent directly, without packing them as a Python object. Collective."""
    if not _parallel(comm):
        return a
    meta = comm.bcast((a.shape, a.dtype.str) if comm.rank == 0 else None, root=0)
    buf = np.ascontiguousarray(a) if comm.rank == 0 else np.empty(meta[0], dtype=np.dtype(meta[1]))
    comm.Bcast(buf, root=0)
    return buf
