"""
Follow the edge between laminar and turbulent flow.

Some flows can be laminar or turbulent at the same parameters: small disturbances die out, large ones
grow into turbulence. The boundary between the two sets of starting states is called the edge. A flow
that starts exactly on it goes neither way. Its long-time state, the edge state, is often a simple
unstable solution and a good first guess for ECSSolver.
(Skufca, Yorke & Eckhardt 2006; Schneider, Eckhardt & Yorke 2007)

The method
----------
We look at states on the straight line between a laminar state x_a and a turbulent state x_b,

    x(lam) = x_a + lam (x_b - x_a),    lam in [0, 1]

    1. bisect : let x(lam) evolve until its cross-flow energy Ecf = 1/2 <w^2> falls below E_lo
                (laminar) or rises above E_hi (turbulent). Halve the interval [lam_lo, lam_hi] that
                holds the edge until its two end states are closer than bisect_tol (L2 norm of the
                difference).
    2. follow : let both end states evolve in steps of dt_check until they are further apart than
                delta_max, or one of them leaves E_lo < Ecf < E_hi.
    3. refine : bisect again between the pair at the last check before that, and repeat until the
                edge trajectory reaches the time T_track.

"Halve" can mean two things: the middle in the L2 norm of x - x_a (bisect_in='l2':
lam = (lam_lo + lam_hi)/2), or the middle in its cross-flow energy, which grows like lam^2
(bisect_in='ecf': lam^2 = (lam_lo^2 + lam_hi^2)/2). Both converge to the same edge.

Output
------
The state on the laminar side traces the edge. Its history (t, Ecf, L2 norm) is written to
edge_history.csv in odir, and its latest state to edge_state.
"""
import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


class EdgeTracker:
    """Follows the edge of a model.

        tracker = EdgeTracker(model, {'E_lo': 1e-8, 'E_hi': 1e-3, ...})
        x_edge = tracker.track(x_lam, x_turb, T_track=200.0)

    model: a flow model of decs/physics/, or any object with flow_map(x, T, callback),
    cross_flow_energy(x=None), l2norm(x) and save_state(name, x).

    Required in params:
        E_lo, E_hi   a state is laminar when Ecf falls below E_lo, turbulent when it rises above E_hi
        T_max        longest simulation to classify one state
        dt_check     time between two checks of the distance while following the edge
        delta_max    distance of the two states that starts a new bisection
        bisect_tol   distance of the two states at which a bisection stops (below delta_max)
    Optional:
        bisect_in    'l2' (default) or 'ecf', see the top of this file
        check_every  look at Ecf every this many time steps (default 10)
        odir         output folder (default './edge/')
    """

    def __init__(self, model, params):
        self.model = model
        self.E_lo = params['E_lo']
        self.E_hi = params['E_hi']
        self.T_max = params['T_max']
        self.dt_check = params['dt_check']
        self.delta_max = params['delta_max']
        self.bisect_tol = params['bisect_tol']
        self.bisect_in = params.get('bisect_in', 'l2')
        self.check_every = params.get('check_every', 10)
        self.odir = params.get('odir', './edge/')
        if self.bisect_in not in ('l2', 'ecf'):
            raise ValueError(f"bisect_in must be 'l2' or 'ecf', not {self.bisect_in!r}")
        if not 0 < self.E_lo < self.E_hi:
            raise ValueError("need 0 < E_lo < E_hi")
        if not self.bisect_tol < self.delta_max:
            raise ValueError("need bisect_tol < delta_max")
        self.history = []          # rows (t, Ecf, L2 norm) of the edge trajectory

    def classify(self, x):
        """Is x 'laminar' or 'turbulent'? Let it evolve until Ecf leaves (E_lo, E_hi). A state still
        undecided after T_max is classified by comparing Ecf with sqrt(E_lo*E_hi)."""
        decided = []

        def callback(solver):
            if solver.iteration % self.check_every == 0:
                E = self.model.cross_flow_energy()
                if E < self.E_lo:
                    decided.append('laminar')
                elif E > self.E_hi:
                    decided.append('turbulent')
            return bool(decided)

        self.model.flow_map(x, self.T_max, callback)
        if decided:
            return decided[0]
        E = self.model.cross_flow_energy()
        logger.warning(f"Undecided after T_max = {self.T_max} (Ecf = {E:.6e}); "
                       "consider a larger T_max or other thresholds.")
        return 'laminar' if E < np.sqrt(self.E_lo*self.E_hi) else 'turbulent'

    def bisect(self, xa, xb):
        """Step 1: find the edge on the line from the laminar state xa to the turbulent state xb.
        Returns two states closer than bisect_tol, one on each side of the edge."""
        d = xb - xa
        dist = self.model.l2norm(d)
        lo, hi = 0.0, 1.0
        n = 0
        while (hi - lo)*dist > self.bisect_tol:
            mid = 0.5*(lo + hi) if self.bisect_in == 'l2' else np.sqrt(0.5*(lo**2 + hi**2))
            if self.classify(xa + mid*d) == 'laminar':
                lo = mid
            else:
                hi = mid
            n += 1
            logger.info(f"Bisection {n}: lambda in [{lo:.15f}, {hi:.15f}], "
                        f"distance {(hi - lo)*dist:.3e}")
        return xa + lo*d, xa + hi*d

    def follow(self, xa, xb):
        """Step 2: let the two states evolve in steps of dt_check until they separate.
        Returns the pair at the last check before that, and the time advanced."""
        elapsed = 0.0
        while True:
            ya = self.model.flow_map(xa, self.dt_check)
            yb = self.model.flow_map(xb, self.dt_check)
            Ea, Eb = self.model.cross_flow_energy(ya), self.model.cross_flow_energy(yb)
            dist = self.model.l2norm(yb - ya)
            inside = self.E_lo < Ea < self.E_hi and self.E_lo < Eb < self.E_hi
            if dist > self.delta_max or not inside:
                return xa, xb, elapsed
            xa, xb = ya, yb
            elapsed += self.dt_check
            self._record(self._t + elapsed, xa)

    def track(self, x_lam, x_turb, T_track):
        """Follow the edge until the time T_track, starting between the laminar state x_lam and the
        turbulent state x_turb. Returns the final edge state; the history is in self.history."""
        xa, xb = np.array(x_lam, dtype=float), np.array(x_turb, dtype=float)
        if self.classify(xa) != 'laminar':
            raise ValueError("x_lam is not classified laminar (check E_lo)")
        if self.classify(xb) != 'turbulent':
            raise ValueError("x_turb is not classified turbulent (check E_hi)")
        self.history = []
        self._t = 0.0
        self._init_csv()
        while True:
            xa, xb = self.bisect(xa, xb)
            if self._t == 0.0:
                self._record(0.0, xa)
            if self._t >= T_track:
                break
            xa, xb, dt = self.follow(xa, xb)
            if dt == 0.0:
                raise RuntimeError("Bracket states separated within one dt_check; "
                                   "reduce dt_check or bisect_tol.")
            self._t += dt
            logger.info(f"Edge at t = {self._t:.6f}: Ecf = {self.history[-1][1]:.6e}, "
                        f"L2 norm = {self.history[-1][2]:.6e}")
            self.model.save_state(os.path.join(self.odir, 'edge_state'), xa)
        return xa

    def _init_csv(self):
        """Start edge_history.csv with its header line."""
        if self.model.dist.comm.rank == 0:
            os.makedirs(self.odir, exist_ok=True)
            with open(os.path.join(self.odir, 'edge_history.csv'), 'w') as f:
                f.write("t, Ecf, L2norm\n")

    def _record(self, t, x):
        """Add the edge state x at time t to the history and to edge_history.csv."""
        row = (t, self.model.cross_flow_energy(x), self.model.l2norm(x))
        self.history.append(row)
        if self.model.dist.comm.rank == 0:
            with open(os.path.join(self.odir, 'edge_history.csv'), 'a') as f:
                f.write(", ".join(f"{v:.12e}" for v in row) + "\n")
