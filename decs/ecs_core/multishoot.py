"""
Multiple shooting: finds long or strongly unstable periodic orbits (PO) and relative periodic
orbits (RPO), for which the usual solver of newton.py has difficulty.

The idea
--------
newton.py starts from one state, runs the flow for the whole period Tp and asks that it comes back
("single shooting"). On an unstable orbit small errors grow during this run; if it is long, they grow
so much that Newton's method has difficulty.

Here the period is cut into m segments of the time tau = Tp/m. Each segment starts from its own state,
and we ask that each segment ends where the next one starts. Errors then grow only during tau, not
during Tp, so the linear systems are better conditioned (easier to solve accurately).

The unknowns
------------
    xi = [x_1, ..., x_m, (Tp), (ax), (ay), (az)]

The equations
-------------
F^tau is the flow over the time tau, S the shift by (ax, ay, az) and sigma the symmetry:

    r_i = x_{i+1} - F^tau(x_i)                       i = 1 .. m-1    (each segment meets the next)
    r_m = x_1     - sigma S(ax, ay, az) F^tau(x_m)                   (the last one meets the first)

For a SymmetryGroup, its projection takes the place of sigma. The phase conditions of ECSSolver are
added, for x_1. Segment i involves only x_i and x_{i+1}, so the Jacobian (the matrix of derivatives)
has blocks only on the diagonal and next to it. One product with it runs every segment once: one
period in total, as in single shooting.

"The solution" is x_1: saving, flow properties, stability (Arnoldi on the map of the full period) and
time histories work as in ECSSolver. With m = 1 the solver is exactly ECSSolver.
"""
import numpy as np
from .newton import ECSSolver


class MultiShootECSSolver(ECSSolver):
    """ECSSolver with multiple shooting. Used in the same way, with one more option in params:
    'n_segments', the number of segments m (default 2). The first guess of the segments comes from
    running the flow from x0."""

    def __init__(self, model, params=None):
        """model and params as in ECSSolver, and params['n_segments']."""
        super().__init__(model, params)
        self.n_segments = (params or {}).get('n_segments', 2)

    # ------------------------------------------------------------------
    # The unknowns xi = [x_1, ..., x_m, (Tp), (ax), (ay), (az)]
    # N is the number of grid values of one state, m the number of segments
    # ------------------------------------------------------------------
    def unpack_xi(self, xi):
        """xi -> (x_1, Tp, ax, ay, az). Parameters that are not searched keep their current value."""
        N, m = self.model.size(), self.n_segments
        values = {'Tp': self.Tp, 'ax': self.ax, 'ay': self.ay, 'az': self.az}
        for i, name in enumerate(self._searched()):
            values[name] = xi[m*N + i]
        return xi[:N], values['Tp'], values['ax'], values['ay'], values['az']

    def segments(self, xi):
        """The first states x_1, ..., x_m of the segments, as an array of shape (m, N)."""
        N, m = self.model.size(), self.n_segments
        return xi[:m*N].reshape(m, N)

    def pack_xi(self, x, Tp, ax=0.0, ay=0.0, az=0.0):
        """(x, Tp, ax, ay, az) -> xi. x is either x_1 alone (the flow is then run from it to get the
        other segments) or all m segments one after the other. Only searched parameters are added."""
        N, m = self.model.size(), self.n_segments
        x = np.asarray(x, dtype=float)
        if x.size == N:
            states = [x]
            for _ in range(m - 1):
                states.append(self.model.flow_map(states[-1], Tp/m))
            x = np.concatenate(states)
        elif x.size != m*N:
            raise ValueError(f"x has size {x.size}; expected {N} (x_1) or {m*N} (all segments)")
        values = {'Tp': Tp, 'ax': ax, 'ay': ay, 'az': az}
        return np.concatenate([x, [values[name] for name in self._searched()]])

    # ------------------------------------------------------------------
    # The map of each segment, the residual and the Jacobian
    # In the code the segments count from 0: segment i goes from x_{i+1} to x_{i+2}
    # ------------------------------------------------------------------
    def _segment_map(self, x, i, tau, ax, ay, az):
        """End of segment i, started from x: the flow over tau. The last segment also gets the shift
        and the symmetry (return_map), because it must meet x_1."""
        if i == self.n_segments - 1:
            return self.return_map(x, tau, ax, ay, az)
        return self.model.flow_map(x, tau)

    def _segment_derivative(self, x, dx, phi, i, tau, ax, ay, az):
        """How the end of segment i changes when its first state x changes along dx (finite
        difference). phi is the end of the segment from x, which is already known."""
        norm_v = np.linalg.norm(dx)
        if norm_v == 0:
            return np.zeros_like(dx)
        epsilon = self._fd_step(x)/norm_v
        return (self._segment_map(x + epsilon*dx, i, tau, ax, ay, az) - phi)/epsilon

    def _evaluate(self, xi):
        """(residual, ends of the segments, shape (m, N)) at xi. The entries of the phase conditions
        are zero."""
        N, m = self.model.size(), self.n_segments
        starts = self.segments(xi)
        _, Tp, ax, ay, az = self.unpack_xi(xi)
        tau = Tp/m
        ends = np.empty((m, N))
        for i in range(m):
            ends[i] = self._segment_map(starts[i], i, tau, ax, ay, az)
        residual = np.zeros_like(xi)
        residual[:m*N] = (-ends + np.roll(starts, -1, axis=0)).ravel()  # roll: the start of the next segment
        return residual, ends

    def _jacobian(self, xi, phi_base):
        """Return a function that multiplies the Jacobian by a vector v = [dx_1, ..., dx_m, dTp, dax, ...]
        (same sign as in ECSSolver). phi_base: the ends of the segments at xi.

            segment i          DF dx_i - dx_{i+1} + (dF/dtau)/m dTp   (+ dG/dax dax + ... in the last)
            phase conditions   (dx_1/dp) . dx_1, one number for each searched parameter p

        The derivatives with respect to the parameters are the same for every v, so they are
        computed only once, here."""
        N, m = self.model.size(), self.n_segments
        starts = self.segments(xi)
        x1, Tp, ax, ay, az = self.unpack_xi(xi)
        tau = Tp/m
        parameter_derivatives = []  # for each parameter: (change of each segment end, dx_1/dp)
        for name in self._searched():
            if name == 'Tp':          # every segment time depends on Tp
                d_ends = [self._derivative('Tp', phi_base[i])/m for i in range(m)]
            else:                     # the shifts act on the last segment only
                d_ends = [None]*(m - 1) + [self._map_derivative(name, starts[m - 1], phi_base[m - 1])]
            parameter_derivatives.append((d_ends, np.conj(self._derivative(name, x1))))

        def multiply(v):
            dX = v[:m*N].reshape(m, N)
            result = np.zeros_like(v)
            blocks = result[:m*N].reshape(m, N)  # the same memory as result, one row per segment
            for i in range(m):
                blocks[i] = (self._segment_derivative(starts[i], dX[i], phi_base[i], i, tau, ax, ay, az)
                             - dX[(i + 1) % m])
            for k, (d_ends, dx1_dp) in enumerate(parameter_derivatives):
                for i in range(m):
                    if d_ends[i] is not None:
                        blocks[i] += d_ends[i]*v[m*N + k]
                result[m*N + k] = np.matmul(dx1_dp, dX[0])
            return result
        return multiply
