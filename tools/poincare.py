"""
Find near-repeats of a flow: first guesses for periodic orbits (PO) and relative periodic orbits (RPO).

The idea
--------
A turbulent flow passes close to unstable periodic orbits again and again. During such a pass it
almost comes back to an earlier state. To find these moments we do not compare all states. We only
compare those at which some quantity g of the flow (e.g. the cross-flow energy) rises through a
fixed value, the level. These moments are the crossings of a Poincare section.

    1. PoincareSection     lets the flow run and records the crossings g(x(t)) = level
    2. recurrence_search   compares the crossings in pairs and returns the best near-repeats

Two states are compared after shifting one of them to the best place in the periodic directions:

    d_ij = min_a || S(a) x_j - x_i || / || x_i ||,      S(a) f(x) = f(x + a L)

This is also how ECSSolver shifts (x0 = S(a) F^Tp(x0)). The best pairs therefore give the first
values for ECSSolver.solve directly: Tp = t_j - t_i and the shifts (ax, ay, az).

docs/finding_po_rpo.md goes through the whole search step by step.
"""
import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


class PoincareSection:
    """Records where a flow crosses g(x) = level.

        section = PoincareSection(model, lambda m: m.cross_flow_energy(), level=40.0)
        crossings = section.run(x0, T=50.0)

    observable   the quantity g: function(model) -> float of the CURRENT state of the model.
                 It is called between time steps, so it must not change the layout of model.fields
                 (evaluate on field copies, as cross_flow_energy() does).
    direction    which crossings count: +1 (g increasing), -1 (g decreasing) or 0 (both)
    check_every  look for a crossing every this many time steps
    refine       True: move each crossing exactly onto the section, to
                 |g - level| <= tol*max(|level|, |g jump|), in at most max_refine steps.
                 False: interpolate linearly between the two checks around it.
    """

    def __init__(self, model, observable, level=0.0, direction=1, check_every=1,
                 refine=True, tol=1e-10, max_refine=20):
        if direction not in (-1, 0, 1):
            raise ValueError("direction must be +1, -1 or 0")
        self.model = model
        self.observable = observable
        self.level = level
        self.direction = direction
        self.check_every = check_every
        self.refine = refine
        self.tol = tol
        self.max_refine = max_refine

    def _crossed(self, g0, g1):
        """Did g pass the level, in the wanted direction, on its way from g0 to g1?"""
        up = g0 < self.level <= g1
        down = g0 > self.level >= g1
        return {1: up, -1: down, 0: up or down}[self.direction]

    def run(self, x0, T, max_crossings=None, odir=None):
        """Let the flow run from x0 for the time T, or until max_crossings are found.

        Returns the crossings as a list of dicts {'t': time, 'x': state, 'g': observable}. With odir,
        also writes odir/crossings.csv and the states odir/crossing_<i>. The state at the end of the
        run is kept in self.final_state: start the next run from it, not from the state of the
        model, which refining the crossings has moved."""
        brackets = []                       # (t0, x0, g0, t1, x1, g1) around each crossing
        prev = {'t': 0.0, 'x': np.array(x0, dtype=float)}
        self.model.set_state(prev['x'])
        prev['g'] = self.observable(self.model)

        def callback(solver):
            if solver.iteration % self.check_every:
                return False
            t, g, x = solver.sim_time, self.observable(self.model), self.model.current_state()
            if self._crossed(prev['g'], g):
                brackets.append((prev['t'], prev['x'], prev['g'], t, x, g))
            prev.update(t=t, x=x, g=g)
            return max_crossings is not None and len(brackets) >= max_crossings

        self.final_state = self.model.flow_map(x0, T, callback)   # before refining moves the state
        crossings = [self._locate(*b) for b in brackets]
        logger.info(f"Poincare section: {len(crossings)} crossings in t <= {T}")
        if odir is not None:
            self.save(crossings, odir)
        return crossings

    def _locate(self, t0, x0, g0, t1, x1, g1):
        """Find the crossing between two checks, (t0, x0) with g = g0 and (t1, x1) with g = g1.
        Returns the dict {'t', 'x', 'g'}."""
        c = self.level
        if not self.refine:
            s = (c - g0)/(g1 - g0)
            return {'t': t0 + s*(t1 - t0), 'x': x0 + s*(x1 - x0), 'g': c}
        # How long must the flow run from x0 until g = c? Guess the time tau on the straight line
        # between the two known values of g, run, and replace one of the ends by the result
        # (regula falsi). When the same end stays twice, halve its value: this avoids slow
        # convergence (the Illinois variant).
        a, ga, b, gb = 0.0, g0 - c, t1 - t0, g1 - c
        scale = self.tol*max(abs(c), abs(g1 - g0))
        tau, x, g, side = b, x1, gb, 0
        for _ in range(self.max_refine):
            tau = (a*gb - b*ga)/(gb - ga)
            x = self.model.flow_map(x0, tau)
            g = self.observable(self.model) - c
            if abs(g) <= scale:
                break
            if np.sign(g) == np.sign(ga):
                a, ga = tau, g
                if side == -1:
                    gb *= 0.5
                side = -1
            else:
                b, gb = tau, g
                if side == 1:
                    ga *= 0.5
                side = 1
        else:
            logger.warning(f"Crossing near t = {t0 + tau:.6g} not refined to tol "
                           f"(|g - level| = {abs(g):.3e})")
        return {'t': t0 + tau, 'x': x, 'g': g + c}

    def save(self, crossings, odir):
        """Write crossings.csv (index, t, g) and the states crossing_<i> to odir."""
        if self.model.dist.comm.rank == 0:
            os.makedirs(odir, exist_ok=True)
            with open(os.path.join(odir, 'crossings.csv'), 'w') as f:
                f.write("i, t, g\n")
                for i, cr in enumerate(crossings):
                    f.write(f"{i}, {cr['t']:.15e}, {cr['g']:.15e}\n")
        for i, cr in enumerate(crossings):
            self.model.save_state(os.path.join(odir, f'crossing_{i}'), cr['x'])


def _blocks(model, x):
    """Cut a state vector into one array (components, *grid_shape) per field."""
    shape = tuple(model.get_grid_shape())
    n = int(np.prod(shape))
    out, cursor = [], 0
    for field in model.fields:
        k = model.dim if len(field.tensorsig) > 0 else 1
        out.append(x[cursor:cursor + k*n].reshape((k,) + shape))
        cursor += k*n
    return out


def shifted_distance(model, x, y, shift_axes=('x',)):
    """How far apart are x and y, once y is shifted to the best place along the periodic shift_axes?

    Returns (distance, shifts): min over a of ||S(a) y - x|| / ||x||, and the best shifts
    {'ax': .., 'az': ..} as fractions of the box. The best shift by whole grid points is found first
    and then refined between grid points with Newton's method."""
    names = ('x', 'y', 'z') if model.dim == 3 else ('x', 'z')
    if model.bounded and names[-1] in shift_axes:
        raise ValueError(f"cannot shift along the bounded direction {names[-1]}")
    shift_axes = sorted(shift_axes, key=names.index)
    axes = [1 + names.index(name) for name in shift_axes]   # +1: component axis first
    others = tuple(i for i in range(1 + model.dim) if i not in axes)
    xh, yh = ([np.fft.fftn(b, axes=axes) for b in _blocks(model, v)] for v in (x, y))
    # The distance is smallest where the correlation, sum x S(a) y, is largest. FFTs give it for all
    # shifts at once: with C(m) = sum conj(X) Y over the components and the other axes,
    # sum x S(a) y ~ Re sum_m C(m) e^{2 pi i m.a}
    C = sum((np.conj(xb)*yb).sum(axis=others) for xb, yb in zip(xh, yh))
    m = np.meshgrid(*[np.fft.fftfreq(n, 1/n) for n in C.shape], indexing='ij')
    corr = np.fft.ifftn(C).real                             # sum x(xi) y(xi + k) for all grid shifts k
    k = np.unravel_index(np.argmax(corr), corr.shape)
    a_grid = np.array(k)/corr.shape
    a0 = a_grid.copy()                                      # start of Newton: parabola through the maximum
    for i, n in enumerate(corr.shape):
        cm, cp = (corr[k[:i] + ((k[i] + s) % n,) + k[i+1:]] for s in (-1, 1))
        if cm - 2*corr[k] + cp < 0:
            a0[i] += 0.5*(cm - cp)/(cm - 2*corr[k] + cp)/n

    def distance(a):    # from the difference: |x|^2 + |y|^2 - 2 sum x S(a) y loses half the digits
        phase = np.expand_dims(np.exp(2j*np.pi*sum(mi*ai for mi, ai in zip(m, a))), others)
        d2 = sum(np.sum(np.abs(phase*yb - xb)**2) for xb, yb in zip(xh, yh))/C.size
        return np.sqrt(d2)/np.linalg.norm(x)

    a = min(_refine_shift(C, m, a0), a0, a_grid, key=distance)
    d = distance(a)
    a = a - np.round(a)                                 # in [-1/2, 1/2]
    return d, {'a' + name: float(ai) for name, ai in zip(shift_axes, a)}


def _refine_shift(C, m, a0, n_iter=20):
    """Newton's method for the shift a that maximises the correlation Re sum_m C(m) e^{2 pi i m.a},
    starting from a0. Stops if a moves further than one grid spacing."""
    a = a0
    for _ in range(n_iter):
        e = C*np.exp(2j*np.pi*sum(mi*ai for mi, ai in zip(m, a)))
        grad = np.array([-(2*np.pi*mi*e).imag.sum() for mi in m])
        hess = np.array([[-(4*np.pi**2*mi*mj*e).real.sum() for mj in m] for mi in m])
        try:
            # least squares: hess is singular for a roll, whose best shift is not unique along it
            step = -np.linalg.lstsq(hess, grad, rcond=1e-12)[0]
        except np.linalg.LinAlgError:
            break
        if np.any(np.abs(a + step - a0) > 1/np.array(C.shape)):  # left the grid cell
            break
        a = a + step
        if np.max(np.abs(step)) < 1e-15:
            break
    return a


def recurrence_search(model, states, times, shift_axes=(), T_min=0.0, T_max=np.inf, n_best=5):
    """Which states come back close to an earlier one? Compares all pairs, e.g. of Poincare crossings.

    states, times   the states and their times
    shift_axes      directions in which the flow may have drifted: () for periodic orbits, ('x',) for
                    relative periodic orbits that drift in x
    T_min, T_max    bounds of the time between the two states. T_max matters: after two or three
                    periods the flow repeats as well.
    n_best          how many pairs to return

    Returns dicts {'i', 'j', 'Tp', 'distance', 'ax', ...}, best first: state j is close to the earlier
    state i, Tp = t_j - t_i, distance = min_a ||S(a) x_j - x_i|| / ||x_i||."""
    found = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            Tp = times[j] - times[i]
            if not T_min <= Tp <= T_max:
                continue
            if shift_axes:
                d, shifts = shifted_distance(model, states[i], states[j], shift_axes)
            else:
                d, shifts = np.linalg.norm(states[j] - states[i])/np.linalg.norm(states[i]), {}
            found.append({'i': i, 'j': j, 'Tp': Tp, 'distance': d, **shifts})
    found.sort(key=lambda r: r['distance'])
    return found[:n_best]
