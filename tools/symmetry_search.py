"""
Find the symmetries of a state, and tell whether two states are copies of each other.

Use it e.g. on a solution that was found without imposing a symmetry, or to check whether a solution
is new.

How it works: apply every combination of reflections R (x -> -x, [y -> -y], z -> -z) to the state x.
For each one, find the shift a along the periodic directions that brings the result closest to x:

    d(R, a) = || S(a) R x - x || / || x ||

(shifted_distance does this with FFTs, and refines the shift between grid points.) If d is almost
zero, "reflect with R, then shift by a" is a symmetry of x. It is returned as a
Symmetry s(sx, sy, sz, ax, ay, az), ready for ECSSolver.sigma, and d is checked with
model.apply_symmetry.

Pure shifts (no reflection) are tested for half of the box only, since a shift by zero is always a
symmetry.
"""
import itertools
import logging
import numpy as np
from physics.symmetry import Symmetry
from .poincare import shifted_distance

logger = logging.getLogger(__name__)


def _axis_names(model):
    """Names of the directions of the model."""
    return ('x', 'y', 'z') if model.dim == 3 else ('x', 'z')


def _distance(model, x, sigma):
    """How much sigma changes x: ||sigma(x) - x|| / ||x|| (0: sigma is a symmetry of x)."""
    return np.linalg.norm(model.apply_symmetry(x, sigma) - x)/np.linalg.norm(x)


def find_symmetries(model, x):
    """Test all combinations of reflections, each with its best shift.

    Returns a list of dicts, best first:
      'symmetry' : a Symmetry; use it as ECSSolver.sigma
      'distance' : ||symmetry(x) - x|| / ||x||: close to zero if x really has this symmetry
      'center'   : shifts {'ax': ..} that move x to the centre of the reflection. The moved state
                   x_c = Symmetry(**center)(x) has the same symmetry, but without a shift along the
                   reflected periodic directions.
    """
    names = _axis_names(model)
    periodic = names[:-1] if model.bounded else names
    results = []
    for flips in itertools.product((1, -1), repeat=model.dim):
        refl = dict(zip(['s' + n for n in names], flips))
        reflected = [n for n in names if refl['s' + n] == -1]
        if not reflected:
            # pure translations: half-domain shifts along every subset of periodic directions
            for k in range(1, len(periodic) + 1):
                for sub in itertools.combinations(periodic, k):
                    sigma = Symmetry(**{'a' + n: 0.5 for n in sub})
                    results.append({'symmetry': sigma, 'distance': _distance(model, x, sigma),
                                    'center': {}})
            continue
        y = model.apply_symmetry(x, Symmetry(**refl))
        _, shifts = shifted_distance(model, x, y, periodic)
        sigma = Symmetry(**refl, **shifts)
        d = _distance(model, x, sigma)
        # round shifts within round-off of 0 or 1/2 (e.g. 4.9999999999999994e-01)
        snapped = {k: np.round(2*v)/2 + 0.0 if abs(2*v - np.round(2*v)) < 1e-10 else v
                   for k, v in shifts.items()}
        sigma_s = Symmetry(**refl, **snapped)
        d_s = _distance(model, x, sigma_s)
        if d_s <= 2*d + 1e-14:
            sigma, d, shifts = sigma_s, d_s, snapped
        # x = S(a) R x  =>  x_c = S(b) x satisfies x_c = S(a + 2b) R x_c along reflected axes
        center = {'a' + n: -shifts['a' + n]/2 for n in reflected if 'a' + n in shifts}
        results.append({'symmetry': sigma, 'distance': d, 'center': center})
    results.sort(key=lambda r: r['distance'])
    return results


def reflections(model):
    """List all combinations of reflections of the directions of the model, "no reflection" first."""
    names = _axis_names(model)
    return [Symmetry(**{'s' + n: f for n, f in zip(names, flips)})
            for flips in itertools.product((1, -1), repeat=model.dim)]


def symmetry_distance(model, x, y):
    """How far apart are x and y, after the best reflection and shift of y?

    Use it to tell whether a converged solution x is only a copy of a known one y. Returns
    (distance, sigma): min over reflections R and shifts a (in the periodic directions) of
    ||S(a) R y - x|| / ||x||, and the Symmetry sigma that brings y closest to x."""
    names = _axis_names(model)
    periodic = names[:-1] if model.bounded else names
    best = (np.inf, None)
    for refl in reflections(model):
        d, shifts = shifted_distance(model, x, model.apply_symmetry(y, refl), periodic)
        if d < best[0]:
            best = (d, Symmetry(sx=refl.sx, sy=refl.sy, sz=refl.sz, **shifts))
    return best


def nearest_solution(model, x, catalogue):
    """Compare x with all states of catalogue, a dict {name: state vector}.
    Returns [(distance, name, sigma)], nearest first; see symmetry_distance."""
    found = [(*symmetry_distance(model, x, y), name) for name, y in catalogue.items()]
    return sorted([(d, name, sigma) for d, sigma, name in found], key=lambda r: r[0])
