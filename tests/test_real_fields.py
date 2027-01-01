"""Real fields (float64, RealFourier) in the ECS solver, against the complex-field copy of the model that solve_evp uses. The symmetry operations
(decs/physics/symmetry.py) act on Fourier coefficients, stored differently for real and complex
fields; both must give the same state. The flow map and a Newton solve must agree too.
Run: python -m pytest tests"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PARAMS = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4, 'ext': '.nc'}
THS = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Ri': 10.0, 'Lambda': 2.0, 'init_dt': 1e-3, 'ext': '.nc'}


def smooth_state(model, seed=0):
    """Band-limited random state (wavenumbers 0..2 per direction): no Nyquist mode, which only
    the complex basis carries."""
    rng = np.random.default_rng(seed)
    grids = np.meshgrid(*[np.arange(n)/n for n in model.get_grid_shape()], indexing='ij')
    out = []
    for _ in range(model.size()//grids[0].size):
        f = np.zeros_like(grids[0])
        for _ in range(6):
            m = rng.integers(0, 3, len(grids))
            f += rng.standard_normal()*np.cos(2*np.pi*sum(mi*g for mi, g in zip(m, grids)) + rng.uniform(0, 2*np.pi))
        out.append(f.ravel())
    return np.concatenate(out)


def pair(Model, params, sizes, bounds, **kw):
    return [M(params, sizes=sizes, bounds=bounds, **kw) for M in (Model._complex_class(), Model)]


SYMMETRIES = [dict(sx=-1), dict(sy=-1), dict(sz=-1), dict(ax=0.3), dict(ay=0.25), dict(az=0.4),
              dict(sx=-1, sz=-1), dict(sx=-1, ax=0.5, az=0.5), dict(sy=-1, ay=0.5, sz=-1)]


@pytest.mark.parametrize('sizes,bounds', [((16, 12), (0.6, 1.0)), ((12, 8, 16), (0.6, 0.4, 1.0))])
def test_symmetries_agree_for_real_and_complex_fields(sizes, bounds):
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger, Symmetry
    cplx, real = pair(SaltFinger, PARAMS, sizes, bounds, build=False)
    assert real.dist.dtype == np.float64 and cplx.dist.dtype == np.complex128
    x = smooth_state(cplx)
    for kw in SYMMETRIES:
        if len(sizes) == 2 and ('sy' in kw or 'ay' in kw):
            continue
        sigma = Symmetry()
        for name, value in kw.items():
            setattr(sigma, name, value)
        a, b = cplx.apply_symmetry(x, sigma), real.apply_symmetry(x, sigma)
        assert np.linalg.norm(a - x) > 1e-3*np.linalg.norm(x), kw       # the operation does something
        assert np.linalg.norm(a - b) < 1e-11*np.linalg.norm(x), kw


def test_flow_map_agrees_for_real_and_complex_fields():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    cplx, real = pair(SaltFinger, PARAMS, (32, 32), (0.6, 1.0))
    x = 1e-2*smooth_state(cplx)
    for m in (cplx, real):
        m.use_CFL = False
    a, b = cplx.flow_map(x, 0.004), real.flow_map(x, 0.004)
    assert np.linalg.norm(a - b) < 1e-10*np.linalg.norm(a)


def test_newton_converges_to_the_same_equilibrium_with_real_fields():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    from decs import ECSSolver
    from decs.tools.change_grid import change_grid
    cplx, real = pair(SaltFinger, PARAMS, (32, 32), (0.6, 1.0))
    fine = SaltFinger(PARAMS, sizes=(128, 128), bounds=(0.6, 1.0))
    fine.load_state(str(ROOT/'examples'/'Lx0.6_WF'/'solution'))
    guess = change_grid(fine, real)
    found = []
    for model in (cplx, real):
        model.use_CFL = False
        solver = ECSSolver(model, {'max_iter': 10, 'tol': 1e-9, 'trust_radius': 20.0,
                                   'odir': tempfile.mkdtemp() + '/'})
        solver.sigma.load_from_file(str(ROOT/'examples'/'symmetry_pixz.sym'))
        xi, success, res, norm, _ = solver.solve(x0=guess.copy(), Tp=0.02)
        assert success and res < 1e-9
        found.append(xi[:model.size()])
    assert np.linalg.norm(found[0] - found[1]) < 1e-6*np.linalg.norm(found[0])


def test_neutral_directions_agree_for_real_and_complex_fields():
    pytest.importorskip("dedalus.public")
    from decs.physics import ThermohalineShear
    cplx, real = pair(ThermohalineShear, THS, (16, 16), (1.0, 1.0), build=False)
    x = smooth_state(cplx)
    for name in ('x_derivative', 'z_derivative'):
        a, b = getattr(cplx, name)(x), getattr(real, name)(x)
        assert np.linalg.norm(a - b) < 1e-11*np.linalg.norm(a)


def test_solve_evp_from_a_real_model_uses_a_complex_copy():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    cplx, real = pair(SaltFinger, PARAMS, (16, 16), (0.6, 1.0))
    assert SaltFinger(PARAMS, sizes=(16, 16), bounds=(0.6, 1.0), build=False).dist.dtype == np.float64   # default
    zero = np.zeros(cplx.size())
    a, _ = cplx.solve_evp(zero, N=4)
    b, modes = real.solve_evp(zero, N=4)
    assert np.allclose(np.sort_complex(a), np.sort_complex(b), rtol=1e-9, atol=1e-12)
    assert modes.shape[0] == real.size()
