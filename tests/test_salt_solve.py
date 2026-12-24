"""Sparse salinity solve (ecs_core/salt_solve.py), preconditioner of the one-step Newton solve:
reduction to one grid point per symmetry orbit, fewer GMRES vectors, same solution.
Run: python -m pytest tests"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ecs_core import krylov
from ecs_core.salt_solve import SaltSolve, nested_order, orbit_basis
from physics.symmetry import Symmetry, SymmetryGroup

ROOT = Path(__file__).resolve().parent.parent
PARAMS = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4, 'ext': '.nc'}
SHEAR = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'init_dt': 1e-3, 'ext': '.nc'}
# the 8 symmetries of the 3-D equilibrium of thermohaline shear; without y, those of the 2-D one
GROUP = [Symmetry(sy=-1), Symmetry(sz=-1, ax=0.5, az=0.5), Symmetry(sx=-1, ay=0.5, az=0.5)]


@pytest.fixture(scope='module')
def shear():
    pytest.importorskip("dedalus.public")
    from physics import ThermohalineShear
    return ThermohalineShear(SHEAR, sizes=(16, 8, 12), bounds=(2*np.pi, np.pi, 1.0))


def symmetric_state(model, sigma, amplitude):
    """Divergence-free random state of the large scales with the symmetries of sigma."""
    rng, shape = np.random.default_rng(1), (model.dim + 2,) + tuple(model.sizes)
    F = np.fft.fftn(rng.standard_normal(shape), axes=range(1, model.dim + 1))
    for ax, N in enumerate(model.sizes, 1):
        k = np.abs(np.fft.fftfreq(N, 1/N)).reshape([-1 if a == ax else 1 for a in range(len(shape))])
        F = F*(k <= 1)
    x = np.fft.ifftn(F, axes=range(1, model.dim + 1)).real.ravel()
    return sigma.impose(model, model.step_map(amplitude*x, 1e-6))


def test_orbit_basis_is_the_projection_of_the_model(shear):
    group, n = SymmetryGroup(*GROUP), int(np.prod(shear.sizes))
    E, kept = orbit_basis(tuple(shear.sizes), group)
    assert abs(E.T @ E - np.eye(E.shape[1])).max() < 1e-14
    assert E.shape[1] == kept.size < n/5                        # 8 symmetries, some points on mirrors
    x = shear.step_map(np.random.default_rng(0).standard_normal(shear.size()), 1e-3)
    s = x[4*n:5*n]
    assert np.linalg.norm(E @ (E.T @ s) - group.impose(shear, x)[4*n:5*n]) < 1e-11*np.linalg.norm(s)


def test_orbit_basis_needs_symmetries_of_the_grid():
    with pytest.raises(ValueError, match="grid points"):
        orbit_basis((16, 8, 12), SymmetryGroup(Symmetry(sx=-1, ax=0.123)))


def test_nested_order_is_a_permutation():
    import scipy.sparse as sp
    ring = lambda N: sp.diags([1., 1., 1., 1.], [1, -1, N-1, 1-N], shape=(N, N))
    A = sp.kronsum(ring(20), ring(30)) + sp.identity(600)
    order = nested_order(A.tocsr(), np.array(np.unravel_index(np.arange(600), (30, 20))))
    assert np.array_equal(np.sort(order), np.arange(600))


@pytest.mark.parametrize('group, amplitude', [(SymmetryGroup(GROUP[0]), 2.0), (SymmetryGroup(*GROUP), 4.0)])
def test_fewer_vectors_for_thermohaline_shear(shear, group, amplitude):
    """One linear system of the one-step map at a state with a strong flow."""
    dt = 10.0
    x = symmetric_state(shear, group, amplitude)
    step = lambda y: group.impose(shear, shear.step_map(y, dt))
    base, eps = step(x), 1e-7*np.linalg.norm(x)
    matvec = lambda v: (step(x + eps*v) - base)/eps - v         # GMRES passes unit vectors
    salt = SaltSolve(shear, dt, group)
    salt.update(x, (0, 0, 0))
    vectors = [krylov.gmres_hookstep(matvec, x - base, 150, 1e6, rel_tol=1e-2, reuse=r)[2] for r in (None, salt)]
    assert vectors[1] < 0.6*vectors[0]


def test_same_equilibrium_with_fewer_vectors(monkeypatch):
    pytest.importorskip("dedalus.public")
    from ecs_core import ECSSolver
    from physics import SaltFinger
    from tools.change_grid import change_grid
    fine = SaltFinger(PARAMS, sizes=(128, 128), bounds=(0.6, 1.0), build=False)
    fine.load_state(str(ROOT/'examples'/'Lx0.6_WF'/'solution'))
    model = SaltFinger(PARAMS, sizes=(32, 32), bounds=(0.6, 1.0))
    x0, count, gmres = change_grid(fine, model), [], krylov.gmres_hookstep

    def counted(*args, **kwargs):
        out = gmres(*args, **kwargs)
        count[-1] += out[2]
        return out
    monkeypatch.setattr(krylov, 'gmres_hookstep', counted)
    states = []
    for salt_solve, reuse in ((False, 0), (True, 0), (True, 100)):
        count.append(0)
        solver = ECSSolver(model, {'steady_dt': 1.0, 'salt_solve': salt_solve, 'krylov_reuse': reuse, 'max_iter': 10, 'tol': 1e-9,
                                   'trust_radius': 20.0, 'odir': tempfile.mkdtemp() + '/'})
        solver.sigma.load_from_file(str(ROOT/'examples'/'symmetry_pixz.sym'))
        xi, success, *_ = solver.solve(x0, Tp=0.02)
        assert success and 'continuing with the flow map' not in open(solver.odir + 'output.log').read()
        states.append(xi[:x0.size])
    for x in states[1:]:
        assert np.linalg.norm(x - states[0]) < 1e-7*np.linalg.norm(states[0])
    assert count[1] < 0.6*count[0]
    assert count[2] < count[1]                                  # krylov_reuse on top of the salt solve


def test_not_available_without_salinity_or_bounded():
    class Model:
        bounded = False
    with pytest.raises(ValueError, match="salt_solve is not available"):
        SaltSolve(Model(), 1.0, SymmetryGroup())
