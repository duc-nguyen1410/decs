"""Advection-diffusion preconditioner (decs/ecs_core/advdiff_precond.py) of the one-step Newton solve:
reduction to one grid point per symmetry orbit, fewer GMRES vectors, same solution.
Run: python -m pytest tests"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

from decs.ecs_core import krylov
from decs.ecs_core.advdiff_precond import AdvDiffPreconditioner, difference_matrices, nested_order, orbit_basis
from decs.physics.symmetry import Symmetry, SymmetryGroup

ROOT = Path(__file__).resolve().parent.parent
PARAMS = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4, 'ext': '.nc'}
SHEAR = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'init_dt': 1e-3, 'ext': '.nc'}
# the 8 symmetries of the 3-D equilibrium of thermohaline shear; without y, those of the 2-D one
GROUP = [Symmetry(sy=-1), Symmetry(sz=-1, ax=0.5, az=0.5), Symmetry(sx=-1, ay=0.5, az=0.5)]


@pytest.fixture(scope='module')
def shear():
    pytest.importorskip("dedalus.public")
    from decs.physics import ThermohalineShear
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
    salt = AdvDiffPreconditioner(shear, dt, group)
    salt.update(x, (0, 0, 0))
    vectors = [krylov.gmres_hookstep(matvec, x - base, 150, 1e6, rel_tol=1e-2, reuse=r)[2] for r in (None, salt)]
    assert vectors[1] < 0.6*vectors[0]


def test_same_equilibrium_with_fewer_vectors(monkeypatch):
    pytest.importorskip("dedalus.public")
    from decs import ECSSolver
    from decs.physics import SaltFinger
    from decs.tools.change_grid import change_grid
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
    for advdiff_precond, reuse in ((False, 0), (True, 0), (True, 100)):
        count.append(0)
        solver = ECSSolver(model, {'stokes_precond_dt': 1.0, 'advdiff_precond': advdiff_precond, 'krylov_recycle': reuse, 'max_iter': 10, 'tol': 1e-9,
                                   'trust_radius': 20.0, 'odir': tempfile.mkdtemp() + '/'})
        solver.sigma.load_from_file(str(ROOT/'examples'/'symmetry_pixz.sym'))
        xi, success, *_ = solver.solve(x0, Tp=0.02)
        assert success and 'continuing with the flow map' not in open(solver.odir + 'output.log').read()
        states.append(xi[:x0.size])
    for x in states[1:]:
        assert np.linalg.norm(x - states[0]) < 1e-7*np.linalg.norm(states[0])
    assert count[1] < 0.6*count[0]
    assert count[2] < count[1]                                  # krylov_recycle on top


def test_not_available_without_slow_scalars():
    class Model:
        bounded, slow_scalars = False, {}
    with pytest.raises(ValueError, match="advdiff_precond is not available"):
        AdvDiffPreconditioner(Model(), 1.0, SymmetryGroup())


def test_difference_matrices():
    """Periodic grid, and Chebyshev points between walls: derivatives of functions that vanish on the walls."""
    errors = []
    for N in (32, 64):
        z = np.arange(N)/N
        f, df, d2f = np.sin(2*np.pi*z), 2*np.pi*np.cos(2*np.pi*z), -4*np.pi**2*np.sin(2*np.pi*z)
        periodic = [np.abs(D @ f - g).max() for D, g in zip(difference_matrices(z, period=1.0), (df, df, d2f))]
        z = 0.5 - 0.5*np.cos(np.pi*(np.arange(N) + 0.5)/N)
        f, df, d2f = np.sin(np.pi*z), np.pi*np.cos(np.pi*z), -np.pi**2*np.sin(np.pi*z)
        errors.append(periodic + [np.abs(D @ f - g).max() for D, g in zip(difference_matrices(z, walls=(0, 1)), (df, df, d2f))])
    assert np.all(np.array(errors[1]) < np.array(errors[0])/1.9) and np.max(errors[1]) < 0.05*np.pi**2


@pytest.mark.parametrize('sizes', [(16, 12), (8, 8, 12)])
def test_orbit_basis_between_walls(sizes):
    pytest.importorskip("dedalus.public")
    from decs.physics import BoundedQuasiStaticMagnetoConvection
    dim, n = len(sizes), int(np.prod(sizes))
    model = BoundedQuasiStaticMagnetoConvection({'Ra': 1e4, 'Pr': 1.0, 'Q': 100.0, 'init_dt': 1e-3},
                                                sizes=sizes, bounds=(1.0,)*dim, bounded=True)
    group = SymmetryGroup(Symmetry(sx=-1), Symmetry(sz=-1, ax=0.5))
    E, _ = orbit_basis(sizes, group, bounded=True)
    x = model.step_map(np.random.default_rng(0).standard_normal(model.size()), 1e-3)
    s = x[-n:]                                                  # the temperature comes last
    assert np.linalg.norm(E @ (E.T @ s) - group.impose(model, x)[-n:]) < 1e-11*np.linalg.norm(s)


def test_temperature_of_convection_between_walls():
    """Rayleigh-Benard rolls (stress-free, high Prandtl number): the temperature is the slow scalar. Same roll, fewer vectors."""
    pytest.importorskip("dedalus.public")
    from decs import ECSSolver
    from decs.physics import BoundedQuasiStaticMagnetoConvection
    Ra, Pr, Lx, sizes = 4000.0, 100.0, 2*np.sqrt(2), (32, 24)
    U, n = np.sqrt(Ra*Pr), sizes[0]*sizes[1]                    # velocity unit in thermal diffusion units
    model = BoundedQuasiStaticMagnetoConvection({'Ra': Ra, 'Pr': Pr, 'Q': 0.0, 'stress-free': True, 'init_dt': 1e-3, 'ext': '.nc'},
                                                sizes=sizes, bounds=(Lx, 1.0), bounded=True)
    x, z = np.meshgrid(np.arange(sizes[0])/sizes[0]*Lx, np.ravel(model.bases[-1].global_grid(model.dist, scale=1)), indexing='ij')
    k = 2*np.pi/Lx
    roll = [-40*np.pi/k/U*np.sin(k*x)*np.cos(np.pi*z), 40/U*np.cos(k*x)*np.sin(np.pi*z), 0.3*np.cos(k*x)*np.sin(np.pi*z)]
    x0 = np.concatenate([f.ravel() for f in roll])
    group = SymmetryGroup(Symmetry(sx=-1), Symmetry(sz=-1, ax=0.5))
    step = lambda y: group.impose(model, model.step_map(y, 0.1*U))
    states = []
    for advdiff_precond in (False, True):
        solver = ECSSolver(model, {'stokes_precond_dt': 0.1*U, 'advdiff_precond': advdiff_precond, 'max_iter': 12, 'tol': 1e-9, 'trust_radius': 1e3,
                                   'save_log': False, 'odir': tempfile.mkdtemp() + '/'})
        solver.sigma = group
        xi, success, *_ = solver.solve(x0, Tp=0.02)
        assert success
        states.append(xi[:x0.size])
    x = states[1]
    assert np.linalg.norm(x - states[0]) < 1e-7*np.linalg.norm(x) and np.abs(x[2*n:]).max() > 0.1
    eps, base = 1e-7*np.linalg.norm(x), step(x)
    b = model.step_map(np.random.default_rng(1).standard_normal(x.size), 0.1*U)
    salt = AdvDiffPreconditioner(model, 0.1*U, group)
    salt.update(x, (0, 0, 0))
    vectors = [krylov.gmres_hookstep(lambda v: (step(x + eps*v) - base)/eps - v, group.impose(model, b), 200, 1e6, rel_tol=1e-6,
                                     reuse=r)[2] for r in (None, salt)]
    assert vectors[1] < 0.8*vectors[0], vectors


def test_walls_anywhere():
    """The matrices do not depend on where z starts: walls at 0 and 1, or at -1/2 and 1/2."""
    import dedalus.public as de
    from decs.physics import BoundedQuasiStaticMagnetoConvection

    class Shifted(BoundedQuasiStaticMagnetoConvection):
        def create_domain(self):
            super().create_domain()
            self.z_basis = de.ChebyshevT(self.coords['z'], size=self.sizes[-1], bounds=(-0.5, 0.5),
                                         dealias=self.dealias)
            self.bases = (*self.bases[:-1], self.z_basis)

    P = [AdvDiffPreconditioner(kind({'Ra': 1e4, 'Pr': 1.0, 'Q': 100.0, 'init_dt': 1e-3}, sizes=(8, 12), bounds=(1.0, 1.0), bounded=True), 1.0,
                                SymmetryGroup())
         for kind in (BoundedQuasiStaticMagnetoConvection, Shifted)]
    assert np.allclose(P[0].dz, P[1].dz, atol=1e-9)
    for A, B in zip(*(p._box_differences()[-1] for p in P)):
        assert np.allclose(A.toarray(), B.toarray(), atol=1e-9)
