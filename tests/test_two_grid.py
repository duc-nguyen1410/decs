"""stability_method='two-grid' (decs/ecs_core/two_grid.py): the coarse-grid preconditioned iteration finds the
leading eigenvalues of the same fine-grid operator as Arnoldi, for the return map of every solution
type: equilibrium, traveling wave (shift) and relative periodic orbit (shift and d/dt removed).
Run: python -m pytest tests"""
import gc
import weakref
import numpy as np
import pytest

pytest.importorskip("dedalus.public")
from decs.physics import ThermohalineShear
from decs import ECSSolver
from decs.ecs_core.stability import _stability_arnoldi, neutral_basis
from decs.ecs_core.two_grid import _Basis, coarse_grid, stability_two_grid

SHEAR = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'init_dt': 1e-2, 'ext': '.nc'}
TYPES = {'EQ': {}, 'TW': dict(Rxsearch=True, ax=0.05),
         'RPO': dict(Tsearch=True, Rxsearch=True, ax=0.05)}


@pytest.fixture(scope='module')
def shear():
    """32x16 model and a smooth state of finite amplitude (stability only needs the base x)."""
    model = ThermohalineShear(SHEAR, sizes=(32, 16), bounds=(2*np.pi, 1.0))
    x = 0.5*np.random.default_rng(0).standard_normal(model.size())
    x = model.flow_map(x, 1.0)
    model.init_dt = 2e-2                       # the smooth state allows a larger step than the noise
    return model, x


def solver_at(model, x, odir, Tp, search, **params):
    solver = ECSSolver(model, {'projectNeutralDrift': True, 'odir': str(odir) + '/', 'save_log': False,
                               'arnoldi_nconv': 2, **params})
    solver.Tp, solver.ax, solver.ay, solver.az = Tp, search.get('ax', 0.0), 0.0, 0.0
    solver.Tsearch, solver.Rxsearch = search.get('Tsearch', False), search.get('Rxsearch', False)
    solver.Rysearch = solver.Rzsearch = False
    return solver, solver.pack_xi(x, Tp, ax=solver.ax)


@pytest.mark.parametrize('name', TYPES)
def test_same_leading_modes_as_arnoldi(shear, tmp_path, name):
    model, x = shear
    np.random.seed(0)
    solver, xi = solver_at(model, x, tmp_path, 1.0, TYPES[name], Neigen=80, arnoldi_tol=1e-7)
    reference = _stability_arnoldi(solver, xi)[0][:2]
    solver, xi = solver_at(model, x, tmp_path, 1.0, TYPES[name], Neigen=40, arnoldi_tol=1e-5, coarse_sizes=(24, 12), coarse_krylov=60)
    lam, mu, vectors, res = stability_two_grid(solver, xi)
    assert np.all(res[:2]/np.abs(mu[:2]) < 1e-5)
    np.testing.assert_allclose(np.sort_complex(lam[:2]), np.sort_complex(reference), atol=1e-4)
    # the returned vector is an eigenvector of the fine-grid return map
    u = vectors([0])[:, 0]
    phi = solver.return_map(x, 1.0, solver.ax)
    Du = sum(c*solver.return_map_derivative(x, part, phi, 1.0, solver.ax) for c, part in ((1, u.real), (1j, u.imag)))
    r = Du - mu[0]*u
    for b in neutral_basis(solver, x):
        r = r - b*np.vdot(b, r)
    assert np.linalg.norm(r) < 1e-4*np.linalg.norm(u)


def maps(folder):
    """Fine and coarse flow maps of an analysis."""
    return [int(v) for v in (folder/'stability'/'coarse_history.csv').read_text().split()[-1].split(',')[:2]]


def test_next_point_uses_the_coarse_basis_of_the_previous_one(shear, tmp_path):
    model, x = shear
    np.random.seed(0)
    options = dict(Neigen=40, arnoldi_tol=1e-5, coarse_sizes=(24, 12), coarse_krylov=60)
    solver, xi = solver_at(model, x, tmp_path, 1.0, {}, arnoldi_warm_start=True, **options)
    vectors = stability_two_grid(solver, xi)[2]
    coarse_maps = maps(tmp_path)[1]
    solver.stability_guess = list(vectors([2, 3]).T)             # as if two other modes had been the leading ones
    xi = solver.pack_xi(1.01*x, 1.0)                             # the next point
    lam, mu, _, res = stability_two_grid(solver, xi)
    assert maps(tmp_path)[1] < 0.6*coarse_maps
    assert np.all(res[:2]/np.abs(mu[:2]) < 1e-5)
    cold, _ = solver_at(model, x, tmp_path, 1.0, {}, **options)
    reference = stability_two_grid(cold, xi)[0][:2]
    np.testing.assert_allclose(np.sort_complex(lam[:2]), np.sort_complex(reference), atol=1e-4)


def test_kept_basis_does_not_hold_the_memory_of_newton(shear, tmp_path):
    """The factorisation and vectors of a Newton solve (more than 10 GB at 128x64x48) must be freed before the next one."""
    model, x = shear
    solver, xi = solver_at(model, x, tmp_path, 1.0, {}, arnoldi_warm_start=True, arnoldi_nconv=1, Neigen=10,
                           arnoldi_tol=0.5, coarse_sizes=(24, 12), coarse_krylov=20)
    solver._advdiff = type('Store', (), {})()
    store = weakref.ref(solver._advdiff)
    stability_two_grid(solver, xi)
    assert solver._coarse_basis is not None
    solver._advdiff = None                                          # as at the start of the next solve
    gc.collect()
    assert store() is None


def test_reduced_basis_keeps_the_leading_modes():
    A = np.random.default_rng(1).standard_normal((30, 30))

    class Level:
        project = staticmethod(lambda v: v)
        apply = staticmethod(lambda v: A @ v)
    basis = _Basis(Level, 30, 30, None)
    for e in np.eye(30):
        basis.add(e)
    basis.reduce(11)
    k = basis.m
    V, W = basis.V[:, :k], basis.W[:, :k]
    assert k in (11, 12)                                         # a complex pair is not cut
    np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(W, A @ V, atol=1e-12)
    np.testing.assert_allclose(basis.G[:k, :k], V.T @ W, atol=1e-12)
    leading = np.sort(np.abs(np.linalg.eigvals(A)))[-k:]
    np.testing.assert_allclose(np.sort(np.abs(np.linalg.eigvals(basis.G[:k, :k]))), leading, rtol=1e-10)


def test_default_coarse_grid_halves_all_but_short_directions():
    assert coarse_grid((384, 64), 1/2) == (192, 32)
    assert coarse_grid((128, 16, 48), 1/2) == (64, 16, 24)
    assert coarse_grid((384, 64), 1/3) == (128, 22)
    assert coarse_grid((384, 64), (128, 32)) == (128, 32)


def test_grid_must_be_coarser(shear, tmp_path):
    model, x = shear
    for sizes in ((64, 16), (24,)):
        solver, xi = solver_at(model, x, tmp_path, 1.0, {}, coarse_sizes=sizes)
        with pytest.raises(ValueError, match='coarse_sizes'):
            stability_two_grid(solver, xi)
