"""Equilibria with steady_dt (ecs_core/newton.py, FluidModel.step_map): Newton on one first-order
time step instead of the flow map over Tp (Stokes preconditioning), accepted on the usual residual
over Tp, with fallback to the flow map. 32^2 SaltFinger, guess = the 128^2 example equilibrium
(examples/Lx0.6_WF) put on the coarse grid.
Run: python -m pytest tests"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ecs_core import krylov

ROOT = Path(__file__).resolve().parent.parent
PARAMS = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4, 'ext': '.nc'}
TP, TOL = 0.02, 1e-9


def test_gmres_relative_tolerance():
    rng = np.random.default_rng(0)
    n = 40
    A = np.eye(n) + 0.3*rng.standard_normal((n, n))/np.sqrt(n)
    b = rng.standard_normal(n)
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: A @ v, b, kmax=n, radius=1e6, rel_tol=1e-3)
    assert k < n
    assert krylov.linear_residual(H, beta, k) < 1e-3
    assert krylov.linear_residual(H, beta, k-1) >= 1e-3          # stopped at the first k below rel_tol
    assert np.linalg.norm(A @ (Q[:, :k] @ w) - b)/np.linalg.norm(b) < 2e-3


def make_solver(model, **params):
    from ecs_core import ECSSolver
    solver = ECSSolver(model, {'max_iter': 10, 'tol': TOL, 'trust_radius': 20.0,
                               'odir': tempfile.mkdtemp() + '/', **params})
    solver.sigma.load_from_file(str(ROOT/'examples'/'symmetry_pixz.sym'))
    return solver


@pytest.fixture(scope='module')
def model():
    pytest.importorskip("dedalus.public")
    from physics import SaltFinger
    model = SaltFinger(PARAMS, sizes=(32, 32), bounds=(0.6, 1.0))
    model.use_CFL = False
    return model


@pytest.fixture(scope='module')
def guess(model):
    from physics import SaltFinger
    from tools.change_grid import change_grid
    fine = SaltFinger(PARAMS, sizes=(128, 128), bounds=(0.6, 1.0))
    fine.load_state(str(ROOT/'examples'/'Lx0.6_WF'/'solution'))
    return change_grid(fine, model)


@pytest.fixture(scope='module')
def steady(model, guess):
    solver = make_solver(model, steady_dt=0.1)
    xi, success, res, norm, _ = solver.solve(x0=guess.copy(), Tp=TP)
    return solver, xi, success, res


def test_steady_solve_converges_on_the_residual_over_Tp(steady):
    solver, xi, success, res = steady
    assert success and res < TOL
    assert not solver._steady                                    # later calls use the flow map
    assert np.linalg.norm(solver.residual(xi)) == pytest.approx(res, rel=1e-6)
    log = open(solver.odir + 'output.log').read()
    assert 'residual over Tp' in log and 'continuing with the flow map' not in log


def test_equilibrium_is_a_fixed_point_of_step_map(model, steady):
    x = steady[1]
    for dt in (0.01, 1.0):
        assert np.linalg.norm(model.step_map(x, dt) - x) < 1e-7


def test_flow_map_unchanged_after_step_map(model, guess):
    y = model.flow_map(guess, 0.004)
    model.step_map(guess, 0.1)                                   # rebuilds the cached solver as SBDF1
    assert np.max(np.abs(model.flow_map(guess, 0.004) - y)) < 1e-12


def test_steady_dt_is_for_equilibria_only(model, guess):
    solver = make_solver(model, steady_dt=0.1)
    with pytest.raises(ValueError, match='equilibria only'):
        solver.solve(x0=guess.copy(), Tp=TP, Tsearch=True)


def test_fallback_to_flow_map_when_gmres_stalls(model, guess):
    # 2 Krylov vectors cannot reach the GMRES tolerance: the solve goes on with the flow map
    solver = make_solver(model, steady_dt=0.1, steady_krylov_dim=2, krylov_dim=8, krylov_dim_min=5,
                         max_iter=3)
    r0 = np.linalg.norm(solver.residual(np.asarray(guess)))      # residual over Tp of the guess
    xi, success, res, norm, _ = solver.solve(x0=guess.copy(), Tp=TP)
    log = open(solver.odir + 'output.log').read()
    assert log.count('continuing with the flow map') == 1
    assert not solver._steady
    assert res == pytest.approx(np.linalg.norm(solver.residual(xi)), rel=1e-6)   # the residual over Tp
    assert res < 0.1*r0
