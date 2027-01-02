"""Equilibria and travelling waves with stokes_precond_dt (decs/ecs_core/newton.py, FluidModel.step_map): Newton
on one first-order time step instead of the flow map over Tp (Stokes preconditioning), accepted on
the usual residual over Tp, with fallback to the flow map. 32^2 SaltFinger, guess = the 128^2
examples Lx0.6_WF (equilibrium) and Lx0.6_TM1 (wave travelling in z) put on the coarse grid.
Run: python -m pytest tests"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

from decs.ecs_core import krylov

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
    from decs import ECSSolver
    solver = ECSSolver(model, {'max_iter': 10, 'tol': TOL, 'trust_radius': 20.0,
                               'odir': tempfile.mkdtemp() + '/', **params})
    solver.sigma.load_from_file(str(ROOT/'examples'/'symmetry_pixz.sym'))
    return solver


@pytest.fixture(scope='module')
def model():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    model = SaltFinger(PARAMS, sizes=(32, 32), bounds=(0.6, 1.0))
    model.use_CFL = False
    return model


@pytest.fixture(scope='module')
def guess(model):
    from decs.physics import SaltFinger
    from decs.tools.change_grid import change_grid
    fine = SaltFinger(PARAMS, sizes=(128, 128), bounds=(0.6, 1.0))
    fine.load_state(str(ROOT/'examples'/'Lx0.6_WF'/'solution'))
    return change_grid(fine, model)


@pytest.fixture(scope='module')
def steady(model, guess):
    solver = make_solver(model, stokes_precond_dt=0.1)
    xi, success, res, norm, _ = solver.solve(x0=guess.copy(), Tp=TP)
    return solver, xi, success, res


def test_steady_solve_converges_on_the_residual_over_Tp(steady):
    solver, xi, success, res = steady
    assert success and res < TOL
    assert not solver._stokes                                    # later calls use the flow map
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


def test_skipped_stability_gives_a_warning(model, guess, caplog):
    solver = make_solver(model)
    solver.stability(solver.pack_xi(guess, TP))                  # not converged
    assert 'Stability skipped' in caplog.text
    assert not (Path(solver.odir)/'stability').exists()


def test_stokes_precond_dt_needs_a_fixed_period(model, guess):
    solver = make_solver(model, stokes_precond_dt=0.1)
    with pytest.raises(ValueError, match='searched period'):
        solver.solve(x0=guess.copy(), Tp=TP, Tsearch=True)


def test_fallback_to_flow_map_when_gmres_stalls(model, guess):
    # 2 Krylov vectors cannot reach the GMRES tolerance: the solve goes on with the flow map
    solver = make_solver(model, stokes_precond_dt=0.1, stokes_krylov_dim=2, krylov_dim=8, krylov_dim_min=5,
                         max_iter=3)
    r0 = np.linalg.norm(solver.residual(np.asarray(guess)))      # residual over Tp of the guess
    xi, success, res, norm, _ = solver.solve(x0=guess.copy(), Tp=TP)
    log = open(solver.odir + 'output.log').read()
    assert log.count('continuing with the flow map') == 1
    assert not solver._stokes
    assert res == pytest.approx(np.linalg.norm(solver.residual(xi)), rel=1e-6)   # the residual over Tp
    assert res < 0.1*r0


# ---------------------------------------------------------------- travelling wave
WAVE = {'Ra': 100000.0, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-3, 'ext': '.nc'}
TP_WAVE, AZ = 0.2, -0.2447                                       # examples/Lx0.6_TM1


def wave_solver(stokes_precond_dt, x0, az, **params):
    from decs import ECSSolver
    from decs.physics import SaltFinger
    model = SaltFinger(WAVE, sizes=(32, 32), bounds=(0.6, 1.0))
    solver = ECSSolver(model, {'max_iter': 12, 'tol': 1e-8, 'trust_radius': 20.0, 'stokes_precond_dt': stokes_precond_dt,
                               'odir': tempfile.mkdtemp() + '/', **params})
    solver.sigma.load_from_file(str(ROOT/'examples'/'Lx0.6_TM1'/'symmetry_pix.sym'))
    model.save_time_dependent_solution = lambda *args, **kwargs: None    # slow, not tested here
    return solver, solver.solve(x0=solver.sigma.impose(model, x0), Tp=TP_WAVE, Rzsearch=True, az=az)


@pytest.fixture(scope='module')
def wave():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    from decs.tools.change_grid import change_grid
    fine = SaltFinger(WAVE, sizes=(128, 128), bounds=(0.6, 1.0))
    fine.load_state(str(ROOT/'examples'/'Lx0.6_TM1'/'solution'))
    x0 = change_grid(fine, SaltFinger(WAVE, sizes=(32, 32), bounds=(0.6, 1.0)))
    return x0, *wave_solver(1.0, x0, AZ)


def test_wave_is_accepted_when_the_flow_map_differs_by_its_time_error(wave):
    x0, solver, (xi, success, res, norm, _) = wave
    assert success and res < 1e-8
    log = open(solver.odir + 'output.log').read()
    assert 'wave accepted' in log and 'continuing with the flow map' not in log
    r = []
    for dt in (2e-3, 1e-3, 5e-4):                                # second order in the time step
        solver.model.init_dt = dt
        r.append(np.linalg.norm(solver.residual(xi)))
    solver.model.init_dt = 2e-3
    assert r[0]/r[1] == pytest.approx(4, rel=0.2) and r[1]/r[2] == pytest.approx(4, rel=0.2)


def test_stability_is_computed_for_an_accepted_wave(wave):
    xi = wave[2][0]                                              # converged: accepted before the first step
    solver, (xi, success, *_) = wave_solver(1.0, xi[:-1], xi[-1], computeStability=True, Neigen=5)
    assert success and np.linalg.norm(solver.residual(xi)) > 1e-6    # above the limit of the stability step
    assert (Path(solver.odir)/'stability'/'growthrate.mtx').exists()


def test_wave_does_not_depend_on_the_step_or_the_speed_guess(wave):
    x0, solver, (xi, *_) = wave
    other, (xi2, success, *_) = wave_solver(0.1, x0, 0.0)
    assert success
    assert xi2[-1] == pytest.approx(xi[-1], abs=1e-7)
    assert np.linalg.norm(xi2[:-1]) == pytest.approx(np.linalg.norm(xi[:-1]), rel=1e-7)


def test_earlier_option_names(model):
    from decs import ECSSolver
    solver = ECSSolver(model, {'steady_dt': 0.1, 'steady_krylov_dim': 30, 'salt_solve': True, 'krylov_reuse': 40})
    assert (solver.stokes_precond_dt, solver.stokes_krylov_dim, solver.advdiff_precond, solver.krylov_recycle) == (0.1, 30, True, 40)
    solver.steady_dt = None
    assert solver.stokes_precond_dt is None and solver.krylov_reuse == 40


def test_recycling_helps_along_a_branch(model, steady, monkeypatch):
    """Fewer steps with krylov_recycle, and fewer again if the vectors stay for the next point, as in a
    continuation. The solution is the same."""
    calls, step_map = [0], model.step_map

    def counted(*args, **kwargs):
        calls[0] += 1
        return step_map(*args, **kwargs)
    monkeypatch.setattr(model, 'step_map', counted)
    counts, states = [], []
    for pairs, keep in ((0, False), (100, False), (100, True)):
        solver = make_solver(model, stokes_precond_dt=0.1, krylov_recycle=pairs, gmres_rel_tol=1e-3, tol=1e-6)
        solver.keep_recycled = keep
        x = steady[1][:model.size()]
        for Ra in (1.01e5, 1.02e5):
            model.set_param('Ra', Ra)
            calls[0] = 0
            x, success, *_ = solver.solve(x, Tp=TP)
            assert success
        counts.append(calls[0])
        states.append(x)
    model.set_param('Ra', PARAMS['Ra'])
    assert counts[2] < counts[1] < counts[0], counts
    for x in states[1:]:
        assert np.linalg.norm(x - states[0]) < 1e-5*np.linalg.norm(states[0])


def test_when_recycled_vectors_are_kept(model):
    """Only in a continuation, and only while the vectors have the right length."""
    from decs import Continuation
    solver = make_solver(model, krylov_recycle=10)

    def stores():
        solver._prepare_preconditioners()
        return solver._recycle, solver._step_recycle
    assert stores()[0] is not stores()[0]
    Continuation(solver, {'mu_name': 'Ra', 'odir': solver.odir})
    first = stores()
    assert first[0] is not first[1]
    assert all(a is b for a, b in zip(first, stores()))
    solver.Rxsearch = 1                          # one unknown more
    assert stores()[0] is not first[0]
