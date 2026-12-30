"""Cases that once gave wrong numbers, stopped with an error or never ended.
Run: python -m pytest tests"""
import os
import types
import numpy as np
import pytest

de = pytest.importorskip("dedalus.public")
import physics
from ecs_core import Continuation, ECSSolver, MultiShootECSSolver, krylov
from ecs_core.arnoldi import arnoldi
from ecs_core.output import search_values

DD = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'Ri': 1.0, 'Lambda': 2.0, 'stress-free': True}
THS = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'infinite-Pr': True}
MC = {'Ra': 2.0, 'Pr': 1.0, 'Q': 100.0, 'scale_Ra_c': True, 'stress-free': True}
SM = {**MC, 'kx': 2.0, 'ky': 0.0}


def small_model(name, params):
    sizes, bounds = ((16,), (1.0,)) if 'SingleMode' in name else ((16, 16), (1.0, 1.0))
    walls = {'bounded': True} if 'Bounded' in name or 'Wall' in name else {}
    model = getattr(physics, name)({**params, 'init_dt': 1e-3, 'ext': '.nc'}, sizes, bounds, **walls)
    model.use_CFL = False
    return model


@pytest.mark.parametrize('name, params, parameter, value', [
    ('ShearedDiffusiveConvection', DD, 'Ri', 3.0), ('ShearedDiffusiveConvection', DD, 'Lambda', 3.0),
    ('WallShearedDiffusiveConvection', DD, 'Ri', 3.0),
    ('ThermohalineShear', THS, 'Ri', 20.0), ('ThermohalineShear', THS, 'Pr', 5.0),
    ('ThermohalineShear', THS, 'Pe', 20.0), ('ThermohalineShear', THS, 'Lambda', 3.0),
    ('BoundedQuasiStaticMagnetoConvection', MC, 'Q', 1000.0),
    ('BoundedQuasiStaticMagnetoConvection_SingleMode', SM, 'Q', 1000.0),
    ('BoundedQuasiStaticMagnetoConvection_SingleMode', SM, 'kx', 4.0),
    ('BoundedQuasiStaticMagnetoConvection_SingleMode', SM, 'ky', 3.0)])
def test_changed_parameter_gives_the_model_built_with_it(name, params, parameter, value):
    """Quantities computed from the parameters (background flow, critical Ra, ...) must follow."""
    new = small_model(name, {**params, parameter: value})
    changed = small_model(name, params)
    x = 0.01*np.random.default_rng(1).standard_normal(new.size())
    x = new.flow_map(x, 0.005)                # a smooth state that fits the boundary conditions
    before = changed.flow_map(x, 0.02)        # also builds the solver that must be replaced
    changed.set_param(parameter, value)
    expected = new.flow_map(x, 0.02)
    error = np.linalg.norm(changed.flow_map(x, 0.02) - expected)
    assert error < 1e-9*np.linalg.norm(expected)
    assert np.linalg.norm(before - expected) > 1e3*error


def test_wave_speed_is_shift_over_time():
    solver = types.SimpleNamespace(Tsearch=False, Rxsearch=True, Rysearch=False, Rzsearch=True,
                                   model=types.SimpleNamespace(bounds=(0.6, 2.0)))
    values = search_values(solver, 0.2, 0.01, 0.0, 0.03)
    assert values['cx'] == pytest.approx(0.01*0.6/0.2)
    assert values['cz'] == pytest.approx(0.03*2.0/0.2)


def test_arnoldi_stops_when_the_subspace_closes():
    A = np.diag([3.0, 2.0, 1.0])
    Q, H = arnoldi(lambda v: A @ v, np.array([1.0, 0.0, 0.0]), 3)
    assert H[0, 0] == pytest.approx(3.0)


def test_gmres_stops_when_the_subspace_closes():
    b = np.array([1.0, 0.0, 0.0])             # A b = 2 b: one vector solves the system exactly
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: 2.0*v, b, 3, 10.0, kmin=2)
    assert Q[:, :k] @ w == pytest.approx(0.5*b)


def test_step_that_blows_up_is_shortened():
    """evaluate returns nan for steps longer than 1: the step must become shorter than that."""
    b = np.array([4.0, 0.0])
    out = krylov.gmres_hookstep(lambda v: np.array([1.0, 1.1])*v, b, 1, 4.0)

    def evaluate(dx):
        length = np.linalg.norm(dx)
        return (np.nan if length > 1 else 4.0 - length), None
    dx, _, radius_next, _ = krylov.trust_region_step(*out, 4.0, 4.0, evaluate, 1e-4, 100.0)
    assert 0 < np.linalg.norm(dx) <= 1


@pytest.mark.parametrize('kind', ['natural', 'arclength'])
def test_continuation_gives_up_when_newton_keeps_failing(kind, tmp_path):
    """Newton fails for mu > 1, although the guess has a tiny residual."""
    class Model:
        dist = types.SimpleNamespace(comm=types.SimpleNamespace(rank=0))
        mu = 0.9

        def set_param(self, name, value):
            self.mu = value

        def get_state(self):
            return np.array([1.0])

    class Solver:
        model, Tp, solves = Model(), 1.0, 0

        def pack_xi(self, x, *shifts):
            return x

        def unpack_xi(self, xi):
            return xi, self.Tp, 0.0, 0.0, 0.0

        def residual(self, xi):
            return np.array([1e-8])

        def solve(self, x0, **options):
            os.makedirs(self.odir, exist_ok=True)
            self.solves += 1
            assert self.solves < 300, "endless continuation"
            return np.array([1.0 + self.model.mu]), self.model.mu < 1, 1e-12, 1.0, {}

    branch = Continuation(Solver(), {'mu_name': 'Ra', 'odir': f'{tmp_path}/', 'Tp': 1.0,
                                     'continuation_type': kind})
    with pytest.raises(RuntimeError, match='stuck'):
        branch.run_continuation(0.9, 0.01, n_steps=100)


def test_box_size_change_gives_the_model_built_with_it():
    """... and drops the old solver, to free its memory."""
    model = small_model('SaltFinger', DD)
    model.flow_map(model.get_state(), 0.002)
    model.set_param('Lx', 1.2)
    assert model._ivp_cache is None
    new = physics.SaltFinger(model.params, model.sizes, (1.2, 1.0))
    x = new.flow_map(0.01*np.random.default_rng(1).standard_normal(new.size()), 0.005)
    assert model.flow_map(x, 0.02) == pytest.approx(new.flow_map(x, 0.02), abs=1e-12)
    with pytest.raises(ValueError, match='Ly'):
        model.set_param('Ly', 2.0)            # a 2-D model has no y direction


def test_vertical_sin_start_and_preview_of_the_velocity():
    model = small_model('SaltFinger', DD)
    model.set_initial_conditions('vertical_sin', scale=0.1)
    te = model.get_state().reshape(4, 16, 16)[2]
    assert te == pytest.approx(np.tile(-0.1*np.sin(2*np.pi*np.arange(16)/16), (16, 1)), abs=1e-12)
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use('Agg')
    model.preview(0)


@pytest.fixture(scope='module')
def cube():
    model = physics.SaltFinger({**DD, 'init_dt': 1e-4}, sizes=(8, 8, 8), bounds=(1.0, 1.0, 1.0))
    model.use_CFL = False
    x = np.random.default_rng(5).standard_normal(model.size())
    return model, model.flow_map(x, 2e-4)


MIRROR = physics.Symmetry(sx=-1)
TURN = physics.Symmetry(rz=1)
SWAP = physics.Symmetry(sx=-1, rz=1)          # mirror in a diagonal: exchanges x and y


@pytest.mark.parametrize('sigma, method', [
    (physics.Symmetry(), 'flow'), (physics.Symmetry(sz=-1, ax=0.5), 'flow'),
    (MIRROR, 'flow'), (TURN, 'flow'), (SWAP, 'flow'), (physics.SymmetryGroup(MIRROR), 'flow'),
    (physics.SymmetryGroup(SWAP), 'flow'), (TURN, 'shooting'), (SWAP, 'shooting'), (SWAP, 'one step')])
def test_shift_derivative_with_a_symmetry(cube, sigma, method):
    """The columns of the Jacobian for ax and ay equal finite differences of the residual. The symmetry
    acts after the shift, so it can turn the direction in which the shift moves the state."""
    model, x = cube
    solver = (MultiShootECSSolver if method == 'shooting' else ECSSolver)(model, {})
    solver.sigma = sigma
    if isinstance(sigma, physics.SymmetryGroup):
        x = sigma.impose(model, x)             # a group is used for states that have the symmetry
    if method == 'one step':
        solver.stokes_precond_dt = 1e-3
    solver._set_unknowns(False, True, True, False, 4e-4, 0.0, 0.0, 0.0)
    solver._prepare_preconditioners()
    xi = solver.pack_xi(x, solver.Tp)
    multiply = solver._jacobian(xi, solver._evaluate(xi)[1])
    h = 1e-4
    for k in (-2, -1):                         # the unknowns ax and ay
        v = np.zeros(xi.size)
        v[k] = 1.0
        # the residual is x - G and the Jacobian is that of G - x
        expected = -(solver._evaluate(xi + h*v)[0] - solver._evaluate(xi - h*v)[0])/(2*h)
        assert np.linalg.norm(multiply(v) - expected) < 1e-4*np.linalg.norm(model.x_derivative(x))
