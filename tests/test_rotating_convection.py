"""Tests of rotating convection in a shell and in a ball (decs/physics/rotating_convection.py) against exact
solutions. docs/rotating_convection.md holds the comparison with the published benchmarks.
Run: python -m pytest tests/test_rotating_convection.py"""
import numpy as np
import pytest
from decs.physics import ShellConvection, BallConvection

SIZES = (8, 4, 12)
MODELS = {'shell': (ShellConvection, {'E': 1e-2, 'Ra': 20., 'Pr': 2.}), 'ball': (BallConvection, {'E': 1e-2, 'Ra': 20., 'Pr': 2.})}


def make(name, sizes=SIZES, dt=1e-3, **changes):
    cls, params = MODELS[name]
    model = cls({**params, 'init_dt': dt, **changes}, sizes)
    (_, phi), (_, theta), (_, r) = model.grid_axes()
    return model, phi, theta, r + 0*phi + 0*theta


def join(*fields):
    return np.concatenate([np.ravel(f) for f in fields])


@pytest.mark.parametrize('name', MODELS)
def test_rest_is_a_solution(name):
    model, *_ = make(name)
    assert np.abs(model.flow_map(np.zeros(model.size()), 0.01)).max() < 1e-14


@pytest.mark.parametrize('name', MODELS)
def test_temperature_wave_decays(name):
    """Without buoyancy (Ra = 0), te = sin(k (r - r_i))/r keeps its shape and decays with the rate k^2/Pr."""
    model, phi, theta, r = make(name, Ra=0.)
    k, r_i = np.pi, model.r_i if name == 'shell' else 0
    x = join(0*r, 0*r, 0*r, np.sin(k*(r - r_i))/r)
    assert np.allclose(model.flow_map(x, 0.05), x*np.exp(-k**2/2*0.05), atol=1e-5)


def test_ball_can_turn_freely():
    """The wall of the ball has no friction, so a slow rotation about the axis goes on for ever."""
    model, phi, theta, r = make('ball', Ra=0.)
    x = join(0.1*r*np.sin(theta), 0*r, 0*r, 0*r)
    assert np.abs(model.flow_map(x, 0.1) - x).max() < 1e-10
    model.set_state(x)
    assert model.get_flow_properties()['Ekin'] == pytest.approx(0.5*0.1**2*8*np.pi/15)


def test_coriolis_force_turns_a_rotation_about_another_axis():
    """A slow rotation about the x axis is turned about the z axis by the Coriolis force, clockwise, with the
    angular velocity 1/(2E): the vector of the rotation obeys dw/dt = -(ez x w)/(2E)."""
    model, phi, theta, r = make('ball', Ra=0., dt=1e-4, E=0.05)
    rotation = lambda a: join(-r*np.cos(theta)*np.cos(phi - a), -r*np.sin(phi - a), 0*r, 0*r)     # w = (cos a, sin a, 0)
    T, eps = 0.02, 1e-6
    assert np.allclose(model.flow_map(eps*rotation(0), T), eps*rotation(-T/(2*0.05)), atol=1e-4*eps)


@pytest.mark.parametrize('name', MODELS)
def test_boundary_conditions(name):
    model, *_ = make(name)
    x = model.flow_map(1e-2*np.random.default_rng(1).standard_normal(model.size()), 0.02)
    model.set_state(x)
    walls = (model.r_i, model.r_o) if name == 'shell' else (1,)
    for r in walls:
        u = model.u(r=r).evaluate()['g']
        assert np.abs(u if name == 'shell' else u[2]).max() < 1e-12
        assert np.abs(model.te(r=r).evaluate()['g']).max() < 1e-12
