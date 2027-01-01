"""Plane Couette flow (decs/physics/plane_couette.py): exact solutions, energy balance and symmetries.
Run: python -m pytest tests"""
import numpy as np
import pytest

pytest.importorskip("dedalus.public")
from mpi4py import MPI
from decs.physics import PlaneCouette, Symmetry
from decs.physics.base import _ReusedCommunicators


@pytest.fixture(scope='module')
def model():
    return PlaneCouette({'Re': 50.0, 'init_dt': 0.01}, sizes=(8, 8, 17), bounds=(5.0, 2.5, 2.0))


def grids(model):
    return np.meshgrid(*[np.ravel(g) for g in model.dist.local_grids(*model.bases)], indexing='ij')


def test_needs_the_right_box():
    with pytest.raises(ValueError):
        PlaneCouette({'Re': 50.0}, sizes=(8, 8, 9), bounds=(5.0, 2.5, 1.0))


def test_laminar_flow(model):
    model.set_state(np.zeros(model.size()))
    assert model.get_flow_properties() == pytest.approx({'norm': 0, 'E': 1/6, 'D': 1, 'I': 1}, abs=1e-12)


def test_viscous_decay(model):
    """Flow along the walls that depends on z only, like sin(pi z), decays with the rate pi^2/Re."""
    x, y, z = grids(model)
    u0 = np.stack([0.02*np.sin(np.pi*z), 0.03*np.sin(np.pi*z), 0*z]).ravel()
    u1 = model.flow_map(u0, 1.0)
    assert np.allclose(u1, np.exp(-np.pi**2/50)*u0, atol=1e-7)


@pytest.fixture(scope='module')
def flow(model):
    """A smooth 3-D flow without divergence that obeys the boundary conditions."""
    x, y, z = grids(model)
    a, b = 2*np.pi/5.0*x, 2*np.pi/2.5*y
    wall = 1 - z**2
    start = [0.3*wall*np.cos(b), 0.2*wall*np.sin(a + 1), 0.1*wall**2*np.cos(a + b)]
    return model.flow_map(np.stack(start).ravel(), 2.0)     # the first step removes the divergence


def test_energy_balance(model, flow):
    """dE/dt = (I - D)/Re, with the definitions of get_flow_properties."""
    model.set_state(flow)
    before = model.get_flow_properties()
    dt = 1e-3
    model.init_dt = dt
    model.set_state(model.flow_map(flow, dt))
    after = model.get_flow_properties()
    model.init_dt = 0.01
    rate = (after['E'] - before['E'])/dt
    middle = 0.5*(before['I'] - before['D'] + after['I'] - after['D'])/50
    assert abs(rate) > 1e-3
    assert rate == pytest.approx(middle, rel=1e-4)


@pytest.mark.parametrize('sigma', [Symmetry(sy=-1, ax=0.5), Symmetry(sx=-1, sz=-1, ax=0.5, ay=0.5),
                                   Symmetry(sx=-1, sy=-1, sz=-1, ay=0.5), Symmetry(ax=0.5, ay=0.5)])
def test_symmetries_of_the_flow(model, flow, sigma):
    """s1, s2, s3 and tau_xz of Gibson et al. (2009): the flow of the turned state is the turned flow."""
    turned_first = model.flow_map(model.apply_symmetry(flow, sigma), 0.5)
    turned_last = model.apply_symmetry(model.flow_map(flow, 0.5), sigma)
    assert np.linalg.norm(turned_first - turned_last) < 1e-10*np.linalg.norm(flow)


def test_communicators_are_reused(model):
    """MPI has room for about 2000 communicators, so building the equations again must not make new ones."""
    assert isinstance(model.dist.comm_cart, _ReusedCommunicators)
    model.set_param('Lx', 5.0)          # a new grid and a new process grid
    assert isinstance(model.dist.comm_cart, _ReusedCommunicators)
    grid = _ReusedCommunicators(MPI.COMM_WORLD.Create_cart([1, 1]))
    assert grid.Sub([1, 0]) is grid.Sub(np.array([1, 0]))
    assert grid.Sub([0, 1]) is not grid.Sub([1, 0])
