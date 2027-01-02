"""Tests of the pipe-flow model (decs/physics/pipe_flow.py) against exact and published results.
Run: python -m pytest tests/test_pipe_flow.py"""
import numpy as np
import pytest
from decs.physics import PipeFlow
from decs import ECSSolver
from decs.ecs_core.stability import _stability_arnoldi


def pipe(sizes=(4, 4, 24), Re=100., dt=0.02):
    return PipeFlow({'Re': Re, 'init_dt': dt}, sizes, (2*np.pi, 2*np.pi, 1))


def test_laminar_flow_is_a_solution():
    model = pipe()
    x = model.flow_map(np.zeros(model.size()), 1.0)
    assert np.abs(x).max() < 1e-12
    model.set_state(x)
    values = model.get_flow_properties()
    assert values['E'] == pytest.approx(1) and values['D'] == pytest.approx(1)


def test_flow_rate_stays_constant_and_wall_is_at_rest():
    model = pipe((8, 8, 16))
    x = model.flow_map(1e-2*np.random.default_rng(0).standard_normal(model.size()), 2.0)      # long enough for the noise to become smooth
    model.set_state(x)
    assert abs(model._volume_average(model.u@model.ez)) < 1e-12
    u = model.u(r=1).evaluate()['g']
    assert np.abs(u).max() < 1e-7*np.abs(x).max()


def test_dissipation_balances_the_energy():
    """Half the time derivative of <|u + W|^2> is (push of the pressure)*(mean speed) minus the dissipation.
    For the decaying flow along the pipe without waves, both are known from the wall friction."""
    model = pipe()
    (_, z), (_, phi), (_, r) = model.grid_axes()
    zero = 0*z + 0*phi + 0*r
    x = np.concatenate([(0.1*(1 - r**2)*(1 - 3*r**2) + zero).ravel(), zero.ravel(), zero.ravel()])
    model.set_state(x)
    # u = 0.1 (1 - 4 r^2 + 3 r^4):  <(W + u)^2> and <(W' + u')^2> by hand
    nodes, weights = np.polynomial.legendre.leggauss(12)
    s, w = (nodes + 1)/2, weights/2
    average = lambda f: np.sum(w*2*s*f)
    speed, slope = 1 - s**2 + 0.1*(1 - 4*s**2 + 3*s**4), -2*s + 0.1*(-8*s + 12*s**3)
    values = model.get_flow_properties()
    assert values['E'] == pytest.approx(3*average(speed**2))
    assert values['D'] == pytest.approx(average(slope**2)/2)


def test_growth_rates_match_meseguer_and_trefethen():
    """Linearized pipe flow to Reynolds number 10^7, J. Comput. Phys. 186 (2003), table 1: Re = 100, one wave
    around the pipe, axial wavenumber 0 and 1."""
    model = pipe()
    solver = ECSSolver(model, {'Tp': 5.0, 'Neigen': 40})
    growth = np.asarray(_stability_arnoldi(solver, solver.pack_xi(np.zeros(model.size()), 5.0))[0])
    for published in (-0.1468197064, -0.1471366653 + 0.5725629712j):
        assert np.abs(growth - published).min() < 1e-5
