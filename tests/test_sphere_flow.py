"""Tests of the flow on a sphere (decs/physics/sphere_flow.py) against exact and published results.
Run: python -m pytest tests/test_sphere_flow.py"""
import numpy as np
import pytest
from scipy.special import lpmv
from decs.physics import SphereFlow, Symmetry
from decs import ECSSolver
from decs.ecs_core.stability import _stability_arnoldi


def single_harmonic(model, l, m):
    """The flow with the stream function P_l^m(mu) cos(m phi), as a state vector."""
    (_, phi), (_, theta) = model.grid_axes()
    mu, s = np.cos(theta), np.sin(theta)
    P = lpmv(m, l, mu)
    dP = (l*mu*P - (l + m)*lpmv(m, l - 1, mu))/(mu**2 - 1)       # derivative with respect to mu
    # stream function P(mu) cos(m phi): u_phi = -s dpsi/dmu, wind to the north dpsi/dphi/s
    return 0.1*np.concatenate([(-s*dP*np.cos(m*phi)).ravel(), (m*P/s*np.sin(m*phi)).ravel()])


def test_zonal_flow_is_a_solution():
    model = SphereFlow({'Re': 20., 'Omega': 1., 'init_dt': 0.02}, (32, 16))
    x = model.flow_map(np.zeros(model.size()), 1.0)
    assert np.abs(x).max() < 1e-12
    model.set_state(x)
    values = model.get_flow_properties()
    assert values['vorticity2'] == pytest.approx(1)      # the scaling of Sasaki et al. (2015)
    assert values['E'] == pytest.approx(1/24)            # <|u|^2> = <vorticity^2>/(l(l+1)) with l = 3


@pytest.mark.parametrize('l, m', [(2, 1), (4, 3)])
def test_rossby_haurwitz_wave(l, m):
    """A single spherical harmonic is an exact solution of the full equations. On a sphere at rest it moves with
    the angular velocity -2 Omega/(l(l+1)) and decays with the rate (l(l+1) - 2)/Re. With jets = 1 the zonal
    flow is a rigid rotation. It carries the wave along and adds to Omega."""
    Re, Omega, T, L = 50., 2., 0.5, l*(l + 1)
    model = SphereFlow({'Re': Re, 'Omega': Omega, 'jets': 1, 'init_dt': 0.0025}, (32, 16))
    x = single_harmonic(model, l, m)
    rotation = float(np.ravel(model.zonal_flow(np.pi/2))[0])     # angular velocity of the zonal flow
    speed = rotation - 2*(Omega + rotation)/L
    turned = model.apply_symmetry(x, Symmetry(ax=-speed*T/(2*np.pi)))     # u(phi + ax): ax < 0 is a turn to the east
    assert np.linalg.norm(model.flow_map(x, T) - turned*np.exp(-(L - 2)/Re*T)) < 2e-4*np.linalg.norm(x)


def test_critical_reynolds_number_of_three_jets():
    """Sasaki, Takehiro & Yamada (2015): the three-jet flow becomes unstable at Re = 26.13 without rotation."""
    model = SphereFlow({'Re': 26., 'Omega': 0., 'init_dt': 0.02}, (32, 16))
    solver, x = ECSSolver(model, {'Tp': 5.0, 'Neigen': 24}), np.zeros(model.size())
    growth = []
    for Re in (26.0, 26.3):
        model.set_param('Re', Re)
        rates = np.asarray(_stability_arnoldi(solver, solver.pack_xi(x, 5.0))[0])
        growth.append(rates[np.abs(rates.imag) > 0.1].real.max())
    assert growth[0] < 0 < growth[1]
    assert 26.0 - 0.3*growth[0]/(growth[1] - growth[0]) == pytest.approx(26.13, abs=0.02)


def test_step_without_the_right_hand_side():
    """step_map(right_side=False) is (M + dt L)^-1 M x. The terms with the zonal flow are linear in u, but they
    are on the right-hand side, so they must not act. A single harmonic is then only divided by a number."""
    l, m, dt, Re = 4, 3, 2.0, 40.
    model = SphereFlow({'Re': Re, 'init_dt': 0.02}, (32, 16))
    x = single_harmonic(model, l, m)
    expected = x/(1 + dt*(l*(l + 1) - 2)/Re)
    before = model.step_map(x, dt)
    assert np.allclose(model.step_map(x, dt, right_side=False), expected, atol=1e-12)
    assert np.array_equal(model.step_map(x, dt), before)      # the next normal step is normal again
    assert not np.allclose(before, expected, atol=1e-3)
