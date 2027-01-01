"""Tests of TaylorCouette, the first model in a curved domain, against exact and published solutions.

    exact decay      a flow along the circles decays as in the formula with Bessel functions
    turning circles  if both circles turn together, the flow is that between circles at rest, only turned
    turns, mirrors   turning or mirroring the start turns or mirrors the end
    files, grids     save and load, another grid, several processes
    solver           Newton finds the laminar flow; Arnoldi finds the exact decay rates
"""
import numpy as np
import pytest
import scipy.io
from scipy.optimize import brentq
from scipy.special import j1, y1

from decs import ECSSolver
from decs.ecs_core.stability import _stability_arnoldi
from decs.physics import Symmetry, TaylorCouette
from decs.tools.change_grid import change_grid

ETA = 0.5                    # the circles are r = 1 and r = 2
SIZES = (16, 16)


def build(Re_i=0.0, Re_o=0.0, sizes=SIZES, bounds=(2*np.pi, 1.0), **options):
    return TaylorCouette({'Re_i': Re_i, 'Re_o': Re_o, 'eta': ETA, 'init_dt': 1e-3, **options}, sizes, bounds)


def smooth_state(model, size=5.0):
    """A flow without divergence that is zero at both circles: the curl of psi(phi, r)."""
    (_, phi), (_, r) = model.grid_axes()
    wall, slope = ((r - 1)*(2 - r))**2, 2*(r - 1)*(2 - r)*(3 - 2*r)
    angle = 1 + np.cos(phi) + 0.7*np.sin(2*phi) - 0.4*np.cos(3*phi + 1)
    d_angle = -np.sin(phi) + 1.4*np.cos(2*phi) + 1.2*np.sin(3*phi + 1)
    u_phi, u_r = -slope*angle, wall*d_angle/r
    return size*np.concatenate([u_phi.ravel(), u_r.ravel()])


def exact_modes(n):
    """The first n decay rates k^2 of flows along the circles: u_phi ~ J1(k r) Y1(k) - Y1(k r) J1(k)."""
    f = lambda k: j1(2*k)*y1(k) - y1(2*k)*j1(k)
    k = np.linspace(1, 20, 400)
    roots = [brentq(f, a, b) for a, b in zip(k, k[1:]) if f(a)*f(b) < 0]
    return np.array(roots[:n])


def test_grid_and_state():
    model = build()
    assert model.is_curved and model.get_grid_shape() == SIZES
    assert model.get_grid_shape(dealias=True) == (24, 24)
    x = smooth_state(model)
    model.set_state(x)
    np.testing.assert_allclose(model.get_state(), x, atol=1e-12)


def test_l2norm_is_the_true_average():
    """The mean of r^2 over the area between r = 1 and r = 2 is 5/2."""
    model = build()
    (_, phi), (_, r) = model.grid_axes()
    x = np.concatenate([(r + 0*phi).ravel(), np.zeros(np.prod(SIZES))])
    assert model.l2norm(x) == pytest.approx(np.sqrt(2.5), rel=1e-12)


def test_laminar_flow_meets_the_circles():
    model = build(Re_i=100.0, Re_o=-30.0)
    assert model.laminar_flow(model.r_i) == pytest.approx(100)
    assert model.laminar_flow(model.r_o) == pytest.approx(-30)


def test_exact_decay():
    model = build()
    (_, phi), (_, r) = model.grid_axes()
    k = exact_modes(1)[0]
    u_phi = j1(k*r)*y1(k) - y1(k*r)*j1(k) + 0*phi
    x = np.concatenate([u_phi.ravel(), 0*u_phi.ravel()])
    T = 0.1
    np.testing.assert_allclose(model.flow_map(x, T), np.exp(-k**2*T)*x, atol=1e-5*np.abs(x).max())


def test_circles_that_turn_together():
    """With V = Omega r the flow is that between circles at rest, turned by Omega T. Only the time steps
    make a difference, so a step of half the size makes it four times smaller."""
    Omega, T = 20.0, 0.05
    errors = []
    for dt in (1e-3, 5e-4):
        at_rest, turning = build(init_dt=dt), build(Re_i=Omega, Re_o=2*Omega, init_dt=dt)
        x = smooth_state(at_rest)
        end = at_rest.flow_map(x, T)
        turned = at_rest.apply_symmetry(end, Symmetry(ax=-Omega*T/(2*np.pi)))
        errors.append(np.linalg.norm(turning.flow_map(x, T) - turned)/np.linalg.norm(end))
    assert np.linalg.norm(end - turned) > 0.5*np.linalg.norm(end)      # the turn matters
    assert errors[0] < 1e-3 and errors[0]/errors[1] == pytest.approx(4, rel=0.15)


def test_turns_and_mirrors():
    model = build(Re_i=50.0, Re_o=-20.0)
    x = smooth_state(model)
    end = model.flow_map(x, 0.02)
    turn = Symmetry(ax=0.137)
    np.testing.assert_allclose(model.flow_map(model.apply_symmetry(x, turn), 0.02),
                               model.apply_symmetry(end, turn), atol=1e-10)
    # in a mirror the circles turn the other way
    mirror, other = Symmetry(sx=-1), build(Re_i=-50.0, Re_o=20.0)
    np.testing.assert_allclose(other.flow_map(model.apply_symmetry(x, mirror), 0.02),
                               model.apply_symmetry(end, mirror), atol=1e-10)
    with pytest.raises(ValueError):
        model.apply_symmetry(x, Symmetry(sz=-1))


def test_derivative_along_the_angle():
    """x_derivative is the change of the state in a small turn."""
    model = build()
    x, a = smooth_state(model), 1e-5
    change = (model.apply_symmetry(x, Symmetry(ax=a)) - model.apply_symmetry(x, Symmetry(ax=-a)))/(4*np.pi*a)
    np.testing.assert_allclose(model.x_derivative(x), change, atol=1e-6)


@pytest.mark.parametrize('ext', ['.nc', '.h5'])
def test_save_and_load(tmp_path, ext):
    model = build(ext=ext)
    x = smooth_state(model)
    model.save_state(str(tmp_path/'state'), x)
    model.set_state(0*x)
    model.load_state(str(tmp_path/'state'))
    np.testing.assert_allclose(model.get_state(), x, atol=1e-12)


def test_change_grid():
    coarse, fine = build(), build(sizes=(24, 20))
    x = smooth_state(coarse)
    coarse.set_state(x)
    x_fine = change_grid(coarse, fine)
    np.testing.assert_allclose(x_fine, smooth_state(fine), atol=1e-10)
    np.testing.assert_allclose(change_grid(fine, coarse), x, atol=1e-10)


@pytest.mark.parametrize('options', [{}, {'stokes_precond_dt': 1.0}])
def test_newton_finds_the_laminar_flow(tmp_path, options):
    model = build(Re_i=60.0, init_dt=2e-3)
    solver = ECSSolver(model, {'max_iter': 8, 'tol': 1e-9, 'krylov_dim': 40, 'trust_radius': 1000.0,
                               'odir': f'{tmp_path}/', **options})
    x, success, *_ = solver.solve(x0=smooth_state(model), Tp=0.1)
    assert success and np.abs(x).max() < 1e-7


def test_time_step_from_the_velocity():
    """The laminar flow counts too. Along the circles Dedalus takes the length of the shortest wave
    instead of the grid spacing: r/m for the largest wavenumber m = N/2 - 1."""
    for N in (16, 32):
        model = build(Re_i=100.0, sizes=(N, 16))
        at_rest = np.zeros(model.size())
        assert model.cfl_frequency(at_rest) == pytest.approx(100*(N/2 - 1), rel=0.01)    # r = 1 is fastest


def test_two_grid_stability(tmp_path):
    """The two-grid method gives the growth rates of the plain one."""
    leading = []
    for method in ('arnoldi', 'two-grid'):
        model = build(Re_i=30.0, sizes=(24, 24))
        solver = ECSSolver(model, {'max_iter': 6, 'tol': 1e-9, 'krylov_dim': 40, 'trust_radius': 1000.0, 'Neigen': 30,
                                   'computeStability': True, 'stability_method': method, 'odir': f'{tmp_path}/{method}/'})
        assert solver.solve(x0=np.zeros(model.size()), Tp=0.05)[1]
        rates = scipy.io.mmread(tmp_path/method/'stability'/'growthrate.mtx').ravel()
        leading.append(np.sort(rates.real)[::-1][:3])
    np.testing.assert_allclose(leading[1], leading[0], rtol=1e-3)


def test_growth_rates(tmp_path):
    """Between circles at rest, the decay rates of the flows along the circles are -k^2."""
    model = build(init_dt=1e-3)
    solver = ECSSolver(model, {'Neigen': 40, 'odir': f'{tmp_path}/'})
    solver._set_unknowns(False, False, False, False, 0.05, 0.0, 0.0, 0.0)
    growth = np.asarray(_stability_arnoldi(solver, solver.pack_xi(np.zeros(model.size()), 0.05))[0])
    for k in exact_modes(2):
        assert np.abs(growth + k**2).min() < 1e-3*k**2


# ---------------------------------------------------------------- 3-D: cylinders -----
# Published numbers from Willis & Barenghi, J. Fluid Mech. 463 (2002), tables 1 and 3

def test_3d_flow_without_change_along_the_axis_is_the_2d_flow():
    flat, model = build(Re_i=50.0), build(Re_i=50.0, sizes=(4, *SIZES), bounds=(2.0, 2*np.pi, 1.0))
    u_phi, u_r = smooth_state(flat).reshape(2, 1, *SIZES)
    x = np.stack([0*u_phi, u_phi, u_r]).repeat(4, axis=1).ravel()
    end = model.flow_map(x, 0.02).reshape(3, 4, *SIZES)
    np.testing.assert_allclose(end[1:, 0].ravel(), flat.flow_map(smooth_state(flat), 0.02), atol=1e-9)
    assert np.abs(end[0]).max() < 1e-9


def test_growth_rate_of_the_vortices(tmp_path):
    model = TaylorCouette({'Re_i': 80.0, 'Re_o': 0.0, 'eta': 1/1.444, 'init_dt': 4e-3}, (4, 4, 14),
                          (2*np.pi/3.13, 2*np.pi, 1.0))
    solver = ECSSolver(model, {'Tp': 0.1, 'Neigen': 20, 'odir': f'{tmp_path}/'})
    growth = _stability_arnoldi(solver, solver.pack_xi(np.zeros(model.size()), 0.1))[0]
    assert np.max(np.real(growth)) == pytest.approx(0.430108693, abs=1e-5)


def test_taylor_vortices(tmp_path):
    """The largest speed out of the gap, in its middle, at 1.55 times the critical Reynolds number."""
    k = 3.1631
    model = TaylorCouette({'Re_i': 106.066, 'Re_o': 0.0, 'eta': 0.5, 'init_dt': 4e-3}, (16, 4, 14),
                          (2*np.pi/k, 2*np.pi, 1.0))
    (_, z), (_, phi), (_, r) = model.grid_axes()
    wall, slope, one = ((r - 1)*(2 - r))**2, 2*(r - 1)*(2 - r)*(3 - 2*r), 1 + 0*phi
    guess = 60*np.concatenate([(np.sin(k*z)*slope/r*one).ravel(), (np.cos(k*z)*(r - 1)*(2 - r)*one).ravel(),
                               (-k*np.cos(k*z)*wall/r*one).ravel()])
    solver = ECSSolver(model, {'max_iter': 15, 'tol': 1e-8, 'krylov_dim': 50, 'trust_radius': 1e4,
                               'stokes_precond_dt': 0.1, 'odir': f'{tmp_path}/'})
    solver.sigma = Symmetry(sz=-1)
    x, success, *_ = solver.solve(x0=model.flow_map(guess, 0.4), Tp=0.1)
    model.set_state(x)
    middle = model.u(r=1.5).evaluate()
    middle.change_scales(1)
    assert success and middle.allgather_data('g')[2].max() == pytest.approx(17.9705, rel=1e-3)
    # the length along the axis can change, eta cannot
    model.set_param('Lz', 2.0)
    assert model.direction('z').length == 2.0
    with pytest.raises(ValueError):
        model.set_param('eta', 0.6)


def test_wrong_input():
    with pytest.raises(ValueError):
        TaylorCouette({'Re_i': 1.0, 'Re_o': 0.0, 'eta': 0.5}, (16, 16), bounds=(1.0, 1.0))
    with pytest.raises(ValueError):
        build().set_param('eta', 0.6)
