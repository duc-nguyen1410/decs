"""Wall-bounded models (tau terms at the walls): a time step depends on the state only. The tau variables are
not in the state vector, so they must not appear in the explicit terms: Newton's finite differences would
compare steps with different leftover values (stalled stokes_precond_dt in 3-D magnetoconvection).
Run: python -m pytest tests"""
import numpy as np
import pytest
import scipy.linalg

pytest.importorskip("dedalus.public")
from physics import BoundedQuasiStaticMagnetoConvection
from physics.double_diffusion import BoundedSaltFinger, WallShearedDiffusiveConvection

CASES = {
    'magnetoconvection': (BoundedQuasiStaticMagnetoConvection, {'Ra': 2.0, 'Pr': 1.0, 'Q': 1e6, 'scale_Ra_c': True, 'stress-free': True}),
    'salt finger': (BoundedSaltFinger, {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'Ri': 10.0}),
    'wall-sheared diffusive convection': (WallShearedDiffusiveConvection,
                                          {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'stress-free': False}),
}


@pytest.fixture(scope='module', params=CASES)
def model(request):
    cls, params = CASES[request.param]
    model = cls({**params, 'init_dt': 1e-3}, sizes=(16, 16), bounds=(1.0, 1.0), bounded=True)
    model.build_problems()
    model.use_CFL = False
    return model


@pytest.mark.parametrize('step', ['step_map', 'flow_map'])
def test_result_does_not_depend_on_the_previous_call(model, step):
    rng = np.random.default_rng(0)
    x, y = (v/np.linalg.norm(v) for v in (model.step_map(1e-3*rng.standard_normal(model.size()), 1.0) for _ in range(2)))
    f = (lambda s: model.step_map(s, 1.0)) if step == 'step_map' else (lambda s: model.flow_map(s, 0.01))
    f(x)
    first = f(x)
    f(y)
    assert 1e-3 < np.linalg.norm(first) < 1e3
    assert np.linalg.norm(f(x) - first) == 0


@pytest.mark.parametrize('cls, dim', [(BoundedSaltFinger, 2), (BoundedSaltFinger, 3), (WallShearedDiffusiveConvection, 3)])
def test_small_rolls_between_stress_free_walls(cls, dim):
    """Exact solution: w, te, sa = amplitudes(t) * cos(k s) sin(pi z), with s = x in 2-D and s = y in 3-D (then the
    wall-driven shear along x does not act on w, te, sa). K^2 = k^2 + pi^2."""
    Ra, Pr, tau, Rrho, Lambda, n, Nz, T = 1e3, 0.7, 0.3, 2.0, 2.0, 8, 16, 0.5
    model = cls({'Ra': Ra, 'Pr': Pr, 'tau': tau, 'Rrho': Rrho, 'Lambda': Lambda, 'Ri': 3.0, 'stress-free': True, 'init_dt': 1e-3},
                sizes=(n,)*(dim - 1) + (Nz,), bounds=(1.0,)*dim, bounded=True)
    k = 2*np.pi
    K2 = k**2 + np.pi**2
    q = np.sqrt(Pr*Ra)
    s, z = model.dist.local_grids(*model.bases)[-2:]
    ones = np.ones((n,)*(dim - 1) + (Nz,))
    roll = np.cos(k*s)*np.sin(np.pi*z)*ones
    along = -np.pi/k*np.sin(k*s)*np.cos(np.pi*z)*ones        # horizontal velocity along s, from div u = 0
    start = 1e-6*np.array([1.0, 0.5, -0.3])
    u = [0*ones]*(dim - 2) + [start[0]*along, start[0]*roll]
    end = model.flow_map(np.concatenate([f.ravel() for f in u + [start[1]*roll, start[2]*roll]]), T)
    salt, background = (1/Rrho, 1) if cls is BoundedSaltFinger else (Lambda, -1)
    A = np.array([[-np.sqrt(Pr/Ra)*K2, k**2/K2, -salt*k**2/K2],
                  [-background, -K2/q, 0],
                  [-background, 0, -tau*K2/q]])
    exact = scipy.linalg.expm(A*T) @ start
    w, te, sa = end.reshape((dim + 2,) + ones.shape)[-3:]
    for field, amplitude in zip((w, te, sa), exact):
        assert np.abs(field - amplitude*roll).max() < 1e-3*np.abs(exact).max()


# ---------------------------------------------------------------- 3-D magnetoconvection -----
def magneto3d(dt, n=12):
    model = BoundedQuasiStaticMagnetoConvection({'Ra': 3.0, 'Pr': 1.0, 'Q': 1e6, 'scale_Ra_c': True, 'stress-free': True, 'init_dt': dt},
                                                sizes=(n,)*3, bounds=(1.0,)*3, bounded=True)
    model.use_CFL = False
    return model


@pytest.fixture(scope='module')
def flow3d():
    model = magneto3d(0.05)
    return model, model.flow_map(1e-2*np.random.default_rng(0).standard_normal(model.size()), 2.0)


def test_second_order_in_time_with_the_electric_potential(flow3d):
    """The electric potential belongs to the same time as the velocity: the error falls 4 times when dt is halved."""
    x = flow3d[1]
    reference = magneto3d(0.00625).flow_map(x, 0.4)
    errors = [np.linalg.norm(magneto3d(dt).flow_map(x, 0.4) - reference) for dt in (0.1, 0.05)]
    assert errors[0] > 3.5*errors[1]


def test_time_derivative_with_the_electric_potential(flow3d):
    """d/dt (phase condition of an orbit) with the default step 1e-6, against the simulation."""
    model, x = flow3d
    after = model.flow_map(x, 0.1)
    derivative = model.t_derivative(model.flow_map(x, 0.05), 1e-6)
    true = (after - x)/0.1
    assert np.linalg.norm(derivative - true) < 1e-3*np.linalg.norm(true)
