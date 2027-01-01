"""Flow properties of the double-diffusive models in 3-D: the viscous dissipation counts every velocity
component, and the simulation output (set_flowproperties) equals the solver output (get_flow_properties)."""
import numpy as np
import pytest

de = pytest.importorskip("dedalus.public")
h5py = pytest.importorskip("h5py")
from decs import physics

N = 8
DT = 1e-3
BASE = {'Ra': 1e3, 'Pr': 0.7, 'tau': 0.3}
CASES = {
    'SaltFinger': {**BASE, 'Rrho': 2.0},
    'SaltFingerFraser': {'Pr': 0.05, 'tau': 0.05, 'eps': 0.5},
    'ThermohalineShear': {'Pe': 50.0, 'Pr': 0.7, 'tau': 0.3, 'Lambda': 2.0, 'Ri': 3.0},
}


@pytest.fixture(scope='module', params=CASES)
def model(request, tmp_path_factory):
    odir = str(tmp_path_factory.mktemp(request.param)) + '/'
    return getattr(physics, request.param)({**CASES[request.param], 'init_dt': 1e-3, 'odir': odir}, sizes=(N, N, N),
                                           bounds=(1.0, 1.0, 1.0))


def test_dissipation_counts_every_horizontal_component(model):
    """v = sin(2 pi x) and u = sin(2 pi y) are the same flow turned by 90 degrees."""
    s = np.sin(2*np.pi*np.arange(N)/N)
    u, v = np.zeros((2, 3, N, N, N))
    u[0] = s[None, :, None]
    v[1] = s[:, None, None]
    D = []
    for flow in (u, v, 0*u):
        model.set_state(np.concatenate([flow.ravel(), np.zeros(2*N**3)]))
        D.append(model.get_flow_properties()['D'])
    assert D[0] == pytest.approx(D[1], rel=1e-12)
    assert D[1] > D[2] + 1e-3


def test_simulation_output_equals_solver_output(model):
    x = 1e-2*np.random.default_rng(0).standard_normal(model.size())
    model.set_state(x)
    expected = model.get_flow_properties()
    model.build_ivp_problem()
    solver = model.ivp_problem.build_solver(de.SBDF1)
    model.set_state(x)
    model.set_flowproperties(solver=solver, sim_dt=1e-9)
    solver.step(1e-12)                                       # the first write is the state before the step
    with h5py.File(model.odir + 'flowproperties/flowproperties_s1.h5') as f:
        written = {name: float(np.ravel(task[0])[0]) for name, task in f['tasks'].items()}
    assert written == pytest.approx(expected, rel=1e-10)


def short_run(model):
    """Three states dt apart, from a smooth state."""
    x = model.flow_map(np.random.default_rng(0).standard_normal(model.size()), 0.5)
    x1 = model.flow_map(x, DT)
    return x, x1, model.flow_map(x1, DT)


def test_kinetic_energy_balance(model):
    """dK/dt = I - D + I_shear."""
    x, x1, x2 = short_run(model)
    model.set_state(x1)
    p = model.get_flow_properties()

    rate = (model.kinetic_energy(x2) - model.kinetic_energy(x))/(2*DT)
    assert p['I'] - p['D'] + p.get('I_shear', 0) == pytest.approx(rate, rel=2e-2)


def test_stirring_raises_the_fluxes(model):
    """A flow that starts to stir the conductive state carries more heat and salt than conduction alone."""
    x = model.flow_map(np.random.default_rng(0).standard_normal(model.size()), 0.05)
    x[3*N**3:] = 0                                           # keep the velocity, remove te and sa
    model.set_state(model.flow_map(x, 0.01))
    p = model.get_flow_properties()
    assert p['Nu'] > 1 and p['Sh'] > 1
