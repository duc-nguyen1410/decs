"""Flow properties of the double-diffusive models in 3-D: the viscous dissipation counts every velocity
component, and the simulation output (set_flowproperties) equals the solver output (get_flow_properties)."""
import numpy as np
import pytest

de = pytest.importorskip("dedalus.public")
h5py = pytest.importorskip("h5py")
import physics

N = 8
DT = 1e-3
BASE = {'Ra': 1e3, 'Pr': 0.7, 'tau': 0.3}
CASES = {
    'SaltFinger': ({**BASE, 'Rrho': 2.0}, False),
    'SaltFingerFraser': ({'Pr': 0.05, 'tau': 0.05, 'eps': 0.5}, False),
    'ThermohalineShear': ({'Pe': 50.0, 'Pr': 0.7, 'tau': 0.3, 'Lambda': 2.0, 'Ri': 3.0}, False),
    'ShearedDiffusiveConvection': ({**BASE, 'Lambda': 2.0, 'Ri': 3.0}, False),
    'BoundedSaltFinger': ({**BASE, 'Rrho': 2.0, 'Ri': 3.0}, True),
    'WallShearedDiffusiveConvection': ({**BASE, 'Lambda': 2.0, 'Ri': 3.0, 'stress-free': False}, True),
}


@pytest.fixture(scope='module', params=CASES)
def model(request, tmp_path_factory):
    params, bounded = CASES[request.param]
    odir = str(tmp_path_factory.mktemp(request.param)) + '/'
    return getattr(physics, request.param)({**params, 'init_dt': 1e-3, 'odir': odir}, sizes=(N, N, N),
                                           bounds=(1.0, 1.0, 1.0), bounded=bounded)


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
    """dK/dt = I - D + I_shear (+ I_w for the whole flow, with the wall-driven base flow U = Uw (z - 1/2))."""
    x, x1, x2 = short_run(model)
    model.set_state(x1)
    p = model.get_flow_properties()

    def energy(x):
        K = model.kinetic_energy(x)
        if 'I_w' in p:
            U = model.dist.Field(bases=model.bases[-1])
            U['g'] = (model.dist.local_grids(model.bases[-1])[0] - 0.5)/np.sqrt(model.params['Ri'])
            K += float(de.Average(U*(model.u @ model.coords.unit_vector_fields(model.dist)[0])).evaluate()['g'].flat[0])
        return K

    rate = (energy(x2) - energy(x))/(2*DT)
    assert p['I'] - p['D'] + p.get('I_shear', 0) + p.get('I_w', 0) == pytest.approx(rate, rel=2e-2)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('name', ['BoundedSaltFinger', 'WallShearedDiffusiveConvection'])
def test_kinetic_energy_balance_with_stress_free_walls(name, dim, tmp_path):
    test_kinetic_energy_balance(getattr(physics, name)(
        {**CASES[name][0], 'stress-free': True, 'init_dt': 1e-3, 'odir': str(tmp_path) + '/'},
        sizes=(N,)*(dim - 1) + (16,), bounds=(1.0,)*dim, bounded=True))


def test_stirring_raises_the_fluxes(model):
    """A flow that starts to stir the conductive state carries more heat and salt than conduction alone."""
    x = model.flow_map(np.random.default_rng(0).standard_normal(model.size()), 0.05)
    x[3*N**3:] = 0                                           # keep the velocity, remove te and sa
    model.set_state(model.flow_map(x, 0.01))
    p = model.get_flow_properties()
    assert p['Nu'] > 1 and p['Sh'] > 1


@pytest.mark.parametrize('name, gradient', [('BoundedSaltFinger', 1), ('WallShearedDiffusiveConvection', -1)])
def test_wall_and_midplane_fluxes(name, gradient, tmp_path):
    """The heat and salt in the lower half change by the flux at the wall (Jt, Js) minus that at mid-height (Nu, Sh).
    gradient: sign of the vertical gradient of the conductive temperature and salinity."""
    Nz = 16
    model = getattr(physics, name)({**CASES[name][0], 'init_dt': DT, 'odir': str(tmp_path) + '/'},
                                   sizes=(N, Nz), bounds=(1.0, 1.0), bounded=True)
    x, z = (g.ravel() for g in model.dist.local_grids(*model.bases))
    c, s, Z = np.cos(2*np.pi*x)[:, None], np.sin(2*np.pi*x)[:, None], z[None, :]
    start = np.concatenate([f.ravel() for f in (2*s*Z*(1 - Z)*(1 - 2*Z), -2*np.pi*c*(Z*(1 - Z))**2,        # u, w
                                                np.sin(np.pi*Z)*(0.3*c + 0.2*Z), np.sin(np.pi*Z)*(0.2*c + 0.1))])  # te, sa
    x0 = model.flow_map(start, 0.2)
    x1 = model.flow_map(x0, DT)
    x2 = model.flow_map(x1, DT)
    model.set_state(x1)
    p = model.get_flow_properties()

    def lower_half(x, scalar):
        model.set_state(x)
        mean = de.Average(getattr(model, scalar), 'x').evaluate()
        mean.change_scales(1)
        return np.polynomial.Chebyshev.fit(z, mean['g'].ravel(), Nz - 1, domain=[0, 1]).integ(lbnd=0)(0.5)

    q = np.sqrt(model.params['Pr']*model.params['Ra'])
    for scalar, wall, middle, qs in (('te', 'Jt', 'Nu', q), ('sa', 'Js', 'Sh', q/model.params['tau'])):
        rate = qs*(lower_half(x2, scalar) - lower_half(x0, scalar))/(2*DT)
        assert -gradient*(p[wall] - p[middle]) == pytest.approx(rate, rel=1e-3)
