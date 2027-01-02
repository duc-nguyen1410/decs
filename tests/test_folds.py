"""Continuation through a fold, a point where the branch turns back in the parameter.

The test problem is the Bratu equation  ds/dt = lap(s) + lam exp(s),  with s = 0 at z = 0 and z = Lz. For states that
depend on z only, all steady solutions are known. They form one branch, with a as the coordinate along it:

    lam Lz^2 = 8 a^2/cosh(a)^2,    largest value of s = 2 log(cosh(a)),    fold at lam Lz^2 = 3.513830719
"""
import numpy as np
import pytest
import dedalus.public as de

from decs import ECSSolver, Continuation
from decs.ecs_core.continuation import BranchStep
from decs.ecs_core.multishoot import MultiShootECSSolver
from decs.physics import FluidModel

FOLD = 3.513830719
FAST = {'tol': 1e-9, 'max_iter': 15, 'trust_radius': 10., 'krylov_dim_min': 3, 'gmres_rel_tol': 1e-3}


class Bratu(FluidModel):
    def __init__(self, params, sizes=(4, 24), bounds=(1., 1.), bounded=True, dealias=3/2, comm=None):
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()
        self.build_ivp_problem()

    def create_domain(self):
        self.coords = de.CartesianCoordinates('x', 'z')
        self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = (de.RealFourier(self.coords['x'], self.sizes[0], bounds=(0, self.bounds[0]), dealias=3/2),
                      de.ChebyshevT(self.coords['z'], self.sizes[1], bounds=(0, self.bounds[1]), dealias=3/2))

    def build_fields(self):
        self.s = self.dist.Field(name='s', bases=self.bases)
        self.fields = [self.s]

    def build_ivp_problem(self):
        s, line = self.s, self.bases[0]
        t1, t2 = (self.dist.Field(name=n, bases=line) for n in ('t1', 't2'))
        self.lam_param = self.dist.Field(name='lam_param')
        self.lam_param['g'] = self.params['lam']
        lift = lambda t, n: de.Lift(t, self.bases[1].derivative_basis(2), n)
        names = dict(s=s, t1=t1, t2=t2, lift=lift, lam=self.lam_param, Lz=self.bounds[1], exp=np.exp)
        self.ivp_problem = de.IVP([s, t1, t2], namespace=names)
        self.ivp_problem.add_equation("dt(s) - lap(s) + lift(t1, -1) + lift(t2, -2) = lam*exp(s)")
        self.ivp_problem.add_equation("s(z=0) = 0")
        self.ivp_problem.add_equation("s(z=Lz) = 0")

    def get_flow_properties(self):
        return {'top': float(self.s(z=self.bounds[1]/2).evaluate().allgather_data('g').max())}


class RebuiltBratu(Bratu):
    rebuild_params = ('lam',)


def follow(tmp_path, model=Bratu, mu_name='lam', start=2.0, dmu=0.2, n_steps=14, solver_options=None, **options):
    """Follow the branch from the lower part; returns the Continuation."""
    m = model({'lam': 1.0, 'init_dt': 0.03})
    solver = ECSSolver(m, {**FAST, **(solver_options or {})})
    cont = Continuation(solver, {'mu_name': mu_name, 'odir': f'{tmp_path}/', 'Tp': 0.3, 'ds_max': 0.3,
                                 'guess_error_min': 1e-3, 'guess_error_max': 1.,
                                 'continuation_type': 'pseudo-arclength', **options})
    cont.run_continuation(start, dmu, n_steps=n_steps)
    return cont


def check_branch(cont, tmp_path):
    """Every point must be an exact solution, and the branch must go around the fold to the upper part."""
    table = np.genfromtxt(tmp_path/'flow_properties.csv', delimiter=',', names=True, usecols=(0, 1))
    mu, top = (table[name] for name in table.dtype.names)
    a = np.arccosh(np.exp(top/2))
    exact = 8*a**2/np.cosh(a)**2
    found = mu**2 if cont.mu_name == 'Lz' else mu
    assert np.allclose(found, exact, rtol=1e-5)
    assert np.allclose(mu, cont.mu_history)
    assert np.all(np.diff(top) > 0)                     # never back to the part it came from
    assert 3.3 < found.max() < FOLD*(1 + 1e-6)
    assert top[-1] > 1.5 and found[-1] < found.max()    # the largest s at the fold is 1.19


@pytest.mark.parametrize('predictor', ['tangent', 'quadratic'])
def test_goes_around_a_fold(tmp_path, predictor):
    check_branch(follow(tmp_path, predictor=predictor), tmp_path)


def test_with_stokes_preconditioning(tmp_path):
    options = {'stokes_precond_dt': 1.0, 'krylov_recycle': 10}
    check_branch(follow(tmp_path, solver_options=options), tmp_path)


def test_parameter_that_rebuilds_the_equations(tmp_path):
    check_branch(follow(tmp_path, model=RebuiltBratu), tmp_path)


def test_size_of_the_box(tmp_path):
    check_branch(follow(tmp_path, mu_name='Lz', start=1.4, dmu=0.1), tmp_path)


def test_restart(tmp_path):
    follow(tmp_path, n_steps=6)
    m = Bratu({'lam': 1.0, 'init_dt': 0.03})
    cont = Continuation(ECSSolver(m, FAST),
                        {'mu_name': 'lam', 'odir': f'{tmp_path}/', 'Tp': 0.3, 'ds_max': 0.3, 'guess_error_min': 1e-3,
                         'guess_error_max': 1., 'continuation_type': 'pseudo-arclength'})
    cont.restart_continuation(n_steps=8)
    check_branch(cont, tmp_path)


def test_jacobian_matches_the_residual():
    """The derivatives with respect to x and mu, next to a searched shift: compare J v with a difference of residuals."""
    m = Bratu({'lam': 2.0, 'init_dt': 0.01}, sizes=(8, 16))
    solver = ECSSolver(m, {'Tp': 0.2, 'eps_x': 1e-5})
    solver._set_unknowns(False, True, False, False, 0.2, 0.05, 0.0, 0.0)
    rng = np.random.default_rng(0)
    x, v = (m.flow_map(rng.standard_normal(m.size()), 0.05) for _ in range(2))
    solver.branch_step = BranchStep('lam', x, 2.0, 1.01*x, 2.02, mu_scale=2.0)
    m.set_param('lam', 2.02)
    xi = solver.pack_xi(x, 0.2, ax=0.05)
    v = np.append(v, [0.3, 0.7])
    Jv = solver._jacobian(xi, solver._evaluate(xi)[1])(v)
    eps = 1e-5
    difference = -(solver._evaluate(xi + eps*v)[0] - solver._evaluate(xi - eps*v)[0])/(2*eps)
    assert np.allclose(Jv[:-2], difference[:-2], atol=1e-4*np.abs(difference[:-2]).max())
    assert Jv[-1] == pytest.approx(difference[-1], rel=1e-6)


def test_clear_errors(tmp_path):
    m = Bratu({'lam': 1.0, 'init_dt': 0.01})
    with pytest.raises(ValueError, match='continuation_type'):
        Continuation(ECSSolver(m), {'continuation_type': 'pseudo_arclength'})
    with pytest.raises(ValueError, match='multiple shooting'):
        Continuation(MultiShootECSSolver(m), {'continuation_type': 'pseudo-arclength'})


def test_restart_judges_the_first_guess_with_the_right_run_time(tmp_path):
    """The size of the first step after a restart depends on a residual over the time Tp of the continuation."""
    follow(tmp_path, n_steps=3)
    options = {'mu_name': 'lam', 'odir': f'{tmp_path}/', 'Tp': 0.3}
    m = Bratu({'lam': 1.0, 'init_dt': 0.03})
    cont = Continuation(ECSSolver(m, FAST), options)
    times, flow_map = [], m.flow_map
    m.flow_map = lambda x, Tp, *a: (times.append(Tp), flow_map(x, Tp, *a))[1]
    cont.restart_continuation(n_steps=1)
    assert times[0] == 0.3
