"""The parts of FluidModel and the solver that must work in every domain of Dedalus, not only in boxes.

A small model with an exact solution runs in each domain: a scalar s and a vector u diffuse, and u carries s.

    grid, files, averages     state vector, save and load, change of the grid
    shifts, turns, mirrors    they change the start and the end of a run in the same way
    exact solutions           decay of one mode, steady state found by Newton, growth rates by Arnoldi
"""
import numpy as np
import pytest
import dedalus.public as de
from scipy.optimize import brentq
from scipy.special import jv, yv, spherical_jn, spherical_yn

from decs import ECSSolver
from decs.ecs_core.arnoldi import neutral_basis
from decs.ecs_core.stability import _stability_arnoldi
from decs.physics import FluidModel, Symmetry, SymmetryGroup
from decs.physics.domain import components
from decs.tools.change_grid import change_grid

LZ = 3.0
SIZES = {'box': (12, 12), 'box3': (8, 8, 12), 'annulus': (16, 12), 'disk': (16, 12), 'cylinders': (8, 16, 12),
         'pipe': (8, 16, 12), 'sphere': (16, 8), 'shell': (16, 8, 12), 'ball': (16, 8, 12)}
DOMAINS = list(SIZES)
CURVED = DOMAINS[2:]


class Diffusion(FluidModel):
    """ds/dt + u.grad(s) = lap(s) + F,  du/dt = lap(u), with s = 0 and u = 0 at walls."""

    def __init__(self, params, sizes, bounds=(1,), bounded=True, dealias=3/2, comm=None):
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        name, z = self.params['domain'], de.Coordinate('z')
        polar, options = de.PolarCoordinates('phi', 'r'), dict(dealias=3/2, dtype=np.float64)
        if name in ('box', 'box3'):
            self.coords = de.CartesianCoordinates(*('xz' if name == 'box' else 'xyz'))
        elif name in ('annulus', 'disk'):
            self.coords = polar
        elif name in ('cylinders', 'pipe'):
            self.coords = de.DirectProduct(z, polar)
        else:
            self.coords = (de.S2Coordinates('phi', 'theta') if name == 'sphere' else
                           de.SphericalCoordinates('phi', 'theta', 'r'))
        self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        if name in ('box', 'box3'):
            waves = [de.RealFourier(c, N, bounds=(0, LZ), dealias=3/2)
                     for c, N in zip(self.coords.coords[:-1], self.sizes)]
            self.bases = (*waves, de.ChebyshevT(self.coords['z'], self.sizes[-1], bounds=(-1, 1), dealias=3/2))
        elif name == 'sphere':
            self.bases = (de.SphereBasis(self.coords, self.sizes, radius=1, **options),)
        elif name == 'shell':
            self.bases = (de.ShellBasis(self.coords, self.sizes, radii=(1, 2), **options),)
        elif name == 'ball':
            self.bases = (de.BallBasis(self.coords, self.sizes, radius=1, **options),)
        else:
            shape = self.sizes[-2:]
            circle = (de.AnnulusBasis(polar, shape, radii=(1, 2), **options) if name in ('annulus', 'cylinders') else
                      de.DiskBasis(polar, shape, radius=1, **options))
            self.bases = (circle,) if len(self.sizes) == 2 else (de.RealFourier(z, self.sizes[0], bounds=(0, LZ),
                                                                              dealias=3/2), circle)

    def build_fields(self):
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.s = self.dist.Field(name='s', bases=self.bases)
        self.fields = [self.u, self.s]

    def build_ivp_problem(self):
        name, waves, wall_basis = self.params['domain'], self.bases[:-1], self.bases[-1]
        # the walls: how to write the condition there, and the basis of the tau terms
        if name in ('box', 'box3'):
            walls, edge, lift_basis = [dict(z=-1), dict(z=1)], waves, wall_basis.derivative_basis(2)
        elif name in ('annulus', 'cylinders', 'shell'):
            walls = [dict(r=1), dict(r=2)]
            edge, lift_basis = (*waves, wall_basis.outer_edge if name != 'shell' else wall_basis.outer_surface), \
                wall_basis.derivative_basis(2)
        elif name in ('disk', 'pipe'):
            walls, edge, lift_basis = [dict(r=1)], (*waves, wall_basis.edge), wall_basis
        elif name == 'ball':
            walls, edge, lift_basis = [dict(r=1)], (wall_basis.surface,), wall_basis
        else:
            walls = []
        taus, lifts = [], []
        for f in self.fields:
            new = [self.dist.VectorField(self.coords, name=f'tau_{f.name}{i}', bases=edge) if f.tensorsig else
                   self.dist.Field(name=f'tau_{f.name}{i}', bases=edge) for i in range(len(walls))]
            taus.append(new)
            lifts.append(sum((de.Lift(t, lift_basis, -1 - i) for i, t in enumerate(new)), 0))
        force = self.dist.Field(name='force', bases=self.bases)
        force['g'] = self.params.get('force', 0)
        self.ivp_problem = de.IVP(self.fields + taus[0] + taus[1])
        self.ivp_problem.add_equation((de.dt(self.u) - de.lap(self.u) + lifts[0], 0))
        self.ivp_problem.add_equation((de.dt(self.s) - de.lap(self.s) + lifts[1], force - self.u@de.grad(self.s)))
        for f in self.fields:
            for wall in walls:
                self.ivp_problem.add_equation((f(**wall), 0))

    def get_flow_properties(self):
        return {'s2': self._volume_average(self.s*self.s)}


def build(name, sizes=None, **params):
    return Diffusion({'domain': name, 'init_dt': 1e-3, **params}, sizes or SIZES[name])


def cartesian(model):
    """X, Y, Z of the grid points and the distance R to the axis or centre. Z is along the pipe."""
    points = {name: p for name, p in model.grid_axes()}
    zero = sum(0*p for p in points.values())
    if 'x' in points:
        return points['x'] + zero, points.get('y', 0) + zero, points['z'] + zero, None
    r, theta, phi = points.get('r', 1), points.get('theta', np.pi/2), points['phi']
    Z = points['z'] if 'z' in points else r*np.cos(theta)
    return r*np.sin(theta)*np.cos(phi) + zero, r*np.sin(theta)*np.sin(phi) + zero, Z + zero, r + zero


def smooth_state(model):
    """A state without any symmetry that is smooth also at the centre and zero at the walls."""
    name = model.params['domain']
    X, Y, Z, R = cartesian(model)
    k = 2*np.pi/LZ
    if name in ('box', 'box3'):
        wall, h = 1 - Z**2, np.sin(k*X) + 0.5*np.cos(2*k*X + 1) + (np.cos(k*Y) + 0.4*np.sin(k*Y))*(1 + 0.3*Z)
    else:
        wall = 1 if name == 'sphere' else 1 - R**2 if name in ('disk', 'pipe', 'ball') else (R - 1)*(2 - R)
        axial = Z if name in ('sphere', 'shell', 'ball') else 0.6*np.sin(k*Z) + 0.3*np.cos(k*Z)
        h = X + 0.5*Y + 0.8*X*Y - 0.3*(X**2 - Y**2) + axial*(1 + 0.5*Y)
    f = model.dist.Field(bases=model.bases)
    f.load_from_global_grid_data(h)
    u = de.grad(f).evaluate()
    u.change_scales(1)
    wall = wall*np.ones(model.get_grid_shape())
    return np.concatenate([2*(u.allgather_data('g')*wall).ravel(), (h*wall).ravel()])


def slowest_mode(model):
    """The scalar mode ~ X times a function of the radius with the smallest rate, as (state with u = 0, rate)."""
    name = model.params['domain']
    X, _, Z, R = cartesian(model)
    k = 2*np.pi/LZ
    if name in ('box', 'box3'):
        s, rate = np.sin(k*X)*np.cos(np.pi*Z/2), k**2 + (np.pi/2)**2
    elif name == 'sphere':
        s, rate = X, 2.0                                       # l (l + 1) with l = 1
    else:
        J, Y = ((lambda x: spherical_jn(1, x), lambda x: spherical_yn(1, x)) if name in ('shell', 'ball') else
                (lambda x: jv(1, x), lambda x: yv(1, x)))
        if name in ('disk', 'pipe', 'ball'):
            q = brentq(J, 3, 5)
            radial = J(q*R)
        else:
            q = brentq(lambda q: J(2*q)*Y(q) - Y(2*q)*J(q), 2.5, 4)
            radial = J(q*R)*Y(q) - Y(q*R)*J(q)
        s, rate = radial*X/R, q**2
        if name in ('cylinders', 'pipe'):
            s, rate = s*np.cos(k*Z), rate + k**2
    n = s.size
    return np.concatenate([np.zeros(model.size() - n), s.ravel()]), rate


def allowed(model, what):
    """The letters x, y, z along which the domain allows a shift or a mirror."""
    kinds = {'shift': ('periodic', 'angle'), 'mirror': ('periodic', 'angle', 'interval', 'latitude')}[what]
    return [a for a in ('xz' if model.dim == 2 else 'xyz') if model.direction(a).kind in kinds]


def close(a, b, tol):
    return np.linalg.norm(a - b) < tol*max(np.linalg.norm(b), 1e-300)


def test_directions():
    kinds = {name: ' '.join(d.kind for d in build(name).directions) for name in DOMAINS}
    assert kinds == {'box': 'periodic interval', 'box3': 'periodic periodic interval',
                     'annulus': 'angle radius', 'disk': 'angle radius', 'cylinders': 'periodic angle radius',
                     'pipe': 'periodic angle radius', 'sphere': 'angle latitude',
                     'shell': 'angle latitude radius', 'ball': 'angle latitude radius'}


@pytest.mark.parametrize('name', DOMAINS)
def test_state_average_and_time_step(name):
    model = build(name)
    x = smooth_state(model)
    assert model.get_grid_shape() == SIZES[name] and model.size() == x.size == (model.dim + 1)*np.prod(SIZES[name])
    model.set_state(x)
    model.u['c'], model.s['c']                                 # through the coefficients: nothing is lost
    assert close(model.get_state(), x, 1e-10)
    model.s['g'] = 1
    assert model._volume_average(model.s*model.s) == pytest.approx(1)
    assert model.cfl_frequency(x) > 0
    # mean of X^2: known in every domain
    X, _, _, R = cartesian(model)
    if R is not None:
        model.s.load_from_global_grid_data(X)
        mean = {'annulus': 5/4, 'cylinders': 5/4, 'disk': 1/4, 'pipe': 1/4, 'sphere': 1/3, 'ball': 1/5,
                'shell': (31/5)/7}[name]
        assert model._volume_average(model.s*model.s) == pytest.approx(mean, rel=1e-10)


@pytest.mark.parametrize('name', DOMAINS)
def test_shifts_and_mirrors_go_with_the_flow(name):
    model = build(name)
    x, T = smooth_state(model), 0.01
    end = model.flow_map(x, T)
    assert not close(end, x, 0.01)
    signs, shifts = allowed(model, 'mirror'), allowed(model, 'shift')
    cases = [Symmetry(**{f'a{a}': 0.137}) for a in shifts]
    cases += [Symmetry(**{f's{a}': -1}) for a in signs]
    for sigma in cases:
        moved = model.apply_symmetry(x, sigma)
        assert not close(moved, x, 0.01), sigma
        assert close(model.flow_map(moved, T), model.apply_symmetry(end, sigma), 1e-9), sigma
    for a in signs:
        sigma = Symmetry(**{f's{a}': -1})
        assert close(model.apply_symmetry(model.apply_symmetry(x, sigma), sigma), x, 1e-10)
    for a in shifts:
        e = 1e-5
        there, back = (model.apply_symmetry(x, Symmetry(**{f'a{a}': v})) for v in (e, -e))
        derivative = getattr(model, f'{a}_derivative')(x)*model.direction(a).length
        assert close((there - back)/(2*e), derivative, 1e-6)


@pytest.mark.parametrize('name, letter', [('disk', 'x'), ('sphere', 'x'), ('cylinders', 'y')])
def test_turn_is_the_shift_along_the_angle(name, letter):
    """`turn` is another name for ax on a disk or sphere, and for ay between cylinders."""
    model = build(name)
    x = smooth_state(model)
    for with_turn, with_shift in [(Symmetry(turn=0.3), Symmetry(**{'a' + letter: 0.3})),
                                  (Symmetry(sz=-1, turn=0.5), Symmetry(sz=-1, **{'a' + letter: 0.5}))]:
        if name != 'sphere' and with_turn.sz == -1:
            continue                           # no mirror along a radius
        assert np.array_equal(model.apply_symmetry(x, with_turn), model.apply_symmetry(x, with_shift))
    half, shift = Symmetry(turn=0.5), Symmetry(**{'a' + letter: 0.5})
    assert np.array_equal(SymmetryGroup(half).impose(model, x), SymmetryGroup(shift).impose(model, x))

    solver = ECSSolver(model, {'max_iter': 0})
    for sigma in (half, [half], SymmetryGroup(half)):
        solver.sigma = sigma
        assert str(solver.sigma) == str(shift)
    solver.solve(x, Tp=0.01, turn=0.2)
    assert (solver.Rxsearch, solver.Rysearch) == ((1, 0) if letter == 'x' else (0, 1))
    assert getattr(solver, 'a' + letter) == 0.2


def test_the_axis_of_a_pipe_is_z():
    """Along a pipe the names are az, Rzsearch and cz, as the axis is called z."""
    model = build('pipe')
    x = smooth_state(model)
    assert [(a, model.direction(a).kind) for a in 'xyz'] == [('x', 'radius'), ('y', 'angle'), ('z', 'periodic')]
    half = Symmetry(az=0.5)
    shifted = np.roll(x.reshape(-1, *SIZES['pipe']), SIZES['pipe'][0]//2, axis=1).ravel()
    assert close(model.apply_symmetry(x, half), shifted, 1e-10)
    assert close(SymmetryGroup(half).impose(model, x), (x + shifted)/2, 1e-10)
    solver = ECSSolver(model, {'max_iter': 0})
    solver.solve(x, Tp=0.01, Rzsearch=True, az=0.1, turn=0.2)
    assert (solver.Rysearch, solver.Rzsearch, solver.ay, solver.az) == (1, 1, 0.2, 0.1)


def test_turn_needs_an_axis():
    model = build('box')
    x = smooth_state(model)
    with pytest.raises(ValueError, match="only possible in round domains"):
        model.apply_symmetry(x, Symmetry(turn=0.5))
    with pytest.raises(ValueError, match="only possible in round domains"):
        ECSSolver(model).solve(x, turn=0.5)


@pytest.mark.parametrize('name', CURVED)
def test_what_a_domain_does_not_allow(name):
    model = build(name)
    x = smooth_state(model)
    for a in 'xz' if model.dim == 2 else 'xyz':
        if a not in allowed(model, 'mirror'):
            with pytest.raises(ValueError):
                model.apply_symmetry(x, Symmetry(**{f's{a}': -1}))
        if a not in allowed(model, 'shift'):
            with pytest.raises(ValueError):
                getattr(model, f'{a}_derivative')(x)
            if a == 'y':
                with pytest.raises(ValueError):
                    model.apply_symmetry(x, Symmetry(ay=0.1))
    with pytest.raises(NotImplementedError):
        model.solve_evp(x)


@pytest.mark.parametrize('name', DOMAINS)
def test_files_and_grids(name, tmp_path):
    model = build(name)
    x = smooth_state(model)
    for ext in ('.nc', '.h5'):
        model.ext = ext
        model.save_state(str(tmp_path/'state'), x)
        model.set_state(0*x)
        model.load_state(str(tmp_path/'state'))
        assert close(model.get_state(), x, 1e-12)
    # to a finer grid and back; on a sphere Dedalus wants twice as many longitudes as latitudes
    fine = build(name, tuple(3*n//2 for n in SIZES[name]))
    model.set_state(x)
    x_fine = change_grid(model, fine)
    assert close(x_fine, smooth_state(fine), 1e-9)
    assert close(change_grid(fine, model), x, 1e-9)


@pytest.mark.parametrize('name', DOMAINS)
def test_exact_solutions(name, tmp_path):
    """One mode decays at its exact rate. If a force keeps it up, Newton finds it as a steady state, and the
    growth rates of small disturbances are the exact ones."""
    model = build(name)
    mode, rate = slowest_mode(model)
    assert close(model.flow_map(mode, 0.05), np.exp(-0.05*rate)*mode, 2e-4)

    n = np.prod(SIZES[name])
    model = build(name, force=rate*mode[-n:].reshape(SIZES[name]), init_dt=4e-3)
    solver = ECSSolver(model, {'max_iter': 8, 'tol': 1e-9, 'krylov_dim': 40, 'trust_radius': 1e3, 'Neigen': 20,
                               'odir': f'{tmp_path}/'})
    x, success, *_ = solver.solve(x0=mode + 0.1*smooth_state(model), Tp=0.1)
    if name == 'sphere':                       # no wall: a constant can be added to s
        x[-n:] += np.mean(mode[-n:] - x[-n:])
    assert success and close(x, mode, 1e-5)
    growth = np.asarray(_stability_arnoldi(solver, solver.pack_xi(x, 0.1))[0])
    assert np.abs(growth + rate).min() < 1e-3*rate
    basis = neutral_basis(solver, mode)
    assert 1 <= len(basis) <= len(allowed(model, 'shift'))


def test_tensor_in_the_state(tmp_path):
    """A field with two indices: nine components in 3-D."""
    model = build('shell')
    x = smooth_state(model)
    model.set_state(x)
    T = de.grad(model.u).evaluate().copy()
    T.name = 'T'
    model.fields = [model.u, T]
    assert components(T) == 9 and model.size() == 12*np.prod(SIZES['shell'])
    y = model.get_state()
    model.save_state(str(tmp_path/'state'), y)
    model.set_state(0*y)
    model.load_state(str(tmp_path/'state'))
    assert close(model.get_state(), y, 1e-12)
    # the mirror and the gradient can change places
    sigma = Symmetry(sx=-1, sy=-1, ax=0.2)
    mirrored = model.apply_symmetry(y, sigma)
    model.set_state(mirrored)
    grad = de.grad(model.u).evaluate()
    grad.change_scales(1)
    assert close(grad.allgather_data('g').ravel(), mirrored[-9*np.prod(SIZES['shell']):], 1e-9)
