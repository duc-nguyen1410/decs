"""
Plane Couette flow: a fluid between two parallel walls that move in opposite directions.

It is the standard test case for exact coherent structures. Published solutions to compare with:
Gibson, Halcrow & Cvitanovic, J. Fluid Mech. 638, 243-266 (2009), doi:10.1017/S0022112009990863.
"""
import numpy as np
import dedalus.public as de

from .base import FluidModel


class PlaneCouette(FluidModel):
    """Flow between the walls z = -1 and z = 1, which move with the velocities -1 and +1 along x.

    Units: half the distance between the walls and the speed of a wall. The laminar flow is
    baru = z. The field u is the deviation from it, so u = 0 is the laminar flow:

        div(u) = 0
        dt(u) + baru dx(u) + w ex + u.grad(u) = -grad(p) + (1/Re) lap(u)

    Parameters (params):
        Re       Reynolds number: wall speed * half the distance / viscosity

    State vector: u.
    Boundary conditions: u = 0 at both walls; x (and y) periodic, without a mean pressure gradient.
    The model needs bounded=True and a height Lz = 2. z runs from -1 to 1, as in the papers; in the
    other models of DECS it starts at 0.

    Directions: here z points from wall to wall and y is the spanwise direction. Papers on plane
    Couette flow, and Channelflow, call these y and z.
    """

    def __init__(self, params, sizes, bounds, bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (decs/physics/base.py)."""
        if not bounded or bounds[-1] != 2:
            raise ValueError("PlaneCouette needs bounded=True and the height Lz = 2.")
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinates, the distributor and the bases (self.bases) of the 2-D or 3-D box."""
        names = ('x', 'z') if self.dim == 2 else ('x', 'y', 'z')
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.CartesianCoordinates(*names)
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        kinds = [de.RealFourier]*(self.dim - 1) + [de.ChebyshevT]
        ends = [(0, L) for L in self.bounds[:-1]] + [(-1, 1)]
        self.bases = tuple(kind(self.coords[name], size=N, bounds=end, dealias=self.dealias)
                           for kind, name, N, end in zip(kinds, names, self.sizes, ends))

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=self.bases[:-1])
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=self.bases[:-1])

        unit_vectors = self.coords.unit_vector_fields(self.dist)
        ex, ez = unit_vectors[0], unit_vectors[-1]

        # lift(tau) adds a tau term to the highest Chebyshev mode. With a tau term inside the gradient the
        # equations contain first derivatives in z only
        lift_basis = self.bases[-1].derivative_basis(1)
        lift = lambda A: de.Lift(A, lift_basis, -1)
        grad_u = de.grad(self.u) + ez*lift(tau_u1)

        # Stored as a field so that set_param can change it in place
        self.Re_param = self.dist.Field(name='Re_param'); self.Re_param['g'] = self.params['Re']

        # Laminar flow
        z, = self.dist.local_grids(self.bases[-1])
        baru = self.dist.Field(name='baru', bases=self.bases[-1]); baru['g'] = z
        self.shear_velocity = baru*ex

        # Names used in the equation strings
        ns = {'Re': self.Re_param, 'baru': baru, 'ex': ex, 'w': self.u @ ez, 'lift': lift,
              'grad_u': grad_u, 'lap_u': de.div(grad_u),
              'dx': lambda A: de.Differentiate(A, self.coords['x'])}
        self.ivp_problem = de.IVP([self.p, self.u, tau_p, tau_u1, tau_u2], namespace=ns)
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum. The nonlinear term uses the plain grad, not grad_u: that one contains a tau term, which
        # is not part of the state
        self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*ex + grad(p) - (1/Re)*lap_u + lift(tau_u2) = - u@grad(u)")
        # Walls: no slip
        self.ivp_problem.add_equation("u(z='left') = 0")
        self.ivp_problem.add_equation("u(z='right') = 0")

    def get_flow_properties(self):
        """Values for the current state, defined as in Gibson, Halcrow & Cvitanovic (2009); {name: float}.
        Under MPI only process 0 gets them, the others get an empty dictionary.

            norm   sqrt(<|u|^2>), the size of the deviation from the laminar flow; <.> is the volume average
            E      1/2 <|U|^2>, the kinetic energy of the total flow U = baru ex + u (laminar: 1/6)
            D      <|curl U|^2>, the dissipation rate (laminar: 1)
            I      shear at the walls, the energy input (laminar: 1). I = D for an equilibrium
        """
        unit_vectors = self.coords.unit_vector_fields(self.dist)
        ex, ez = unit_vectors[0], unit_vectors[-1]
        ux = self.u @ ex
        U = self.u + self.shear_velocity
        h_mean = lambda A: de.Average(A, tuple(self.coords.names[:-1]))
        shear = h_mean(de.Differentiate(ux, self.coords['z']))
        grad_U = de.grad(U)
        # <|curl U|^2> = <|grad U|^2> - <trace(grad U . grad U)>; the last term is zero between no-slip walls
        operators = {'norm': np.sqrt(de.Average(self.u @ self.u)),
                     'E': 0.5*de.Average(U @ U),
                     'D': de.Average(sum((grad_U @ e) @ (grad_U @ e) for e in unit_vectors)),
                     'I': 1 + 0.5*(shear(z=-1) + shear(z=1))}
        values = {name: op.evaluate()['g'].real for name, op in operators.items()}
        return {name: float(v.item()) for name, v in values.items()} if self.dist.comm.rank == 0 else {}
