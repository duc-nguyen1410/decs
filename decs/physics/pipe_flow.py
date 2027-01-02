"""
Pipe flow: a fluid pushed through a round pipe (Hagen-Poiseuille flow).

The second famous flow for exact solutions, after plane Couette flow. The domain is a disk, repeated
periodically along the axis. docs/pipe_flow.md compares the model with published numbers.
"""
import numpy as np
import dedalus.public as de

from .base import FluidModel


class PipeFlow(FluidModel):
    """Flow through a pipe of radius 1 with a constant flow rate.

    Units: the radius a of the pipe and the speed U of the laminar flow on the axis. The laminar flow is
    W(r) = 1 - r^2 along z, with the mean speed U/2. The field u is the deviation from it:

        div(u) = 0,   <u_z> = 0
        dt(u) + W.grad(u) + u.grad(W) + u.grad(u) = -grad(p) + push(t) ez + lap(u)/Re

    <.> is the volume average. push(t) is the extra pressure gradient that keeps the flow rate constant.

    Parameters (params):
        Re     Reynolds number a U/nu, which is the same as (mean speed)(diameter)/nu

    Many papers use the diameter D and the mean speed U_m = U/2 as units. Then a speed is twice ours, a time
    is a quarter of ours, and a growth rate is four times ours.

    State vector: u = (u_z, u_phi, u_r) on a grid with the directions z, phi, r.
    Boundary conditions: u = 0 at the wall r = 1, periodic along z.
    sizes = (Nz, Nphi, Nr), bounds = (Lz, 2*pi, 1) with Lz the length of the pipe.

    Waves: solver.solve(x, Tp, Rzsearch=True, az=...) for a wave that moves along the pipe, and
    solver.solve(x, Tp, turn=...) for one that turns about the axis.
    """

    rebuild_params = ('Re',)

    def __init__(self, params, sizes, bounds, bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (decs/physics/base.py)."""
        if len(sizes) != 3 or not bounded or not np.allclose(bounds[1:], (2*np.pi, 1)):
            raise ValueError("PipeFlow needs three sizes, bounds=(Lz, 2*pi, 1) and bounded=True.")
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinates, the distributor and the bases. Dedalus needs z before the disk."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.axis, self.polar = de.Coordinate('z'), de.PolarCoordinates('phi', 'r')
            self.coords = de.DirectProduct(self.axis, self.polar)
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = (de.RealFourier(self.axis, size=self.sizes[0], bounds=(0, self.bounds[0]), dealias=self.dealias),
                      de.DiskBasis(self.polar, shape=self.sizes[1:], radius=1, dealias=self.dealias, dtype=np.float64))

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.ez = self.dist.VectorField(self.coords, name='ez')      # unit vector along the pipe
        self.ez['g'][0] = 1
        self.fields = [self.u]

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        waves, disk = self.bases
        # Tau terms: extra unknowns that make room for the wall condition and for the free constant of p
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u', bases=(waves, disk.edge))
        lift = lambda A: de.Lift(A, disk, -1)

        # Laminar flow, a vector along z
        r = self.dist.local_grids(*self.bases)[-1]
        W = self.dist.VectorField(self.coords, name='W', bases=disk.radial_basis)
        W['g'][0] = 1 - r**2
        # Dedalus cannot multiply an unknown number by a vector on a cylinder. So the push is also stored as a
        # field, equal to the number everywhere, and the vector gets a radial basis
        push = self.dist.Field(name='push')
        push_field = self.dist.Field(name='push_field', bases=self.bases)
        push_direction = self.dist.VectorField(self.coords, name='push_direction', bases=disk.radial_basis)
        push_direction['g'][0] = 1
        self.shear_velocity = self.dist.VectorField(self.coords, name='laminar', bases=self.bases)
        self.shear_velocity['g'][0] = 1 - r**2

        # Names used in the equation strings
        ns = {'W': W, 'lift': lift, 'nu': 1/self.params['Re'], 'ez': self.ez,
              'push_direction': push_direction}
        self.ivp_problem = de.IVP([self.p, self.u, tau_p, tau_u, push, push_field], namespace=ns)
        self.ivp_problem.add_equation("div(u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        self.ivp_problem.add_equation("integ(u@ez) = 0")
        self.ivp_problem.add_equation("push_field - push = 0")
        self.ivp_problem.add_equation(
            "dt(u) + W@grad(u) + u@grad(W) + grad(p) - push_direction*push_field - nu*lap(u) + lift(tau_u) = - u@grad(u)")
        self.ivp_problem.add_equation("u(r=1) = 0")

    def cross_flow_energy(self, x=None):
        """Energy of the flow across the pipe, 1/2 <u_r^2 + u_phi^2>. x=None uses the current fields (see
        FluidModel.cross_flow_energy)."""
        if x is not None:
            self.set_state(x)
        u = self.u.copy()
        return 0.5*self._volume_average(u@u - (u@self.ez)**2)

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary.

            norm   size of the deviation from the laminar flow, sqrt(<|u|^2>)
            E      kinetic energy of the whole flow, divided by that of the laminar flow
            D      dissipation of the whole flow, divided by that of the laminar flow. For a steady flow or a
                   travelling wave it is also the pressure gradient divided by the laminar one
        """
        flow = self.u + self.shear_velocity
        gradient = de.grad(self.u)      # its average with grad(W) is zero, because the flow rate is fixed
        values = {'norm': np.sqrt(self._volume_average(self.u@self.u)),
                  'E': self._volume_average(flow@flow)/(1/3),                 # <W^2> = 1/3
                  'D': 1 + self._volume_average(de.trace(gradient@de.trans(gradient)))/2}      # <|grad W|^2> = 2
        return values if self.dist.comm.rank == 0 else {}
