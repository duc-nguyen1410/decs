"""
Flow on the surface of a sphere, driven by a steady force that makes jets along the circles of latitude.

This is the Kolmogorov flow of a sphere, and a simple model of the winds of a planet. It is two-dimensional,
so it is cheap. docs/sphere_flow.md compares the model with published numbers.
"""
import numpy as np
import dedalus.public as de
from numpy.polynomial import legendre

from .base import FluidModel


class SphereFlow(FluidModel):
    """Two-dimensional flow on a sphere of radius 1 with jets, as in Sasaki, Takehiro & Yamada (2015).

    The force makes a zonal flow U (along the circles of latitude) with l jets, which is a solution for every
    Re. The field u is the deviation from it; the whole velocity is U + u:

        div(u) = 0
        dt(u) + U.grad(u) + u.grad(U) + u.grad(u) + 2 Omega mu er x u = -grad(p) + (lap(u) + u)/Re

    mu is the sine of the latitude, er the direction away from the centre. The term u next to lap(u) belongs to
    the viscosity on a sphere: with it a rigid rotation is not damped. The vorticity of U is the spherical
    harmonic Y_l(mu), scaled so that the average of Y_l^2 over the sphere is 1.

    Parameters (params):
        Re      Reynolds number
        Omega   speed of rotation of the sphere (default 0)
        jets    l, the number of jets (default 3)

    State vector: u = (u_phi, u_theta), the deviation from the zonal flow. phi is the longitude; theta is the angle from the
    north pole, so u_theta > 0 is a wind to the south.
    sizes = (Nphi, Ntheta), with Nphi = 2*Ntheta. There are no walls.

    Waves that travel along the circles of latitude: solver.solve(x, Tp, turn=...). In the output, the turn
    is called ax, and cx is the angular velocity. Symmetry(sz=-1) is the mirror at the equator.
    """

    rebuild_params = ('Re', 'Omega')

    def __init__(self, params, sizes, bounds=(2*np.pi, np.pi), bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (decs/physics/base.py)."""
        if len(sizes) != 2 or not bounded:
            raise ValueError("SphereFlow needs two sizes and bounded=True.")
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinates, the distributor and the basis. One basis covers both directions."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.S2Coordinates('phi', 'theta')
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = (de.SphereBasis(self.coords, shape=self.sizes, radius=1, dealias=self.dealias,
                                     dtype=np.float64),)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]

    def zonal_flow(self, theta):
        """Speed along phi of the steady flow with l jets: cos(latitude)*Y_l'(mu)/(l(l+1))."""
        jets = self.params.get('jets', 3)
        mu = np.cos(theta)
        slope = legendre.legval(mu, legendre.legder([0]*jets + [np.sqrt(2*jets + 1)]))
        return np.sin(theta)*slope/(jets*(jets + 1))

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        U = self.dist.VectorField(self.coords, name='U', bases=self.bases)
        U['g'][0] = self.zonal_flow(self.dist.local_grids(*self.bases)[1])
        self.shear_velocity = U
        tau_p = self.dist.Field(name='tau_p')       # makes room for the free constant of p

        # Names used in the equation strings. skew turns a vector by 90 degrees, MulCosine multiplies by mu
        ns = {'nu': 1/self.params['Re'], 'Omega': self.params.get('Omega', 0), 'U': U,
              'zcross': lambda A: de.MulCosine(de.skew(A))}
        self.ivp_problem = de.IVP([self.p, self.u, tau_p], namespace=ns)
        self.ivp_problem.add_equation("div(u) + tau_p = 0")
        self.ivp_problem.add_equation("ave(p) = 0")
        self.ivp_problem.add_equation(
            "dt(u) + 2*Omega*zcross(u) + grad(p) - nu*(lap(u) + u) = - U@grad(u) - u@grad(U) - u@grad(u)")

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary. <.> is the average over the sphere.

            norm         size of the deviation from the zonal flow, sqrt(<|u|^2>)
            E            1/2 <|U + u|^2>, the kinetic energy
            vorticity2   <vorticity^2> of the whole flow; 1 for the zonal flow
        """
        flow = self.shear_velocity + self.u
        vorticity = -de.div(de.skew(flow))
        values = {'norm': np.sqrt(self._volume_average(self.u@self.u)),
                  'E': 0.5*self._volume_average(flow@flow), 'vorticity2': self._volume_average(vorticity**2)}
        return values if self.dist.comm.rank == 0 else {}
