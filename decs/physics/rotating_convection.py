"""
Convection in a rotating spherical shell and in a rotating ball, as in the core of a planet.

Both classes follow a benchmark that many groups have computed: ShellConvection the case 0 of Christensen et
al. (2001), BallConvection the benchmark 1 of Marti et al. (2014). In both, the solution is a wave that turns
slowly about the axis. docs/rotating_convection.md compares the models with the published numbers.
"""
import numpy as np
import dedalus.public as de

from .base import FluidModel


class RotatingConvection(FluidModel):
    """What the shell and the ball share. A subclass gives the domain, and the equations with their walls.

    State vector: the velocity u = (u_phi, u_theta, u_r) and te, the deviation of the temperature from the
    state of rest. phi is the longitude, theta the angle from the north pole, r the radius.
    sizes = (Nphi, Ntheta, Nr), with Nphi = 2*Ntheta.

    Waves that turn about the axis: solver.solve(x, Tp, turn=...). In the output, the turn is called ax, and
    cx is the angular velocity.
    """

    rebuild_params = ('E', 'Ra', 'Pr')

    def __init__(self, params, sizes, bounds=(2*np.pi, np.pi, 1.0), bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (decs/physics/base.py)."""
        if len(sizes) != 3 or not bounded:
            raise ValueError(f"{type(self).__name__} needs three sizes and bounded=True.")
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinates, the distributor and the basis. One basis covers all three directions."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.SphericalCoordinates('phi', 'theta', 'r')
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = (self.make_basis(),)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.fields = [self.u, self.te]

    def _known_vectors(self, gravity):
        """The unit vector ez along the axis of rotation, the vector rvec from the centre, and gravity*rvec."""
        basis, = self.bases
        _, theta, r = self.dist.local_grids(basis)
        ez = self.dist.VectorField(self.coords, name='ez', bases=basis)
        ez['g'][1], ez['g'][2] = -np.sin(theta), np.cos(theta)
        rvec = self.dist.VectorField(self.coords, name='rvec', bases=basis.radial_basis)
        rvec['g'][2] = r
        g = self.dist.VectorField(self.coords, name='g', bases=basis.radial_basis)
        g['g'][2] = gravity*r
        return ez, rvec, g


class ShellConvection(RotatingConvection):
    """Convection between two spheres that rotate together. The inner one is warm, the outer one is cold.

    Units of Christensen et al. (2001): the thickness d of the shell, the time d^2/nu, the speed nu/d and the
    temperature difference. ez is the axis of rotation, T = T0(r) + te the temperature, T0 that at rest:

        div(u) = 0
        E (dt(u) + u.grad(u) - lap(u)) + 2 ez x u = -grad(p) + Ra (r/r_o) T er
        dt(T) + u.grad(T) = lap(T)/Pr,              T0 = r_i r_o/r - r_i

    Parameters (params):
        E     Ekman number nu/(Omega d^2), small if the rotation is fast
        Ra    Rayleigh number (gravity)(expansion)(temperature difference) d/(nu Omega)
        Pr    Prandtl number nu/kappa
        eta   radius ratio r_i/r_o (default 0.35). It fixes the grid, so set_param cannot change it

    Boundary conditions: u = 0 and te = 0 at both spheres.
    """

    def make_basis(self):
        eta = self.params.get('eta', 0.35)
        self.r_i, self.r_o = eta/(1 - eta), 1/(1 - eta)
        return de.ShellBasis(self.coords, shape=self.sizes, radii=(self.r_i, self.r_o), dealias=self.dealias,
                             dtype=np.float64)

    def temperature_at_rest(self, r):
        """T0(r): 1 at the inner and 0 at the outer sphere."""
        return self.r_i*self.r_o/r - self.r_i

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        shell, = self.bases
        E, Ra, Pr = (self.params[name] for name in ('E', 'Ra', 'Pr'))
        ez, rvec, gravity = self._known_vectors(Ra/E/self.r_o)
        grad_T0 = self.dist.VectorField(self.coords, name='grad_T0', bases=shell.radial_basis)
        grad_T0['g'][2] = -self.r_i*self.r_o/self.dist.local_grids(shell)[2]**2

        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        sphere = shell.outer_surface
        tau_p = self.dist.Field(name='tau_p')
        tau_u1, tau_u2 = [self.dist.VectorField(self.coords, name=n, bases=sphere) for n in ('tau_u1', 'tau_u2')]
        tau_t1, tau_t2 = [self.dist.Field(name=n, bases=sphere) for n in ('tau_t1', 'tau_t2')]
        lift = lambda A: de.Lift(A, shell.derivative_basis(1), -1)

        # Names used in the equation strings
        ns = {'ez': ez, 'gravity': gravity, 'grad_T0': grad_T0, 'lift': lift, 'kappa': 1/Pr,
              'coriolis': 2/E, 'grad_u': de.grad(self.u) + rvec*lift(tau_u1),
              'grad_te': de.grad(self.te) + rvec*lift(tau_t1)}
        self.ivp_problem = de.IVP([self.p, self.u, self.te, tau_p, tau_u1, tau_u2, tau_t1, tau_t2], namespace=ns)
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # p stands for the pressure over E, without the part that balances T0
        self.ivp_problem.add_equation("dt(u) - div(grad_u) + grad(p) - gravity*te + lift(tau_u2)"
                                      " = - u@grad(u) - coriolis*cross(ez, u)")
        self.ivp_problem.add_equation("dt(te) + u@grad_T0 - kappa*div(grad_te) + lift(tau_t2) = - u@grad(te)")
        for r in (self.r_i, self.r_o):
            self.ivp_problem.add_equation(f"u(r={r!r}) = 0")
            self.ivp_problem.add_equation(f"te(r={r!r}) = 0")

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary.

            Ekin   1/2 <|u|^2>, the kinetic energy per volume, with <.> the volume average
        """
        values = {'Ekin': 0.5*self._volume_average(self.u@self.u)}
        return values if self.dist.comm.rank == 0 else {}


class BallConvection(RotatingConvection):
    """Convection in a full sphere that rotates and is heated everywhere inside.

    Units of Marti et al. (2014): the radius r_o, the time r_o^2/nu, and the speed nu/r_o. ez is the axis of
    rotation, T = T0(r) + te the temperature, T0 that at rest:

        div(u) = 0
        E (dt(u) + u.grad(u) - lap(u)) + ez x u = -grad(p) + Ra T r er
        Pr (dt(T) + u.grad(T)) = lap(T) + 3,        T0 = (1 - r^2)/2

    Parameters (params):
        E     Ekman number nu/(2 Omega r_o^2)
        Ra    modified Rayleigh number (gravity)(expansion)(temperature gradient) r_o^3/(2 Omega kappa)
        Pr    Prandtl number nu/kappa

    Boundary conditions at r = 1: no flow through the wall, no friction (stress-free), te = 0.
    """

    def make_basis(self):
        return de.BallBasis(self.coords, shape=self.sizes, radius=1, dealias=self.dealias, dtype=np.float64)

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        ball, = self.bases
        E, Ra, Pr = (self.params[name] for name in ('E', 'Ra', 'Pr'))
        ez, rvec, gravity = self._known_vectors(Ra/E)
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u', bases=ball.surface)
        tau_t = self.dist.Field(name='tau_t', bases=ball.surface)
        lift = lambda A: de.Lift(A, ball, -1)
        strain = de.grad(self.u) + de.trans(de.grad(self.u))

        # Names used in the equation strings
        ns = {'ez': ez, 'rvec': rvec, 'gravity': gravity, 'coriolis': 1/E, 'kappa': 1/Pr, 'lift': lift,
              'friction': de.angular(de.radial(strain(r=1), index=1))}
        self.ivp_problem = de.IVP([self.p, self.u, self.te, tau_p, tau_u, tau_t], namespace=ns)
        self.ivp_problem.add_equation("div(u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # p stands for the pressure over E, without the part that balances T0
        self.ivp_problem.add_equation("dt(u) - lap(u) + grad(p) - gravity*te + lift(tau_u)"
                                      " = - u@grad(u) - coriolis*cross(ez, u)")
        self.ivp_problem.add_equation("dt(te) - rvec@u - kappa*lap(te) + lift(tau_t) = - u@grad(te)")
        self.ivp_problem.add_equation("radial(u(r=1)) = 0")
        self.ivp_problem.add_equation("friction = 0")
        self.ivp_problem.add_equation("te(r=1) = 0")

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary.

            Ekin   1/2 (integral of |u|^2), the kinetic energy of the whole ball
        """
        values = {'Ekin': 0.5*self._volume_average(self.u@self.u)*4*np.pi/3}
        return values if self.dist.comm.rank == 0 else {}
