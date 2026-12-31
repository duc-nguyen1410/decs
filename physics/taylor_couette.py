"""
Taylor-Couette flow: a fluid between two cylinders that turn about the same axis.

This is the round version of plane Couette flow, and the first model of DECS that is not in a box.
For now the flow does not vary along the axis of the cylinders (2-D): a fluid between two circles.
"""
import numpy as np
import dedalus.public as de

from .base import FluidModel


class TaylorCouette(FluidModel):
    """Flow between the circles r = r_i and r = r_o, which turn with the speeds Re_i and Re_o.

    Units: the width of the gap d = r_o - r_i, the time d^2/nu and the speed nu/d, with nu the viscosity.
    The laminar flow goes along the circles:

        V(r) = A r + B/r,   with V(r_i) = Re_i and V(r_o) = Re_o

    The field u is the deviation from it, so u = 0 is the laminar flow:

        div(u) = 0
        dt(u) + V.grad(u) + u.grad(V) + u.grad(u) = -grad(p) + lap(u)

    Parameters (params):
        Re_i     Reynolds number of the inner circle: its speed * d / nu
        Re_o     the same for the outer circle; negative if it turns the other way
        eta      radius ratio r_i/r_o, between 0 and 1. It fixes the grid, so set_param cannot change it

    State vector: u = (u_phi, u_r), on a grid with the angle phi first and the radius r second.
    Boundary conditions: u = 0 at both circles.
    sizes = (number of angles, number of radii) and bounds = (2*pi, 1), the full circle and the gap.

    Turns: a wave that turns about the centre is searched like a travelling wave in x, with
    Rxsearch=True. The shift ax is then the part of a full turn made in the time Tp, and the wave speed
    cx = 2*pi*ax/Tp in the output is an angular velocity.
    """

    rebuild_params = ('Re_i', 'Re_o')      # they set the laminar flow

    def __init__(self, params, sizes, bounds=(2*np.pi, 1.0), bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (physics/base.py)."""
        if len(sizes) != 2 or not bounded or not np.allclose(bounds, (2*np.pi, 1)):
            raise ValueError("TaylorCouette needs two sizes, bounds=(2*pi, 1) and bounded=True.")
        eta = params['eta']
        self.r_i, self.r_o = eta/(1 - eta), 1/(1 - eta)
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def set_param(self, name, value):
        """As in FluidModel; the size of the domain is fixed by eta and cannot be changed."""
        if name in ('eta', 'Lx', 'Ly', 'Lz', 'Aspect'):
            raise ValueError(f"TaylorCouette cannot change {name}: build a new model instead.")
        super().set_param(name, value)

    def create_domain(self):
        """Create the coordinates, the distributor and the basis. One basis covers both directions."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.PolarCoordinates('phi', 'r')
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = (de.AnnulusBasis(self.coords, shape=self.sizes, radii=(self.r_i, self.r_o),
                                      dealias=self.dealias, dtype=np.float64),)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]

    def laminar_flow(self, r):
        """The speed V(r) of the laminar flow along the circles."""
        Re_i, Re_o, r_i, r_o = self.params['Re_i'], self.params['Re_o'], self.r_i, self.r_o
        A = (Re_o*r_o - Re_i*r_i)/(r_o**2 - r_i**2)
        B = (Re_i*r_o - Re_o*r_i)*r_i*r_o/(r_o**2 - r_i**2)
        return A*r + B/r

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        annulus, = self.bases
        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=annulus.outer_edge)
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=annulus.outer_edge)

        # lift(tau) adds a tau term to the highest polynomial in r. The tau term inside the gradient is
        # needed: with lap(u) and two tau terms in the momentum equation instead, the equations of the
        # mean over phi are singular, and a simulation ends in nan
        r = self.dist.local_grids(annulus)[1]
        rvec = self.dist.VectorField(self.coords, name='rvec', bases=annulus.radial_basis); rvec['g'][1] = r
        lift_basis = annulus.derivative_basis(1)
        lift = lambda A: de.Lift(A, lift_basis, -1)
        grad_u = de.grad(self.u) + rvec*lift(tau_u1)

        # Laminar flow, a vector along phi
        V = self.dist.VectorField(self.coords, name='V', bases=annulus.radial_basis)
        V['g'][0] = self.laminar_flow(r)
        # The same flow on the full grid: Dedalus cannot always add a field of r alone to one of phi and r
        self.shear_velocity = self.dist.VectorField(self.coords, name='laminar', bases=self.bases)
        self.shear_velocity['g'][0] = self.laminar_flow(r)

        # Names used in the equation strings
        ns = {'V': V, 'lift': lift, 'grad_u': grad_u}
        self.ivp_problem = de.IVP([self.p, self.u, tau_p, tau_u1, tau_u2], namespace=ns)
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum. The nonlinear term uses the plain grad, not grad_u: that one contains a tau term, which
        # is not part of the state
        self.ivp_problem.add_equation(
            "dt(u) + V@grad(u) + u@grad(V) + grad(p) - div(grad_u) + lift(tau_u2) = - u@grad(u)")
        # Circles: no slip
        self.ivp_problem.add_equation(f"u(r={self.r_i!r}) = 0")
        self.ivp_problem.add_equation(f"u(r={self.r_o!r}) = 0")

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary. <.> is the average over the area.

            norm   sqrt(<|u|^2>), the size of the deviation from the laminar flow
            E      1/2 <|U|^2>, the kinetic energy of the total flow U = V + u
        """
        U = self.u + self.shear_velocity
        operators = {'norm': np.sqrt(de.Average(self.u @ self.u)), 'E': 0.5*de.Average(U @ U)}
        values = {}
        for name, operator in operators.items():
            value = operator.evaluate()
            value.change_scales(1)
            values[name] = float(value.allgather_data('g').real.ravel()[0])
        return values if self.dist.comm.rank == 0 else {}
