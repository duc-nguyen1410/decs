"""
Taylor-Couette flow: a fluid between two cylinders that turn about the same axis.

This is the round version of plane Couette flow, and the first model of DECS that is not in a box.
In 2-D the flow does not vary along the axis: a fluid between two circles. In 3-D the cylinders are
periodic along the axis, and the flow has its famous solutions: Taylor vortices and wavy vortices.
"""
import numpy as np
import dedalus.public as de

from .base import FluidModel


class TaylorCouette(FluidModel):
    """Flow between the cylinders r = r_i and r = r_o, which turn with the speeds Re_i and Re_o.

    Units: the width of the gap d = r_o - r_i, the time d^2/nu and the speed nu/d, with nu the viscosity.
    The laminar flow goes along the circles:

        V(r) = A r + B/r,   with V(r_i) = Re_i and V(r_o) = Re_o

    The field u is the deviation from it, so u = 0 is the laminar flow:

        div(u) = 0
        dt(u) + V.grad(u) + u.grad(V) + u.grad(u) = -grad(p) + lap(u)

    Parameters (params):
        Re_i     Reynolds number of the inner cylinder: its speed * d / nu
        Re_o     the same for the outer cylinder; negative if it turns the other way
        eta      radius ratio r_i/r_o, between 0 and 1. It fixes the grid, so set_param cannot change it

    The grid, with the angle phi and the radius r:

              directions     sizes             bounds
        2-D   phi, r         (Nphi, Nr)        (2*pi, 1), the default
        3-D   z, phi, r      (Nz, Nphi, Nr)    (Lz, 2*pi, 1), with Lz the length along the axis

    State vector: the components of u in the order of the directions, (u_phi, u_r) or (u_z, u_phi, u_r).
    Boundary conditions: u = 0 at both cylinders, periodic along z.

    The solver calls the first direction x, the second y (3-D only) and the last z:

              turn about the axis        shift along the axis
        2-D   ax, Rxsearch, sx           -
        3-D   ay, Rysearch, sy           ax, Rxsearch, sx

    A wave that turns is searched like a travelling wave. The shift is then the part of a full turn made
    in the time Tp, and the wave speed in the output, e.g. cy = 2*pi*ay/Tp, is an angular velocity.
    """

    rebuild_params = ('Re_i', 'Re_o')      # they set the laminar flow

    def __init__(self, params, sizes, bounds=(2*np.pi, 1.0), bounded=True, dealias=3/2, comm=None):
        """Same arguments as FluidModel (physics/base.py)."""
        if len(sizes) != len(bounds) or not bounded or not np.allclose(bounds[-2:], (2*np.pi, 1)):
            raise ValueError("TaylorCouette needs bounded=True and bounds=(2*pi, 1) in 2-D, "
                             "(Lz, 2*pi, 1) in 3-D.")
        eta = params['eta']
        self.r_i, self.r_o = eta/(1 - eta), 1/(1 - eta)
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def set_param(self, name, value):
        """As in FluidModel. Of the domain, only the length along the axis can be changed, in 3-D. It is
        'Lx', because the axis is the first direction."""
        if name in ('eta', 'Ly', 'Lz', 'Aspect') or (name == 'Lx' and self.dim == 2):
            raise ValueError(f"TaylorCouette cannot change {name}: build a new model instead.")
        super().set_param(name, value)

    def create_domain(self):
        """Create the coordinates, the distributor and the bases. One basis covers both phi and r."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            polar = de.PolarCoordinates('phi', 'r')
            self.coords = polar if self.dim == 2 else de.DirectProduct(de.Coordinate('z'), polar)
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
            self.polar, self.axis = polar, self.coords.coords[0]
        annulus = de.AnnulusBasis(self.polar, shape=self.sizes[-2:], radii=(self.r_i, self.r_o),
                                  dealias=self.dealias, dtype=np.float64)
        self.bases = (annulus,)
        if self.dim == 3:
            self.bases = (de.RealFourier(self.axis, size=self.sizes[0], bounds=(0, self.bounds[0]),
                                         dealias=self.dealias), annulus)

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
        annulus = self.bases[-1]
        circle = (*self.bases[:-1], annulus.outer_edge)      # a cylinder r = const.
        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=circle)
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=circle)

        # lift(tau) adds a tau term to the highest polynomial in r. The tau term inside the gradient is
        # needed: with lap(u) and two tau terms in the momentum equation instead, the equations of the
        # mean over phi are singular, and a simulation ends in nan
        r = self.dist.local_grids(*self.bases)[-1]
        rvec = self.dist.VectorField(self.coords, name='rvec', bases=annulus.radial_basis); rvec['g'][-1] = r
        lift_basis = annulus.derivative_basis(1)
        lift = lambda A: de.Lift(A, lift_basis, -1)
        grad_u = de.grad(self.u) + rvec*lift(tau_u1)

        # Laminar flow, a vector along phi
        V = self.dist.VectorField(self.coords, name='V', bases=annulus.radial_basis)
        V['g'][-2] = self.laminar_flow(r)          # components (..., phi, r)
        # The same flow on the full grid: Dedalus cannot always add a field of r alone to one of phi and r
        self.shear_velocity = self.dist.VectorField(self.coords, name='laminar', bases=self.bases)
        self.shear_velocity['g'][-2] = self.laminar_flow(r)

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
        # Cylinders: no slip
        self.ivp_problem.add_equation(f"u(r={self.r_i!r}) = 0")
        self.ivp_problem.add_equation(f"u(r={self.r_o!r}) = 0")

    def get_flow_properties(self):
        """Values for the current state; {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary. <.> is the average over the domain.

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
