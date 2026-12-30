"""
Shared base class of all double-diffusive models: flows driven by temperature and salinity.

It creates what these models have in common: the domain, the fields and the output. The equations are
in the classes that build on it:

    salt_finger.py          SaltFinger
    salt_finger_fraser.py   SaltFingerFraser
    thermohaline_shear.py   ThermohalineShear
    double_diffusion.py     four models that are not validated yet

To write a new model of this kind, see docs/new_problem.md.
"""
import dedalus.public as de
import numpy as np
from .base import FluidModel


class DoubleDiffusion(FluidModel):
    """Domain, fields and output of a double-diffusive model. It has no equations of its own.

    Fields, all of them deviations from a base state that each model defines:
        u    velocity: (ux, uz) in 2-D, (ux, uy, uz) in 3-D
        te   temperature
        sa   salinity
        p    pressure
    State vector (self.fields), in this order: u, te, sa. The pressure is not part of it, because the
    other fields determine it.

    Domain: x (and y in 3-D) is periodic. z runs from 0 to Lz, and is periodic (bounded=False, Fourier)
    or has walls at both ends (bounded=True, Chebyshev).

    A model that builds on this class must write
        build_ivp_problem()   the equations
        _diagnostics()        the flow properties
    and may write set_snapshots and build_evp_problem.

    Tau terms. The models add unknowns named tau_p, tau_u, ... to their equations. Dedalus needs as many
    unknowns as equations, so each boundary condition or integral condition comes with one tau unknown. In
    a periodic box they are constants: tau_u absorbs the mean of the momentum equation, which leaves room
    for the condition integ(u) = 0. Between walls they enter through lift(...), which adds them to the
    highest Chebyshev mode only. The class docstrings leave them out of the equations.
    """

    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        """Same arguments as FluidModel (physics/base.py)."""
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        # the fields, created in build_fields (*_eq: base state of the eigenvalue problem)
        self.p = None
        self.u = None
        self.te = None
        self.sa = None
        self.u_eq = None
        self.te_eq = None
        self.sa_eq = None
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinates, the distributor and the bases (self.bases) of the 2-D or 3-D box."""
        if self.dim == 2:
            Nx, Nz = self.sizes
            Lx, Lz = self.bounds
        elif self.dim == 3:
            Nx, Ny, Nz = self.sizes
            Lx, Ly, Lz = self.bounds
        else:
            raise ValueError("Sizes and bounds must be length 2 or 3.")
        self.comm.Barrier()
        # Create the coordinates and the distributor only once. This function runs again when set_param
        # changes the box, and each new distributor would leak MPI communicators.
        if self.dist is None:
            if self.dim == 2:
                self.coords = de.CartesianCoordinates('x', 'z')
            else:
                self.coords = de.CartesianCoordinates('x', 'y', 'z')
            dtype = np.float64 if not self._complex else np.complex128
            self.dist = de.Distributor(self.coords, dtype=dtype, comm=self.comm)

        # x: always periodic
        self.x_basis = None
        if not self._complex:
            self.x_basis = de.RealFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        else:
            self.x_basis = de.ComplexFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)

        # y: only in 3-D, always periodic
        if self.dim == 3:
            self.y_basis = None
            if not self._complex:
                self.y_basis = de.RealFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)
            else:
                self.y_basis = de.ComplexFourier(
                    self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)

        # z: walls or periodic
        self.z_basis = None
        if self.bounded:
            self.z_basis = de.ChebyshevT(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            if not self._complex:
                self.z_basis = de.RealFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
            else:
                self.z_basis = de.ComplexFourier(
                    self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)

        self.bases = None
        if self.dim == 2:
            self.bases = (self.x_basis, self.z_basis)
        else:
            self.bases = (self.x_basis, self.y_basis, self.z_basis)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields. The fields *_eq hold the
        base state of an eigenvalue problem (build_evp_problem)."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.u_eq = self.dist.VectorField(self.coords, name='u_eq', bases=self.bases)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.te_eq = self.dist.Field(name='te_eq', bases=self.bases)
        self.sa = self.dist.Field(name='sa', bases=self.bases)
        self.sa_eq = self.dist.Field(name='sa_eq', bases=self.bases)
        self.fields = [self.u, self.te, self.sa]              # order of the state vector
        self.eq_fields = [self.u_eq, self.te_eq, self.sa_eq]  # same order

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save horizontal averages (profiles in z) every sim_dt time units, in <odir>/meanprofiles."""
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        meanprofiles = solver.evaluator.add_file_handler(
            self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u), name='u')    # horizontally averaged velocity
        meanprofiles.add_task(h_mean(self.te), name='te')  # horizontally averaged temperature
        meanprofiles.add_task(h_mean(self.sa), name='sa')  # horizontally averaged salinity

    def _diagnostics(self):
        """Flow properties {name: operator} of the model, each a single number. Used for both the
        solver output (get_flow_properties) and the simulation output (set_flowproperties)."""
        raise NotImplementedError

    def _grad_u2(self):
        """|grad u|^2: the sum of the squares of all velocity derivatives, as an operator."""
        grad_u = de.grad(self.u)
        return sum(de.dot(grad_u @ e, grad_u @ e) for e in self.coords.unit_vector_fields(self.dist))

    def get_flow_properties(self):
        """Values of the flow properties for the current state: {name: float}. Under MPI only process 0
        gets them, the others get an empty dictionary."""
        vals = {k: op.evaluate()['g'].real for k, op in self._diagnostics().items()}
        if self.dist.comm.rank == 0:
            return {k: float(v.item()) for k, v in vals.items()}
        else:
            return {}

    def set_flowproperties(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the flow properties every sim_dt time units, in the folder <odir>/flowproperties."""
        flowproperties = solver.evaluator.add_file_handler(
            self.odir+'flowproperties', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        for name, op in self._diagnostics().items():
            flowproperties.add_task(op, name=name)
