"""
DoubleDiffusion: shared base class for all double-diffusive models
(temperature + salinity): domain, fields and preview.
"""
import dedalus.public as de
import numpy as np
from .base import FluidModel 


class DoubleDiffusion(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        # Call the FluidModel __init__ first
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        # Add additional fields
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
        """ Creates a 2D or 3D domain/bases in the model """
        if self.dim == 2:
            Nx, Nz = self.sizes
            Lx, Lz = self.bounds
        elif self.dim == 3:
            Nx, Ny, Nz = self.sizes
            Lx, Ly, Lz = self.bounds
        else:
            raise ValueError("Sizes and bounds must be length 2 or 3.")
        self.comm.Barrier()
        # Only instantiate CartesianCoordinates and Distributor ONCE
        # Re-creating Distributor on every parameter evaluation leaks MPI communicators.
        if self.dist is None:
            if self.dim == 2:
                self.coords = de.CartesianCoordinates('x', 'z')
            else:
                self.coords = de.CartesianCoordinates('x', 'y', 'z')
            dtype = np.float64 if not self._complex else np.complex128
            self.dist = de.Distributor(self.coords, dtype=dtype, comm=self.comm)

        # Horizontal x-basis (Always periodic)
        self.x_basis = None
        if not self._complex:
            self.x_basis = de.RealFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        else:
            self.x_basis = de.ComplexFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        
        # Only if 3D, Always periodic
        if self.dim == 3:
            self.y_basis = None
            if not self._complex:
                self.y_basis = de.RealFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)
            else:
                self.y_basis = de.ComplexFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)

        self.z_basis = None
        if self.bounded:
            # Use Chebyshev for bounded domains
            self.z_basis = de.ChebyshevT(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            # Use Fourier for fully periodic domains
            if not self._complex:
                self.z_basis = de.RealFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
            else:
                self.z_basis = de.ComplexFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)

        self.bases = None
        if self.dim == 2:
            self.bases = (self.x_basis, self.z_basis)
        else:
            self.bases = (self.x_basis, self.y_basis, self.z_basis)

    def build_fields(self):
        # pressure p (scalar)
        self.p = self.dist.Field(name='p', bases=self.bases)
        # velocity u (Vector)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.u_eq = self.dist.VectorField(self.coords, name='u_eq', bases=self.bases)
        # temperature \theta (scalar)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.te_eq = self.dist.Field(name='te_eq', bases=self.bases)
        # salinity s (scalar)
        self.sa = self.dist.Field(name='sa', bases=self.bases)
        self.sa_eq = self.dist.Field(name='sa_eq', bases=self.bases)
        # re-collect fields to field list
        self.fields = [self.u, self.te, self.sa]
        self.eq_fields = [self.u_eq, self.te_eq, self.sa_eq]

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        meanprofiles = solver.evaluator.add_file_handler(self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u), name='u') # horizontal averaged x-axis velocity
        meanprofiles.add_task(h_mean(self.te), name='te') # horizontal averaged temperature
        meanprofiles.add_task(h_mean(self.sa), name='sa') # horizontal averaged sanility

    def _diagnostics(self):
        """Flow properties {name: operator} of the model, each a single number. Used for both the
        solver output (get_flow_properties) and the simulation output (set_flowproperties)."""
        raise NotImplementedError

    def _grad_u2(self):
        """|grad u|^2, all components."""
        grad_u = de.grad(self.u)
        return sum(de.dot(grad_u @ e, grad_u @ e) for e in self.coords.unit_vector_fields(self.dist))

    def get_flow_properties(self):
        vals = {k: op.evaluate()['g'].real for k, op in self._diagnostics().items()}
        if self.dist.comm.rank == 0:
            return {k: float(v.item()) for k, v in vals.items()}
        else:
            return {}

    def set_flowproperties(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        flowproperties = solver.evaluator.add_file_handler(self.odir+'flowproperties', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        for name, op in self._diagnostics().items():
            flowproperties.add_task(op, name=name)
