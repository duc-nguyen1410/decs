"""
Quasi-static magnetoconvection models.

    BoundedQuasiStaticMagnetoConvection             2-D / 3-D, between walls
    BoundedQuasiStaticMagnetoConvection_SingleMode  1-D in z, single horizontal Fourier mode
"""
import dedalus.public as de
import numpy as np
from mpi4py import MPI
import h5py
import matplotlib.pyplot as plt
from .base import FluidModel 
# Helper function
def critical_wavenumbers(Q):
    # set Rayleigh number = critical Rayleigh number (based on eq 2.7 in paper Yan et al. (2019)
    # Coefficients of the polynomial (descending order)
    # 2*k_c^6 + 3*pi^2*k_c^4 + 0*k_c^3 + 0*k_c^2 + 0*k_c + (-pi^6 - Q*pi^4)
    coeffs = [2, 0, 3 * np.pi**2, 0, 0, 0, -(np.pi**6 + Q * np.pi**4)]
    # we can get an analytical solution for k_c by solving the polynomial equation 2*k_c^6 + 3*pi^2*k_c^4 - (pi^6 + Q*pi^4) = 0
    # Find roots
    roots = np.roots(coeffs)
    # Filter real roots
    real_roots = [r.real for r in roots if np.isreal(r) and r.real > 0]
    return real_roots
def critical_rayleigh(Q_val):
    k_c = critical_wavenumbers(Q_val)[0]  # Take the first real root
    Ra_c = (np.pi**2 + k_c**2) / k_c**2 * ((np.pi**2 + k_c**2)**2 + np.pi**2 * Q_val)
    return Ra_c

class MagnetoConvection(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=False, mode='ecs', dealias=3/2, comm=None):
        # Call the FluidModel __init__ first
        super().__init__(params, sizes, bounds, bounded, mode, dealias, comm)
        
        # Add additional fields
        # pressure p (scalar)
        self.p = None
        # velocity u (Vector)
        self.u = None
        self.u_eq = None
        # temperature \theta (scalar)
        self.te = None
        self.te_eq = None
        # electric potential \Phi (scalar)
        self.Phi = None
        self.Phi_eq = None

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

            dtype = np.float64 if self.mode == 'sim' else np.complex128
            self.dist = de.Distributor(self.coords, dtype=dtype, comm=self.comm)

        # Horizontal x-basis (Always periodic)
        self.x_basis = None
        if self.mode=='sim':
            x_basis = de.RealFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        else:
            x_basis = de.ComplexFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        
        # Only if 3D, Always periodic
        if self.dim == 3:
            self.y_basis = None
            if self.mode=='sim':
                y_basis = de.RealFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)
            else:
                y_basis = de.ComplexFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)

        self.z_basis = None
        if self.bounded:
            # Use Chebyshev for bounded domains
            z_basis = de.ChebyshevT(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            # Use Fourier for fully periodic domains
            if self.mode=='sim':
                z_basis = de.RealFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
            else:
                z_basis = de.ComplexFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)

        self.bases = None
        if self.dim == 2:
            self.bases = (x_basis, z_basis)
        else:
            self.bases = (x_basis, y_basis, z_basis)
        
    def build_fields(self):
        # pressure p (scalar)
        self.p = self.dist.Field(name='p', bases=self.bases)
        # velocity u (Vector)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        # self.u.change_scales(self.dealias)
        self.u_eq = self.dist.VectorField(self.coords, name='u_eq', bases=self.bases)
        # temperature \theta (scalar)
        self.te = self.dist.Field(name='te', bases=self.bases)
        # self.te.change_scales(self.dealias)
        self.te_eq = self.dist.Field(name='te_eq', bases=self.bases)
        # electric potential \Phi (scalar)
        self.Phi = self.dist.Field(name='Phi', bases=self.bases)
        # self.Phi.change_scales(self.dealias)
        self.Phi_eq = self.dist.Field(name='Phi_eq', bases=self.bases)

        # Newton solver now sees [u, Phi, te], save 'te' as last element for preview if needed
        if self.dim==3:
            self.fields = [self.u, self.Phi, self.te] # for ECS
            self.eq_fields = [self.u_eq, self.Phi_eq, self.te_eq] # for EVP
        else: 
            self.fields = [self.u, self.te] # for ECS
            self.eq_fields = [self.u_eq, self.te_eq] # for EVP
    
    def preview(self, field_idx=-1):
        """ Preview the current state using last field of the system. """
        self.fields[field_idx].change_scales(self.dealias) # same grid as the axes below
        data_g = self.fields[field_idx].allgather_data('g').real
        if self.dist.comm.rank == 0:
            xaxis = self.bases[0].global_grid(self.dist, scale=self.dealias)
            zaxis = self.bases[-1].global_grid(self.dist, scale=self.dealias)
            if self.dim == 3:
                data_g = data_g[:,0,:] # get a 2D slice
            # Initialize the figure only once
            if self.preview_fig is None:
                plt.ion()  # Turn on interactive mode
                self.preview_fig, self.preview_ax = plt.subplots(figsize=(4,3))
                self.preview_im = self.preview_ax.pcolormesh(xaxis.ravel(), zaxis.ravel(), data_g.T, 
                                             cmap='RdBu_r', shading='auto')
                self.preview_ax.set_xlabel('x')
                self.preview_ax.set_ylabel('z')
                self.preview_fig.colorbar(self.preview_im)
                # self.preview_ax.set_title("Salt Concentration") 
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()  
            else:
                self.preview_im.set_array(data_g.T.ravel())
                v_min, v_max = np.min(data_g), np.max(data_g)
                self.preview_im.set_clim(vmin=v_min, vmax=v_max)
                # self.preview_ax.set_title(f"Salt Concentration at time {self.sim_time:.2f}")
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()  
    
class BoundedQuasiStaticMagnetoConvection(MagnetoConvection):
    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=self.bases[:-1])
        tau_te1 = self.dist.Field(name='tau_te1', bases=self.bases[:-1])
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=self.bases[:-1])
        tau_te2 = self.dist.Field(name='tau_te2', bases=self.bases[:-1])
        # Phi only needed for 3D or specific 2.5D setups
        if self.dim == 3:
            tau_Phi1 = self.dist.Field(name='tau_Phi1', bases=self.bases[:-1])
            tau_Phi2 = self.dist.Field(name='tau_Phi2', bases=self.bases[:-1])
            tau_Phi_gauge = self.dist.Field(name='tau_Phi_gauge')
        
        unit_vectors = self.coords.unit_vector_fields(self.dist)
        if self.dim == 2:
            ex, ez = unit_vectors
            ey = None # Or a zero-field if needed
        else:
            ex, ey, ez = unit_vectors
        
        lift_basis = self.bases[-1].derivative_basis(1)
        lift = lambda A: de.Lift(A, lift_basis, -1)

        grad_u = de.grad(self.u) + ez*lift(tau_u1) 
        grad_te = de.grad(self.te) + ez*lift(tau_te1) 
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)

        # --- Quasi-Static MHD Logic ---
        if self.dim == 3:
            grad_Phi = de.grad(self.Phi) + ez*lift(tau_Phi1) 
            lap_Phi = de.div(grad_Phi)
            # J is a 3D Vector
            J = - grad_Phi + de.cross(self.u, ez) # quasi-static MHD Ohm’s law
            Lorentz_force = de.cross(J, ez)
        else:
            # In 2D (xz), u = (ux, 0, w) -> u x ez = -ux*ey
            # J = grad_Phi + u x ez = grad_Phi -ux*ey
            # By applying the charge conservation, we can get lap_Phi = 0
            # Because we are using isulating B.C., it leads to grad_Phi = 0
            # so, J = -ux*ey
            # Lorentz_force = J x ez = -ux*ex.
            # This bypasses the need for the Phi Poisson equation entirely.
            Lorentz_force = - (self.u @ ex) * ex

        dx = lambda A: de.Differentiate(A, self.coords['x']) 
        dz = lambda A: de.Differentiate(A, self.coords['z'])

        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        Rac = critical_rayleigh(Q) if self.params.get('scale_Ra_c', False) else 1.0

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = Ra
        self.Rac_param = self.dist.Field(name='Rac_param'); self.Rac_param['g'] = Rac
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = Pr
        self.Q_param = self.dist.Field(name='Q_param'); self.Q_param['g'] = Q

        ns = {'np': np,
              'Ra': self.Ra_param, 'Rac': self.Rac_param, 
              'Pr': self.Pr_param, 'Q': self.Q_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'ux': self.u @ ex, 'w': self.u @ ez,
              'uy': (self.u @ ey) if self.dim == 3 else None,
              'grad_u': grad_u, 'grad_te': grad_te,
              'lap_u': lap_u, 'lap_te': lap_te, 
              'dx': dx, 'dz': dz,
              'lift': lift,
              'Lorentz_force': Lorentz_force
             }
        # Variable List
        vars = [self.p, self.u, self.te, 
                tau_p, tau_u1, tau_te1, 
                tau_u2, tau_te2]
        if self.dim == 3:
            vars += [self.Phi, tau_Phi1, tau_Phi2, tau_Phi_gauge]
            ns.update({'lap_Phi': lap_Phi})
        
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Governing Equations
        self.ivp_problem.add_equation("dt(u) + grad(p) - Q*np.sqrt(Pr/(Ra*Rac))*Lorentz_force - te*ez - np.sqrt(Pr/(Ra*Rac))*lap_u + lift(tau_u2) = - u@grad_u")
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*(Ra*Rac)))*lap_te - w + lift(tau_te2) = - u@grad_te")
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 

        if self.dim == 3:
            self.ivp_problem.add_equation("lap_Phi + lift(tau_Phi2) + tau_Phi_gauge = div(cross(u, ez))")
            self.ivp_problem.add_equation("integ(Phi) = 0")
        if self.params.get('stress-free', False): # Stress-free boundary condition
            self.ivp_problem.add_equation("w(z='left') = 0") # No penetration
            self.ivp_problem.add_equation("dz(ux)(z='left') = 0") # Stress-free
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='left') = 0") # Stress-free
            self.ivp_problem.add_equation("w(z='right') = 0") # No penetration
            self.ivp_problem.add_equation("dz(ux)(z='right') = 0") # Stress-free
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='right') = 0") # Stress-free
        else: # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")
        # Isothermal
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        # Insulating
        if self.dim == 3:
            self.ivp_problem.add_equation("dz(Phi)(z='left') = 0")
            self.ivp_problem.add_equation("dz(Phi)(z='right') = 0")
    
    def _flow_property_operators(self):
        """Build the operator trees of get_flow_properties once per set of fields and reuse them.
        Building them anew on every call leaks MPI communicators in 3-D (each CrossProduct creates
        GhostBroadcasters, which call Cart.Sub), and long 3-D continuations then stop with
        'Too many communicators'. The Ra-dependent factor sqrt(Pr/Ra) is applied after evaluation."""
        key = (id(self.u), id(self.te), id(self.Phi))
        if getattr(self, '_fp_ops_key', None) == key:
            return self._fp_ops
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        ux = self.u @ ex
        w = self.u @ ez
        dz = lambda A: de.Differentiate(A, self.coords['z'])
        if self.dim == 2:
            h_mean = lambda A: de.Average(A, 'x')
        else:
            h_mean = lambda A: de.Average(A, ('x', 'y'))
        ops = {}
        # [1] plane Nusselt number
        ops['Nu_p'] = 1 - h_mean(dz(self.te))(z=0)
        # [2] volume average of theta^2 (sqrt taken after evaluation)
        ops['te2'] = de.Average(self.te**2)
        # [3] |grad u|^2, all components (viscous dissipation without the factor sqrt(Pr/Ra))
        grad_u = de.grad(self.u)
        ops['grad_u2'] = de.Average(sum(de.dot(grad_u @ e, grad_u @ e)
                                        for e in self.coords.unit_vector_fields(self.dist)))
        # [4] kinetic energy input by temperature-induced buoyancy
        ops['I'] = de.Average(self.te*w)
        # [5] Lorentz-force work without the factor Q*sqrt(Pr/Ra)
        if self.dim == 2:
            # J = -ux*ey, Lorentz force = J x ez = -ux*ex, Lorentz force . u = -ux*ux
            ops['lorentz_u'] = de.Average(-ux*ux)
        else:
            J = - de.grad(self.Phi) + de.cross(self.u, ez)  # quasi-static MHD Ohm's law
            ops['lorentz_u'] = de.Average(de.dot(de.cross(J, ez), self.u))
        self._fp_ops, self._fp_ops_key = ops, key
        return ops

    def get_flow_properties(self):
        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        if self.params.get('scale_Ra_c', False):
            Ra = Ra*critical_rayleigh(Q)
        c = np.sqrt(Pr/Ra)
        # .evaluate() returns a field object; ['g'] accesses the grid data
        val = {k: op.evaluate()['g'].real for k, op in self._flow_property_operators().items()}
        if self.dist.comm.rank == 0:
            return {'Nu_p': float(val['Nu_p'].item()),
                    'L2_temp': float(np.sqrt(val['te2'].item())),
                    'D': float(c*val['grad_u2'].item()),
                    'I': float(val['I'].item()),
                    'I_j': float(Q*c*val['lorentz_u'].item())}
        else:
            return {}


    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        snapshots = solver.evaluator.add_file_handler(self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        
    def set_flowproperties(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        w = self.u @ ez
        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        use_scaled_Ra = self.params.get('scale_Ra_c', False)
        if use_scaled_Ra:
            Rac = critical_rayleigh(Q)
            Ra = Ra*Rac
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        dz = lambda A: de.Differentiate(A, self.coords['z'])
        z, = self.dist.local_grids(self.bases[-1])
        flowproperties = solver.evaluator.add_file_handler(self.odir+'flowproperties', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        flowproperties.add_task(1-h_mean(dz(self.te))(z=0), name='Nu') # Nusselt number
        grad_u = de.grad(self.u)
        grad_u2 = sum(de.dot(grad_u @ e, grad_u @ e) for e in self.coords.unit_vector_fields(self.dist)) # |grad u|^2, all components
        flowproperties.add_task(de.Average(np.sqrt(Pr/Ra)*grad_u2), name='D') # Viscous dissipation
        flowproperties.add_task(de.Average(self.te*w), name='I') # kinetic energy input by bouyancy

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        meanprofiles = solver.evaluator.add_file_handler(self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u@ex), name='u') # horizontal averaged x-axis velocity
        meanprofiles.add_task(h_mean(self.u@ez), name='w') # horizontal averaged z-axis velocity, optional, becasue wm=0
        meanprofiles.add_task(h_mean(self.te), name='te') # horizontal averaged temperature


# ----------------------------------------------------------------------
# Single-mode ansatz
# ----------------------------------------------------------------------
class MagnetoConvection_SingleMode(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=False, mode='ecs', dealias=3/2, comm=None):
        # Call the FluidModel __init__ first
        super().__init__(params, sizes, bounds, bounded, mode, dealias, comm)

        ## sigle-mode ansatz for the horizontal direction
        ##  ux = U0(z,t) + u(z,t) * exp(i*kx*x + i*ky*y) + c.c.
        ##  uy = V0(z,t) + v(z,t) * exp(i*kx*x + i*ky*y) + c.c.
        ##  uz =           w(z,t) * exp(i*kx*x + i*ky*y) + c.c.
        ##  temperature = T0(z,t) + te(z,t) * exp(i*kx*x + i*ky*y) + c.c.
        # pressure p (scalar)
        self.p = None
        # velocity u (Vector)
        self.U0 = None
        self.V0 = None
        self.u = None
        self.v = None
        self.w = None
        # J (Vector)
        self.Jx0 = None
        self.Jy0 = None
        self.Jz0 = None
        self.Jx = None
        self.Jy = None
        self.Jz = None
        # temperature \theta (scalar)
        self.T0 = None
        self.te = None
        # electric potential \Phi (scalar)
        self.Phi0 = None
        self.Phi = None

        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """ Creates a 2D or 3D domain/bases in the model """
        if self.dim == 1:
            Nz, = self.sizes
            Lz, = self.bounds
            self.coords = de.Coordinate('z')
        else:
            raise ValueError("Sizes and bounds in single-mode ansatz must be length 1.")
        
        # single-mode ansatz must use complex-valued fields
        if self.dist is None:
            self.dist = de.Distributor(self.coords, dtype=np.complex128, comm=self.comm)

        if self.bounded:
            # Use Chebyshev for bounded domains
            z_basis = de.ChebyshevT(self.coords, size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            raise ValueError("The single-mode ansatz needs a bounded domain.")
        self.bases = (z_basis,)
        # print("# of bases: ",len(self.bases))
        
    def build_fields(self):
        # pressure p (scalar)
        self.p = self.dist.Field(name='p', bases=self.bases)
        # velocity u (Vector)
        self.U0 = self.dist.Field(name='U0', bases=self.bases)
        self.U0.change_scales(self.dealias)
        self.V0 = self.dist.Field(name='V0', bases=self.bases)
        self.u = self.dist.Field(name='u', bases=self.bases)
        self.v = self.dist.Field(name='v', bases=self.bases)
        self.w = self.dist.Field(name='w', bases=self.bases)
        self.U0.change_scales(self.dealias)
        self.V0.change_scales(self.dealias)
        self.u.change_scales(self.dealias)
        self.v.change_scales(self.dealias)
        self.w.change_scales(self.dealias)
        # J (Vector)
        self.Jx0 = self.dist.Field(name='Jx0', bases=self.bases)
        self.Jx0.change_scales(self.dealias)
        self.Jy0 = self.dist.Field(name='Jy0', bases=self.bases)
        self.Jy0.change_scales(self.dealias)
        self.Jz0 = self.dist.Field(name='Jz0', bases=self.bases)
        self.Jz0.change_scales(self.dealias)
        self.Jx = self.dist.Field(name='Jx', bases=self.bases)
        self.Jx.change_scales(self.dealias)
        self.Jy = self.dist.Field(name='Jy', bases=self.bases)
        self.Jy.change_scales(self.dealias)
        self.Jz = self.dist.Field(name='Jz', bases=self.bases)
        self.Jz.change_scales(self.dealias)
        # temperature \theta (scalar)
        self.T0 = self.dist.Field(name='T0', bases=self.bases)
        self.T0.change_scales(self.dealias)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.te.change_scales(self.dealias)
        # electric potential \Phi (scalar)
        self.Phi0 = self.dist.Field(name='Phi0', bases=self.bases)
        self.Phi0.change_scales(self.dealias)
        self.Phi = self.dist.Field(name='Phi', bases=self.bases)
        self.Phi.change_scales(self.dealias)

        # Newton solver now sees [u, Phi, te], save 'te' as last element for preview if needed
        self.fields = [self.u, self.v, self.w, self.U0, self.V0, \
                       self.te, self.T0] # for ECS

    # ------------------------------------------------------------------
    # State vector: the mode amplitudes (u, v, w, te) are complex, the horizontal means
    # (U0, V0, T0) real. The state holds [Re, Im] of each amplitude and the means, so that
    # Newton, continuation and stability (which work on real vectors) see the whole state.
    # ------------------------------------------------------------------
    complex_fields = ('u', 'v', 'w', 'te')

    def size(self, dealias=False):
        n = int(np.prod(self.get_grid_shape(dealias=dealias)))
        return n*sum(2 if f.name in self.complex_fields else 1 for f in self.fields)

    def _pack(self, fields_data):
        parts = []
        for field, g in zip(self.fields, fields_data):
            parts.append(g.real.ravel())
            if field.name in self.complex_fields:
                parts.append(g.imag.ravel())
        return np.concatenate(parts)

    def get_state(self, dealias=False):
        data = []
        for field in self.fields:
            if not dealias: field.change_scales(1.0)
            data.append(field.allgather_data('g'))
        return self._pack(data)

    def current_state(self):
        return self._pack([self._grid_data(field.copy()) for field in self.fields])

    def set_state(self, state_vector):
        n = int(np.prod(self.get_grid_shape()))
        cursor = 0
        for field in self.fields:
            data = np.array(state_vector[cursor:cursor+n], dtype=np.complex128)
            cursor += n
            if field.name in self.complex_fields:
                data = data + 1j*np.asarray(state_vector[cursor:cursor+n])
                cursor += n
            field.load_from_global_grid_data(data.reshape(self.get_grid_shape()))

    def _phase_derivative(self, x, k):
        """d/dx (k = kx) or d/dy (k = ky) of the state x: i k times each amplitude, 0 for the means."""
        self.set_state(x)
        data = []
        for field in self.fields:
            field.change_scales(1.0)
            g = field.allgather_data('g')
            data.append(1j*k*g if field.name in self.complex_fields else np.zeros_like(g))
        return self._pack(data)

    def x_derivative(self, x):
        return self._phase_derivative(x, self.params['kx'])

    def y_derivative(self, x):
        return self._phase_derivative(x, self.params['ky'])

    def preview(self):
        """ Preview the temperature over one wavelength along the wavevector (kx, ky). """
        # gather on the same (dealiased) grid as zaxis; keep te complex (its phase matters)
        self.T0.change_scales(self.dealias)
        self.te.change_scales(self.dealias)
        T0_g = self.T0.allgather_data('g').real
        te_g = self.te.allgather_data('g')
        if self.dist.comm.rank == 0:
            zaxis = self.bases[-1].global_grid(self.dist, scale=self.dealias)
            kx = self.params['kx']
            ky = self.params['ky']
            k = np.hypot(kx, ky)
            # s: coordinate along the wavevector, kx*x + ky*y = k*s (x itself when ky = 0)
            s = np.linspace(0, 2*np.pi/k if k > 0 else 1.0, 128)
            ##  temperature = T0(z) + te(z) * exp(i*k*s) + c.c. = T0 + 2*Re(te*exp(i*k*s))
            temperature = T0_g[:, None] + 2*(te_g[:, None] * np.exp(1j*k*s[None, :])).real
            # Initialize the figure only once
            if self.preview_fig is None:
                plt.ion()  # Turn on interactive mode
                self.preview_fig, self.preview_ax = plt.subplots(figsize=(4,3))
                self.preview_im = self.preview_ax.pcolormesh(s, zaxis.ravel(), temperature,
                                             cmap='RdBu_r', shading='auto')
                self.preview_ax.set_xlabel('x' if ky == 0 else 'along (kx, ky)')
                self.preview_ax.set_ylabel('z')
                self.preview_fig.colorbar(self.preview_im)
                # self.preview_ax.set_title("Salt Concentration") 
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()  
            else:
                self.preview_im.set_array(temperature.ravel())
                v_min, v_max = np.min(temperature), np.max(temperature)
                self.preview_im.set_clim(vmin=v_min, vmax=v_max)
                # self.preview_ax.set_title(f"Salt Concentration at time {self.sim_time:.2f}")
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()  
    
class BoundedQuasiStaticMagnetoConvection_SingleMode(MagnetoConvection_SingleMode):
    def build_ivp_problem(self):
        # Tau fields (scalars, no basis)
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.Field(name='tau_u1'); tau_u2 = self.dist.Field(name='tau_u2')
        tau_v1 = self.dist.Field(name='tau_v1'); tau_v2 = self.dist.Field(name='tau_v2')
        tau_w1 = self.dist.Field(name='tau_w1'); tau_w2 = self.dist.Field(name='tau_w2')
        tau_U01 = self.dist.Field(name='tau_U01'); tau_U02 = self.dist.Field(name='tau_U02')
        tau_V01 = self.dist.Field(name='tau_V01'); tau_V02 = self.dist.Field(name='tau_V02')
        tau_te1 = self.dist.Field(name='tau_te1'); tau_te2 = self.dist.Field(name='tau_te2')
        tau_T01 = self.dist.Field(name='tau_T01'); tau_T02 = self.dist.Field(name='tau_T02')
        tau_Phi1 = self.dist.Field(name='tau_Phi1'); tau_Phi2 = self.dist.Field(name='tau_Phi2')
        
        # Substitutions and Lifts
        z = self.dist.local_grids(self.bases[-1])
        lift_basis1 = self.bases[-1].derivative_basis(1)
        lift_basis2 = self.bases[-1].derivative_basis(2)
        lift1 = lambda A: de.Lift(A, lift_basis1, -1)
        lift2 = lambda A: de.Lift(A, lift_basis2, -2)

        dz = lambda A: de.Differentiate(A, self.coords)
        i = 1j
        conj = lambda A: np.conj(A)

        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        # Ra_param holds Ra as given (Ra/Ra_c with scale_Ra_c), so set_param('Ra', ...) can write it
        # directly; the equations use Ra*Rac, as in the full model.
        Rac = critical_rayleigh(Q) if self.params.get('scale_Ra_c', False) else 1.0

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = Ra
        self.Rac_param = self.dist.Field(name='Rac_param'); self.Rac_param['g'] = Rac
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = Pr
        self.Q_param = self.dist.Field(name='Q_param'); self.Q_param['g'] = Q

        ns = {'np': np,
              'Ra': self.Ra_param*self.Rac_param, 'Pr': self.Pr_param, 'Q': self.Q_param,
              'kx': self.params['kx'], 'ky': self.params['ky'], 
              'k2': self.params['kx']**2 + self.params['ky']**2,
              'dz': dz,
              'i': i, 'conj': conj,
              'lift1': lift1, 'lift2': lift2, 
             }
        # Variable List
        vars = [self.p, tau_p,
                self.U0, tau_U01, tau_U02, self.u, tau_u1, tau_u2, 
                self.V0, tau_V01, tau_V02, self.v, tau_v1, tau_v2,
                self.w, tau_w1, tau_w2,
                self.T0, tau_T01, tau_T02, self.te, tau_te1, tau_te2,
                self.Jx0, self.Jy0, self.Jx, self.Jy, self.Jz,
                self.Phi, tau_Phi1, tau_Phi2]
        
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Governing Equations
        ## momentum equation
        # First-order tau formulation (as in the full model): tau_*1 enters through the first
        # derivative, tau_*2 through the equation, and continuity uses the same reduced dz(w).
        # Lifting both taus directly into each equation (lift1 + lift2) made stress-free walls blow up.
        self.ivp_problem.add_equation("dt(u) + i*kx*p - np.sqrt(Pr/Ra)*(dz(dz(u)+lift1(tau_u1))-k2*u) - Q*np.sqrt(Pr/Ra)*Jy + lift1(tau_u2) = - U0*i*kx*u - V0*i*ky*u - w*dz(U0)")
        self.ivp_problem.add_equation("dt(v) + i*ky*p - np.sqrt(Pr/Ra)*(dz(dz(v)+lift1(tau_v1))-k2*v) + Q*np.sqrt(Pr/Ra)*Jx + lift1(tau_v2) = - U0*i*kx*v - V0*i*ky*v - w*dz(V0)")
        self.ivp_problem.add_equation("dt(w) + dz(p) - np.sqrt(Pr/Ra)*(dz(dz(w)+lift1(tau_w1))-k2*w) - te  + lift1(tau_w2) = - U0*i*kx*w - V0*i*ky*w")
        self.ivp_problem.add_equation("i*kx*u+i*ky*v+dz(w) + lift1(tau_w1) + tau_p = 0")
        self.ivp_problem.add_equation("dt(U0) - np.sqrt(Pr/Ra)*dz(dz(U0)+lift1(tau_U01)) - Q*np.sqrt(Pr/Ra)*Jy0 + lift1(tau_U02) = -dz(conj(w)*u+w*conj(u))")
        self.ivp_problem.add_equation("dt(V0) - np.sqrt(Pr/Ra)*dz(dz(V0)+lift1(tau_V01)) + Q*np.sqrt(Pr/Ra)*Jx0 + lift1(tau_V02) = -dz(conj(w)*v+w*conj(v))")
        ## temperature equation
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*(dz(dz(te)+lift1(tau_te1))-k2*te) - w + lift1(tau_te2) = - U0*i*kx*te - V0*i*ky*te - w*dz(T0)")
        self.ivp_problem.add_equation("dt(T0) - (1.0/np.sqrt(Pr*Ra))*dz(dz(T0)+lift1(tau_T01)) + lift1(tau_T02) = -dz(conj(w)*te+w*conj(te))")
        ##
        self.ivp_problem.add_equation("Jx + i*kx*Phi = v")
        self.ivp_problem.add_equation("Jy + i*ky*Phi = - u")
        self.ivp_problem.add_equation("Jz + dz(Phi) = 0")
        self.ivp_problem.add_equation("i*kx*Jx + i*ky*Jy + dz(Jz) + lift1(tau_Phi1) + lift2(tau_Phi2) = 0")
        self.ivp_problem.add_equation("Jx0 = V0")
        self.ivp_problem.add_equation("Jy0 = - U0")

        # self.ivp_problem.add_equation("p(z='left') = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 

        # boundary condition
        self.ivp_problem.add_equation("w(z='left') = 0") # No penetration
        self.ivp_problem.add_equation("w(z='right') = 0") # No penetration
        if self.params.get('stress-free', False): # Stress-free
            self.ivp_problem.add_equation("dz(u)(z='left') = 0")
            self.ivp_problem.add_equation("dz(u)(z='right') = 0")
            self.ivp_problem.add_equation("dz(v)(z='left') = 0")
            self.ivp_problem.add_equation("dz(v)(z='right') = 0")
            self.ivp_problem.add_equation("dz(U0)(z='left') = 0")
            self.ivp_problem.add_equation("dz(U0)(z='right') = 0")
            self.ivp_problem.add_equation("dz(V0)(z='left') = 0")
            self.ivp_problem.add_equation("dz(V0)(z='right') = 0")
        else: # noslip
            self.ivp_problem.add_equation("u(z='left') = 0") 
            self.ivp_problem.add_equation("u(z='right') = 0") 
            self.ivp_problem.add_equation("v(z='left') = 0") 
            self.ivp_problem.add_equation("v(z='right') = 0") 
            self.ivp_problem.add_equation("U0(z='left') = 0") 
            self.ivp_problem.add_equation("U0(z='right') = 0") 
            self.ivp_problem.add_equation("V0(z='left') = 0")
            self.ivp_problem.add_equation("V0(z='right') = 0")

        # Isothermal
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("T0(z='left') = 0")
        self.ivp_problem.add_equation("T0(z='right') = 0")
        # Insulating
        self.ivp_problem.add_equation("dz(Phi)(z='left') = 0")
        self.ivp_problem.add_equation("dz(Phi)(z='right') = 0")

    def get_flow_properties(self):
        #
        z = self.dist.local_grids(self.bases[-1])
        
        dz = lambda A: de.Differentiate(A, self.coords) 
        # Nusselt number
        Nu_p = 1-dz(self.T0)(z=0) # plane Nusselt number
        # .evaluate() returns a field object
        # ['g'] accesses the grid data
        Nu_p_val = Nu_p.evaluate()['g'].real
        if self.dist.comm.rank == 0:
            return {'Nu_p': float(Nu_p_val.item())}
        else:
            return {}
