"""
Double-diffusive models that have NOT been validated yet:

    BoundedSaltFinger                salt fingers between walls
    DiffusiveConvection              diffusive convection (currently fails to build: self.sigma undefined)
    ShearedDiffusiveConvection       diffusive convection with background shear
    WallShearedDiffusiveConvection   wall-bounded sheared diffusive convection

Base class: double_diffusion_base.py. Validated models live in their own files:
    salt_finger.py         SaltFinger
    thermohaline_shear.py  ThermohalineShear
"""
import dedalus.public as de
import numpy as np
from .double_diffusion_base import DoubleDiffusion 


class BoundedSaltFinger(DoubleDiffusion):
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))  # ECSSolver, advdiff_precond

    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=self.bases[:-1])
        tau_te1 = self.dist.Field(name='tau_te1', bases=self.bases[:-1])
        tau_sa1 = self.dist.Field(name='tau_sa1', bases=self.bases[:-1])
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=self.bases[:-1])
        tau_te2 = self.dist.Field(name='tau_te2', bases=self.bases[:-1])
        tau_sa2 = self.dist.Field(name='tau_sa2', bases=self.bases[:-1])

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
        grad_sa = de.grad(self.sa) + ez*lift(tau_sa1) 
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)
        lap_sa = de.div(grad_sa)

        dx = lambda A: de.Differentiate(A, self.coords['x']) 
        dz = lambda A: de.Differentiate(A, self.coords['z']) 

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Rrho_param = self.dist.Field(name='Rrho_param'); self.Rrho_param['g'] = self.params['Rrho']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']

        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Rrho': self.Rrho_param, 'tau': self.tau_param, 'Ri': self.Ri_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'ux': self.u @ ex, 'w': self.u @ ez,
              'uy': (self.u @ ey) if self.dim == 3 else None,
              'lift': lift,
              'grad_u': grad_u, 'grad_te': grad_te, 'grad_sa': grad_sa, 
              'lap_u': lap_u, 'lap_te': lap_te, 'lap_sa': lap_sa,
              'dx': dx, 'dz': dz,
             }
        
        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u1, tau_te1, tau_sa1,
                tau_u2, tau_te2, tau_sa2]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Periodic Governing Equations
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 
        # velocity nondimensionalization by free-fall velocity
        # advection: plain grad, not grad_u etc.: the tau in them are not part of the state
        self.ivp_problem.add_equation("dt(u) + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-sa/Rrho)*ez + lift(tau_u2) = - u@grad(u)")
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*lap_te + w + lift(tau_te2) = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa + w + lift(tau_sa2) = - u@grad(sa)")
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("sa(z='left') = 0")
        self.ivp_problem.add_equation("sa(z='right') = 0")
        if self.params.get('stress-free', False):
            self.ivp_problem.add_equation("w(z='left') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='left') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='left') = 0")
            self.ivp_problem.add_equation("w(z='right') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='right') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='right') = 0")
        else: # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")
    def _diagnostics(self):
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        w = self.u @ ez
        Ra = self.params['Ra']
        Pr = self.params['Pr']
        Rrho = self.params['Rrho']
        tau = self.params['tau']
        Lz = self.bases[-1].bounds[1]
        dz = lambda A: de.Differentiate(A, self.coords['z']) 
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        return {'Jt': 1+h_mean(dz(self.te))(z=0),                                         # heat flux at the wall
                'Js': 1+h_mean(dz(self.sa))(z=0),                                         # salt flux at the wall
                'Nu': 1-h_mean(np.sqrt(Pr*Ra)*w*self.te - dz(self.te))(z=Lz/2),           # Nusselt number, mid-plane
                'Sh': 1-h_mean(np.sqrt(Pr*Ra)/tau*w*self.sa - dz(self.sa))(z=Lz/2),       # Sherwood number, mid-plane
                'D': np.sqrt(Pr/Ra) * de.Average(self._grad_u2()),                        # viscous dissipation
                'I': de.Average((self.te-self.sa/Rrho)*w),                                # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),                                             # ... by temperature-induced buoyancy
                'I_s': de.Average(-self.sa*w/Rrho)}                                       # ... by salinity-induced buoyancy
        
    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        snapshots = solver.evaluator.add_file_handler(self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
        snapshots.add_task(self.u, name='u')

class DiffusiveConvection(DoubleDiffusion):
    def build_problems(self):
        self.build_ivp_problem()
        self.build_evp_problem()
    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')

        unit_vectors = self.coords.unit_vector_fields(self.dist)
        if self.dim == 2:
            ex, ez = unit_vectors
            ey = None # Or a zero-field if needed
        else:
            ex, ey, ez = unit_vectors

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param'); self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'w': self.u @ ez,
             }
        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Periodic Governing Equations
        self.ivp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 
        # velocity nondimensionalization by free-fall velocity
        self.ivp_problem.add_equation("dt(u) + grad(p) - np.sqrt(Pr/Ra)*lap(u) - (te-Lambda*sa)*ez + tau_u = - u@grad(u)")
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*lap(te) - w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - (tau/np.sqrt(Pr*Ra))*lap(sa) - w + tau_sa = - u@grad(sa)")
        # Integral constraints for floating zero-means
        for v in ['u', 'te', 'sa']:
            self.ivp_problem.add_equation(f"integ({v}) = 0")
    def build_evp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')

        unit_vectors = self.coords.unit_vector_fields(self.dist)
        if self.dim == 2:
            ex, ez = unit_vectors
            ey = None # Or a zero-field if needed
        else:
            ex, ey, ez = unit_vectors

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param'); self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'w': self.u @ ez,
              'u_eq': self.u_eq, 'te_eq': self.te_eq, 'sa_eq': self.sa_eq,
              'sigma': self.sigma
             }
        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u, tau_te, tau_sa]
        # Define EVP
        self.evp_problem = de.EVP(vars, eigenvalue=self.sigma, namespace=ns)
        # Add equations here based on the linearized physics of salt finger convection
        self.evp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.evp_problem.add_equation("integ(p) = 0") 
        self.evp_problem.add_equation("sigma*u + grad(p) - Pr*lap(u) - Pr*Ra*(te-Lambda*sa)*ez + u@grad(u_eq)+u_eq@grad(u) + tau_u = 0")
        self.evp_problem.add_equation("sigma*te - lap(te) - w + u@grad(te_eq)+u_eq@grad(te) + tau_te = 0")
        self.evp_problem.add_equation("sigma*sa - tau*lap(sa) - w + u@grad(sa_eq)+u_eq@grad(sa) + tau_sa = 0")
        # Integral constraints
        for v in ['u', 'te', 'sa']:
            self.evp_problem.add_equation(f"integ({v}) = 0")


class ShearedDiffusiveConvection(DoubleDiffusion):
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))  # ECSSolver, advdiff_precond

    ''' Thermohaline-shear instability in paper Radko (2019) '''
    z_shift_symmetry = False  # background shear A_s sin(2 pi z)
    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u') # velocity
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')
        
        unit_vectors = self.coords.unit_vector_fields(self.dist)
        if self.dim == 2:
            ex, ez = unit_vectors
            ey = None # Or a zero-field if needed
        else:
            ex, ey, ez = unit_vectors

        grad_u = de.grad(self.u)
        grad_te = de.grad(self.te)
        grad_sa = de.grad(self.sa)
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)
        lap_sa = de.div(grad_sa)

        dx = lambda A: de.Differentiate(A, self.coords['x']) 
        dz = lambda A: de.Differentiate(A, self.coords['z']) 
        z, = self.dist.local_grids(self.bases[-1])

        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param'); self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']

        A_s = np.sqrt((self.params['Lambda']-1.0)/self.params['Ri'])
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = A_s*np.sin(2*np.pi*z)
        self.shear_velocity = baru*ex

        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param, 'Ri': self.Ri_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'ux': self.u @ ex, 'w': self.u @ ez,
              'grad_u': grad_u, 'grad_te': grad_te, 'grad_sa': grad_sa, 
              'lap_u': lap_u, 'lap_te': lap_te, 'lap_sa': lap_sa,
              'dx': dx, 'dz': dz,
              'baru': baru,
             }
        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Governing Equations
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 
        if self.params.get('stokes', False):
            self.ivp_problem.add_equation("grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + tau_u = 0")
        else:
            self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*dz(baru)*ex + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + tau_u = - u@grad(u)")
        self.ivp_problem.add_equation("dt(te) + baru*dx(te) - (1.0/np.sqrt(Pr*Ra))*lap_te - w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) + baru*dx(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa - w + tau_sa = - u@grad(sa)")
        self.ivp_problem.add_equation("integ(u) = 0") 
        self.ivp_problem.add_equation("integ(te) = 0") 
        self.ivp_problem.add_equation("integ(sa) = 0") 
    def _diagnostics(self):
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        ux = self.u @ ex
        w = self.u @ ez
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        Lambda = self.params['Lambda']
        tau = self.params['tau']
        Ri = self.params['Ri']
        z, = self.dist.local_grids(self.bases[-1])
        dz = lambda A: de.Differentiate(A, self.coords['z']) 
        baru = self.dist.Field(bases=self.bases[-1])
        A_s = np.sqrt((Lambda-1.0)/Ri)
        baru['g'] = A_s*np.sin(2*np.pi*z)
        return {'Nu': 1 + de.Average(w*self.te)*np.sqrt(Pr*Ra),            # Nusselt number
                'Sh': 1 + de.Average(w*self.sa)*np.sqrt(Pr*Ra)/tau,        # Sherwood number
                'D': np.sqrt(Pr/Ra) * de.Average(self._grad_u2()),         # viscous dissipation of the deviation from the background shear
                'I_shear': de.Average(-ux * w * dz(baru)),                 # kinetic energy input by background shear
                'I': de.Average((self.te-Lambda*self.sa)*w),               # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),                              # ... by temperature-induced buoyancy
                'I_s': de.Average(-Lambda*self.sa*w)}                      # ... by salinity-induced buoyancy
        
    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        snapshots = solver.evaluator.add_file_handler(self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')

class WallShearedDiffusiveConvection(DoubleDiffusion):
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))  # ECSSolver, advdiff_precond

    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=self.bases[:-1])
        tau_te1 = self.dist.Field(name='tau_te1', bases=self.bases[:-1])
        tau_sa1 = self.dist.Field(name='tau_sa1', bases=self.bases[:-1])
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=self.bases[:-1])
        tau_te2 = self.dist.Field(name='tau_te2', bases=self.bases[:-1])
        tau_sa2 = self.dist.Field(name='tau_sa2', bases=self.bases[:-1])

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
        grad_sa = de.grad(self.sa) + ez*lift(tau_sa1) 
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)
        lap_sa = de.div(grad_sa)

        dx = lambda A: de.Differentiate(A, self.coords['x']) 
        dz = lambda A: de.Differentiate(A, self.coords['z']) 
        z, = self.dist.local_grids(self.bases[-1])
        Lz = self.bases[-1].bounds[1]
    
        # PARAMETERS / BACKGROUND FIELDS (The Knowns)
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param'); self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        Uw = 1.0/np.sqrt(self.params['Ri'])
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = (z-Lz/2)*Uw
        self.shear_velocity = baru*ex

        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param, 'Ri': self.Ri_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'ux': self.u @ ex, 'w': self.u @ ez,
              'uy': (self.u @ ey) if self.dim == 3 else None,
              'lift': lift,
              'grad_u': grad_u, 'grad_te': grad_te, 'grad_sa': grad_sa, 
              'lap_u': lap_u, 'lap_te': lap_te, 'lap_sa': lap_sa,
              'dx': dx, 'dz': dz,
              'baru': baru,
             }
        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u1, tau_te1, tau_sa1,
                tau_u2, tau_te2, tau_sa2]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Periodic Governing Equations
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 
        # velocity nondimensionalization by free-fall velocity
        # advection: plain grad, not grad_u etc.: the tau in them are not part of the state
        self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*dz(baru)*ex + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + lift(tau_u2) = - u@grad(u)")
        self.ivp_problem.add_equation("dt(te) + baru*dx(te) - (1.0/np.sqrt(Pr*Ra))*lap_te - w + lift(tau_te2) = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) + baru*dx(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa - w + lift(tau_sa2) = - u@grad(sa)")
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("sa(z='left') = 0")
        self.ivp_problem.add_equation("sa(z='right') = 0")
        if self.params['stress-free']:
            self.ivp_problem.add_equation("w(z='left') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='left') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='left') = 0")
            self.ivp_problem.add_equation("w(z='right') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='right') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='right') = 0")
        else: # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")
    def _diagnostics(self):
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        ux = self.u @ ex
        w = self.u @ ez
        Ra = self.params['Ra']
        Pr = self.params['Pr']
        Lambda = self.params['Lambda']
        tau = self.params['tau']
        Ri = self.params['Ri']
        Lz = self.bases[-1].bounds[1]
        Uw = 1.0/np.sqrt(Ri)
        dz = lambda A: de.Differentiate(A, self.coords['z']) 
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        tau_w = Uw+0.5*(h_mean(dz(ux))(z=0)+h_mean(dz(ux))(z=Lz)) # base shear Uw + perturbation
        slip = de.Average(dz(ux)) # zero for no-slip walls
        return {'Jt': 1.0-h_mean(dz(self.te))(z=0),                                       # heat flux at the wall
                'Js': 1.0-h_mean(dz(self.sa))(z=0),                                       # salt flux at the wall
                'Nu': 1+h_mean(np.sqrt(Pr*Ra)*w*self.te - dz(self.te))(z=Lz/2),           # Nusselt number, mid-plane
                'Sh': 1+h_mean(np.sqrt(Pr*Ra)/tau*w*self.sa - dz(self.sa))(z=Lz/2),       # Sherwood number, mid-plane
                'D': np.sqrt(Pr/Ra) * (Uw**2 + 2*Uw*slip + de.Average(self._grad_u2())),  # viscous dissipation of the whole flow
                'I_w': np.sqrt(Pr/Ra)*Uw*(tau_w + slip),                                  # kinetic energy input by wall-shear stress
                'I': de.Average((self.te-Lambda*self.sa)*w),                              # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),                                             # ... by temperature-induced buoyancy
                'I_s': de.Average(-Lambda*self.sa*w),                                     # ... by salinity-induced buoyancy
                'tau_w': tau_w}                                                           # wall-shear stress
        
    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        snapshots = solver.evaluator.add_file_handler(self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
