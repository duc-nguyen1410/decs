"""
Salt-finger convection in a fully periodic domain (validated model, paper submitted).
Builds on the shared DoubleDiffusion base in double_diffusion_base.py.
"""
import dedalus.public as de
import numpy as np
from .double_diffusion_base import DoubleDiffusion


class SaltFinger(DoubleDiffusion):
    salt_diffusivity = property(lambda self: self.params['tau'])  # ECSSolver, advdiff_precond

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
        self.Rrho_param = self.dist.Field(name='Rrho_param'); self.Rrho_param['g'] = self.params['Rrho']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Rrho': self.Rrho_param, 'tau': self.tau_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'w': self.u @ ez,
             }

        vars = [self.p, self.u, self.te, self.sa, 
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Periodic Governing Equations nondimensionalized by thermal-diffusion-scaled velocity kappaT/H
        self.ivp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0") 
        if self.params.get('stokes', False):
            self.ivp_problem.add_equation("grad(p) - Pr*lap(u) - Pr*Ra*(te-sa/Rrho)*ez + tau_u = 0")
        else:
            self.ivp_problem.add_equation("dt(u) + grad(p) - Pr*lap(u) - Pr*Ra*(te-sa/Rrho)*ez + tau_u = - u@grad(u)")
        if self.params.get('temperature_feedback', False):
            self.ivp_problem.add_equation("- lap(te) + w + tau_te = 0")
        else:
            self.ivp_problem.add_equation("dt(te) - lap(te) + w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - tau*lap(sa) + w + tau_sa = - u@grad(sa)")
        # Integral constraints for floating zero-means
        for v in ['u', 'te', 'sa']:
            self.ivp_problem.add_equation(f"integ({v}) = 0")
    def build_evp_problem(self, coupled=True):
        """Linearisation of the IVP about the base state (u_eq, te_eq, sa_eq), in a frame
        moving with velocity c (traveling waves): dt -> sigma, and -c.grad(q) wherever dt
        appears. Same options as the IVP ('stokes', 'temperature_feedback').
        coupled: base fields on all bases (any base state); False: z-only base fields
        (horizontally uniform base state, one EVP per horizontal wavenumber).
        Used by FluidModel.solve_evp; needs build_ivp_problem first (parameter fields)."""
        sigma = self.dist.Field(name='sigma')
        tau_p = self.dist.Field(name='tau_p_evp')
        tau_u = self.dist.VectorField(self.coords, name='tau_u_evp')
        tau_te = self.dist.Field(name='tau_te_evp')
        tau_sa = self.dist.Field(name='tau_sa_evp')
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        u_eq, te_eq, sa_eq = self.evp_base_fields(coupled)

        ns = {'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Rrho': self.Rrho_param, 'tau': self.tau_param,
              'ez': ez, 'w': self.u @ ez, 'c': self.evp_frame_velocity(),
              'u_eq': u_eq, 'te_eq': te_eq, 'sa_eq': sa_eq,
              'sigma': sigma, 'tau_p': tau_p, 'tau_u': tau_u, 'tau_te': tau_te, 'tau_sa': tau_sa}
        variables = [self.p, self.u, self.te, self.sa, tau_p, tau_u, tau_te, tau_sa]
        evp = de.EVP(variables, eigenvalue=sigma, namespace=ns)
        evp.add_equation("trace(grad(u)) + tau_p = 0")
        evp.add_equation("integ(p) = 0")
        if self.params.get('stokes', False):
            evp.add_equation("grad(p) - Pr*lap(u) - Pr*Ra*(te-sa/Rrho)*ez + tau_u = 0")
        else:
            evp.add_equation("sigma*u - c@grad(u) + grad(p) - Pr*lap(u) - Pr*Ra*(te-sa/Rrho)*ez"
                             " + u@grad(u_eq) + u_eq@grad(u) + tau_u = 0")
        if self.params.get('temperature_feedback', False):
            evp.add_equation("- lap(te) + w + tau_te = 0")
        else:
            evp.add_equation("sigma*te - c@grad(te) - lap(te) + w + u@grad(te_eq) + u_eq@grad(te) + tau_te = 0")
        evp.add_equation("sigma*sa - c@grad(sa) - tau*lap(sa) + w + u@grad(sa_eq) + u_eq@grad(sa) + tau_sa = 0")
        for v in ['u', 'te', 'sa']:
            evp.add_equation(f"integ({v}) = 0")
        return evp

    def _diagnostics(self):
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        w = self.u @ ez
        Ra = self.params['Ra']
        Pr = self.params['Pr']
        Rrho = self.params['Rrho']
        tau = self.params['tau']
        return {'Ft': de.Average(w*self.te),
                'Fs': de.Average(w*self.sa),
                'Nu': 1 - de.Average(w*self.te),                   # Nusselt number
                'Sh': 1 - de.Average(w*self.sa)/tau,               # Sherwood number
                'D': de.Average(Pr*self._grad_u2()),               # viscous dissipation
                'I': de.Average(Pr*Ra*(self.te-self.sa/Rrho)*w),   # kinetic energy input by buoyancy
                'I_t': de.Average(Pr*Ra*self.te*w),                # ... by temperature-induced buoyancy
                'I_s': de.Average(-Pr*Ra*self.sa*w/Rrho)}          # ... by salinity-induced buoyancy

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        snapshots = solver.evaluator.add_file_handler(self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
        snapshots.add_task(self.u, name='u')
