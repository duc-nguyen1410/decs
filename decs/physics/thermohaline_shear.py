"""
Thermohaline-shear instability, Radko (2019, JFM) (validated model, paper in preparation).

The domain, the fields and the output come from the shared class DoubleDiffusion
(double_diffusion_base.py). This file adds the equations, with their background shear, and the flow
properties.
"""
import dedalus.public as de
import numpy as np
from .double_diffusion_base import DoubleDiffusion


class ThermohalineShear(DoubleDiffusion):
    """Thermohaline-shear instability (Radko 2019, JFM): a horizontal flow with shear moves through a
    fluid in which cold fresh water lies above warm salty water.

    Base state: the background flow baru = sin(2 pi z) in x, and temperature and salinity that decrease
    upwards with the slopes -1 and -Lambda. The fields are the deviations from it, with w the vertical
    velocity:

        div(u) = 0
        dt(u)  + baru dx(u) + w dz(baru) ex + u.grad(u)
                                           = -grad(p) + Pr/Pe lap(u) + 4 pi^2 Ri/(Lambda-1) (te - sa) ez
        dt(te) + baru dx(te) + u.grad(te) - w        = 1/Pe lap(te)
        dt(sa) + baru dx(sa) + u.grad(sa) - Lambda w = tau/Pe lap(sa)

    Units: the wavelength and the amplitude of the background flow.

    Parameters (params):
        Pe       Peclet number: transport by the background flow / diffusion of heat
        Ri       Richardson number: stratification / square of the largest background shear
        Pr       Prandtl number: viscosity / diffusivity of heat
        Lambda   density ratio: effect of salinity on density / effect of temperature (not 1)
        tau      diffusivity of salt / diffusivity of heat
    Options (params, default False). If both of a pair are on, the first one is used.
      momentum:
        'stokes'                    no inertia: 0 = -grad(p) + Pr/Pe lap(u)
                                    + 4 pi^2 Ri/(Lambda-1) (te - sa) ez
        'infinite-Pr'               the same balance divided by Pr: 0 = -grad(p) + 1/Pe lap(u)
                                    + Ra/Pe^2 (te - sa) ez,  with Ra = 4 pi^2 Ri Pe^2/(Pr (Lambda-1))
      temperature:
        'zero-temp-feedback'        no transport by the flow or the shear: dt(te) - w = 1/Pe lap(te)
        'fully-zero-temp-feedback'  steady: -w = 1/Pe lap(te)

    State vector: u, te, sa.
    Boundary conditions: periodic in all directions, so the height Lz must be a whole number (the period
    of baru is 1). The box averages of u, te, sa and p are zero.
    """
    # baru depends on z, so a solution shifted in z is no longer a solution
    z_shift_symmetry = False
    # diffusivity of the salinity in the units of the model, for advdiff_precond of ECSSolver
    salt_diffusivity = property(lambda self: self.params['tau']/self.params['Pe'])

    @property
    def rebuild_params(self):
        """With 'infinite-Pr' the equations contain Ra, computed from these four (see FluidModel)."""
        return ('Ri', 'Pr', 'Pe', 'Lambda') if self.params.get('infinite-Pr', False) else ()

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms: extra unknown constants, one for each integral condition at the end (see
        # DoubleDiffusion). Not to be confused with the parameter tau.
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')

        unit_vectors = self.coords.unit_vector_fields(self.dist)
        if self.dim == 2:
            ex, ez = unit_vectors
            ey = None  # no y direction in 2-D
        else:
            ex, ey, ez = unit_vectors
        z, = self.dist.local_grids(self.bases[-1])

        grad_u = de.grad(self.u)
        grad_te = de.grad(self.te)
        grad_sa = de.grad(self.sa)
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)
        lap_sa = de.div(grad_sa)

        dx = lambda A: de.Differentiate(A, self.coords['x'])
        dz = lambda A: de.Differentiate(A, self.coords['z'])

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Pe_param = self.dist.Field(name='Pe_param'); self.Pe_param['g'] = self.params['Pe']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param')
        self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        if self.params.get('infinite-Pr', False):
            self.Ra_param = self.dist.Field(name='Ra_param')
            self.Ra_param['g'] = ((4*(np.pi**2)*self.params['Ri']*self.params['Pe']**2)
                                  / (self.params['Pr']*(self.params['Lambda']-1)))

        # Background flow
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = np.sin(2*np.pi*z)

        # Names used in the equation strings
        ns = {'np': np,
              'Pe': self.Pe_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'Ri': self.Ri_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'ux': self.u @ ex, 'w': self.u @ ez,
              'grad_u': grad_u, 'grad_te': grad_te, 'grad_sa': grad_sa,
              'lap_u': lap_u, 'lap_te': lap_te, 'lap_sa': lap_sa,
              'dx': dx, 'dz': dz,
              'baru': baru,
             }
        if self.params.get('infinite-Pr', False):
            ns.update({'Ra': self.Ra_param})
        # Background-shear terms. With real fields they stand on the left-hand side, where Dedalus treats
        # them implicitly. With complex fields (the copy that solve_evp builds) they must stand on the
        # right, explicit: the implicit product with baru(z) treats the highest +kz and -kz modes
        # differently, so a real flow grows an imaginary part. get_state drops that part, and the flow map
        # then depends on where it is restarted.
        def shear(term):
            """The term as text for the (left, right) side of an equation; one of the two is empty."""
            return (f" + {term}", "") if not self._complex else ("", f" - ({term})")
        (lu, ru), (lte, rte), (lsa, rsa) = (
            shear(t) for t in ("baru*dx(u) + w*dz(baru)*ex", "baru*dx(te)", "baru*dx(sa)"))
        self.shear_velocity = baru*ex
        vars = [self.p, self.u, self.te, self.sa,
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)

        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum
        if self.params.get('stokes', False):
            self.ivp_problem.add_equation("grad(p) - Pr/Pe*lap_u - (4*(np.pi**2)*Ri)/(Lambda-1)*(te-sa)*ez + tau_u = 0")
        elif self.params.get('infinite-Pr', False):
            self.ivp_problem.add_equation("grad(p) - 1.0/Pe*lap_u - Ra/(Pe**2)*(te-sa)*ez + tau_u = 0")
        else:
            self.ivp_problem.add_equation(f"dt(u){lu} + grad(p) - Pr/Pe*lap_u - (4*(np.pi**2)*Ri)/(Lambda-1)*(te-sa)*ez + tau_u = - u@grad(u){ru}")
        # Temperature
        if self.params.get('zero-temp-feedback', False):
            self.ivp_problem.add_equation("dt(te) - (1.0/Pe)*lap_te - w + tau_te = 0")
        elif self.params.get('fully-zero-temp-feedback', False):
            self.ivp_problem.add_equation("- (1.0/Pe)*lap_te - w + tau_te = 0")
        else:
            self.ivp_problem.add_equation(f"dt(te){lte} - (1.0/Pe)*lap_te - w + tau_te = - u@grad(te){rte}")
        # Salinity
        self.ivp_problem.add_equation(f"dt(sa){lsa} - (tau/Pe)*lap_sa - Lambda*w + tau_sa = - u@grad(sa){rsa}")
        # Zero averages: in a periodic box nothing else fixes them
        self.ivp_problem.add_equation("integ(u) = 0")
        self.ivp_problem.add_equation("integ(te) = 0")
        self.ivp_problem.add_equation("integ(sa) = 0")

    def set_cfl(self, solver):
        """Set up the adaptive time step (use_CFL)."""
        super().set_cfl(solver)
        if self._complex:  # here the background shear is explicit, so it limits the time step too
            self.CFL.add_velocity(self.shear_velocity)

    def build_evp_problem(self, coupled=True):
        """The eigenvalue problem (EVP) for small perturbations that grow like exp(sigma t).

        It is the linearisation of the initial-value problem (IVP) about the base state (u_eq, te_eq, sa_eq) on top of the
        background shear baru = sin(2 pi z), in a frame moving with velocity c (traveling
        waves): dt -> sigma, and -c.grad(q) wherever dt appears. Same options as the IVP
        ('stokes', 'infinite-Pr', 'zero-temp-feedback', 'fully-zero-temp-feedback').
        coupled: base fields on all bases (any base state); False: z-only base fields
        (horizontally uniform base state, one EVP per horizontal wavenumber).
        Used by FluidModel.solve_evp; needs build_ivp_problem first (parameter fields)."""
        sigma = self.dist.Field(name='sigma')
        tau_p = self.dist.Field(name='tau_p_evp')
        tau_u = self.dist.VectorField(self.coords, name='tau_u_evp')
        tau_te = self.dist.Field(name='tau_te_evp')
        tau_sa = self.dist.Field(name='tau_sa_evp')
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        z, = self.dist.local_grids(self.bases[-1])
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = np.sin(2*np.pi*z)
        u_eq, te_eq, sa_eq = self.evp_base_fields(coupled)

        ns = {'np': np, 'Pe': self.Pe_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param,
              'tau': self.tau_param, 'Ri': self.Ri_param,
              'ex': ex, 'ez': ez, 'w': self.u @ ez, 'c': self.evp_frame_velocity(),
              'dx': lambda A: de.Differentiate(A, self.coords['x']),
              'dz': lambda A: de.Differentiate(A, self.coords['z']),
              'baru': baru, 'u_eq': u_eq, 'te_eq': te_eq, 'sa_eq': sa_eq,
              'sigma': sigma, 'tau_p': tau_p, 'tau_u': tau_u, 'tau_te': tau_te, 'tau_sa': tau_sa}
        if self.params.get('infinite-Pr', False):
            ns['Ra'] = self.Ra_param
        variables = [self.p, self.u, self.te, self.sa, tau_p, tau_u, tau_te, tau_sa]
        evp = de.EVP(variables, eigenvalue=sigma, namespace=ns)
        evp.add_equation("trace(grad(u)) + tau_p = 0")
        evp.add_equation("integ(p) = 0")
        # Momentum
        if self.params.get('stokes', False):
            evp.add_equation("grad(p) - Pr/Pe*lap(u) - (4*(np.pi**2)*Ri)/(Lambda-1)*(te-sa)*ez + tau_u = 0")
        elif self.params.get('infinite-Pr', False):
            evp.add_equation("grad(p) - 1.0/Pe*lap(u) - Ra/(Pe**2)*(te-sa)*ez + tau_u = 0")
        else:
            evp.add_equation("sigma*u - c@grad(u) + baru*dx(u) + w*dz(baru)*ex + grad(p) - Pr/Pe*lap(u)"
                             " - (4*(np.pi**2)*Ri)/(Lambda-1)*(te-sa)*ez + u@grad(u_eq) + u_eq@grad(u) + tau_u = 0")
        # Temperature
        if self.params.get('zero-temp-feedback', False):
            evp.add_equation("sigma*te - c@grad(te) - (1.0/Pe)*lap(te) - w + tau_te = 0")
        elif self.params.get('fully-zero-temp-feedback', False):
            evp.add_equation("- (1.0/Pe)*lap(te) - w + tau_te = 0")
        else:
            evp.add_equation("sigma*te - c@grad(te) + baru*dx(te) - (1.0/Pe)*lap(te) - w"
                             " + u@grad(te_eq) + u_eq@grad(te) + tau_te = 0")
        # Salinity
        evp.add_equation("sigma*sa - c@grad(sa) + baru*dx(sa) - (tau/Pe)*lap(sa) - Lambda*w"
                         " + u@grad(sa_eq) + u_eq@grad(sa) + tau_sa = 0")
        for v in ['u', 'te', 'sa']:
            evp.add_equation(f"integ({v}) = 0")
        return evp

    def _diagnostics(self):
        """Flow properties, all of them volume averages."""
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        ux = self.u @ ex
        w = self.u @ ez
        Pr = self.params['Pr']
        Pe = self.params['Pe']
        Lambda = self.params['Lambda']
        tau = self.params['tau']
        Ri = self.params['Ri']
        z, = self.dist.local_grids(self.bases[-1])
        dz = lambda A: de.Differentiate(A, self.coords['z'])
        baru = self.dist.Field(bases=self.bases[-1])
        baru['g'] = np.sin(2*np.pi*z)  # background shear of the IVP (unit amplitude)
        buoyancy = (4*(np.pi**2)*Ri)/(Lambda-1)
        return {'Ft': de.Average(w*self.te),                    # heat flux
                'Fs': de.Average(w*self.sa),                    # salt flux
                'Nu': 1 + de.Average(w*self.te)*Pe,             # Nusselt number
                # Sherwood number: salt flux / conductive flux tau*Lambda/Pe (S_b = Lambda(1-z))
                'Sh': 1 + de.Average(w*self.sa)*Pe/(tau*Lambda),
                # viscous dissipation of the deviation from the background shear
                'D': Pr/Pe * de.Average(self._grad_u2()),
                'I_shear': de.Average(-ux * w * dz(baru)),      # kinetic energy input by background shear
                'I': buoyancy*de.Average((self.te-self.sa)*w),  # kinetic energy input by buoyancy
                'I_t': buoyancy*de.Average(self.te*w),          # ... by temperature-induced buoyancy
                'I_s': -buoyancy*de.Average(self.sa*w)}         # ... by salinity-induced buoyancy

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the fields every sim_dt time units, in the folder <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save profiles in z every sim_dt time units, in <odir>/meanprofiles: the horizontal averages, and
        the rms (root mean square) of the deviations from them."""
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        meanprofiles = solver.evaluator.add_file_handler(
            self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u), name='u')    # horizontally averaged velocity
        meanprofiles.add_task(h_mean(self.te), name='te')  # horizontally averaged temperature
        meanprofiles.add_task(h_mean(self.sa), name='sa')  # horizontally averaged salinity
        u_prime = self.u - h_mean(self.u)
        te_prime = self.te - h_mean(self.te)
        sa_prime = self.sa - h_mean(self.sa)
        meanprofiles.add_task(de.sqrt(h_mean(u_prime**2)), name="u_rms")
        meanprofiles.add_task(de.sqrt(h_mean(te_prime**2)), name="te_rms")
        meanprofiles.add_task(de.sqrt(h_mean(sa_prime**2)), name="sa_rms")
