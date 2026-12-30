"""
Double-diffusive models that have NOT been validated yet (not checked against published results):

    1. BoundedSaltFinger                salt fingers between walls
    2. DiffusiveConvection              diffusive convection, periodic (cannot be built: see the class)
    3. ShearedDiffusiveConvection       diffusive convection with a sinusoidal background shear, periodic
    4. WallShearedDiffusiveConvection   diffusive convection between two moving walls

The domain, the fields and the output come from the shared class DoubleDiffusion
(double_diffusion_base.py), which also explains the "tau terms". Validated models have their own files:
salt_finger.py, salt_finger_fraser.py and thermohaline_shear.py.

Units of all four models: height H of the domain, free-fall velocity sqrt(g beta_T Delta_T H), time
H / free-fall velocity. In the equations below w is the vertical velocity.
"""
import dedalus.public as de
import numpy as np
from .double_diffusion_base import DoubleDiffusion


# ----------------------------------------------------------------------
# 1. Salt fingers between walls
# ----------------------------------------------------------------------
class BoundedSaltFinger(DoubleDiffusion):
    """Salt fingers between a bottom and a top wall: warm salty water lies above cold fresh water.

    Base state: no flow, and temperature and salinity that increase upwards, T_b = S_b = z.
    The fields are the deviations from it:

        div(u) = 0
        dt(u)  + u.grad(u)      = -grad(p) + sqrt(Pr/Ra) lap(u) + (te - sa/Rrho) ez
        dt(te) + u.grad(te) + w = 1/sqrt(Pr Ra) lap(te)
        dt(sa) + u.grad(sa) + w = tau/sqrt(Pr Ra) lap(sa)

    Parameters (params):
        Ra     Rayleigh number: strength of the thermal buoyancy
        Pr     Prandtl number: viscosity / diffusivity of heat
        tau    diffusivity of salt / diffusivity of heat
        Rrho   density ratio: effect of temperature on density / effect of salinity
        Ri     must be given, but no equation uses it
        'stress-free'   type of the walls, see below (default False)

    State vector: u, te, sa.
    Boundary conditions: x (and y) periodic. At both walls te = sa = 0, and
        no-slip       u = 0
        stress-free   w = 0 and dz(ux) = 0 (in 3-D also dz(uy) = 0)
    The model needs bounded=True.
    """
    # diffusivity of the salinity in the units of the model, for advdiff_precond of ECSSolver
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        # (see DoubleDiffusion). Not to be confused with the parameter tau.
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
            ey = None  # no y direction in 2-D
        else:
            ex, ey, ez = unit_vectors

        # lift(tau) adds a tau term to the highest Chebyshev mode. With a tau term inside each gradient the
        # equations contain first derivatives in z only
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

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Rrho_param = self.dist.Field(name='Rrho_param'); self.Rrho_param['g'] = self.params['Rrho']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Rrho': self.Rrho_param, 'tau': self.tau_param,
              'Ri': self.Ri_param,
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
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum. The nonlinear terms use the plain grad, not grad_u etc.: these contain tau terms, which
        # are not part of the state
        self.ivp_problem.add_equation("dt(u) + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-sa/Rrho)*ez + lift(tau_u2) = - u@grad(u)")
        # Temperature and salinity
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*lap_te + w + lift(tau_te2) = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa + w + lift(tau_sa2) = - u@grad(sa)")
        # Walls: fixed temperature and salinity
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("sa(z='left') = 0")
        self.ivp_problem.add_equation("sa(z='right') = 0")
        # Walls: velocity
        if self.params.get('stress-free', False):
            self.ivp_problem.add_equation("w(z='left') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='left') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='left') = 0")
            self.ivp_problem.add_equation("w(z='right') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='right') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='right') = 0")
        else:  # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")

    def _diagnostics(self):
        """Flow properties: fluxes at the bottom wall and at mid-height, and volume averages."""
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
        return {'Jt': 1+h_mean(dz(self.te))(z=0),  # heat flux at the wall
                'Js': 1+h_mean(dz(self.sa))(z=0),  # salt flux at the wall
                'Nu': 1-h_mean(np.sqrt(Pr*Ra)*w*self.te - dz(self.te))(z=Lz/2),  # Nusselt number, mid-height
                'Sh': 1-h_mean(np.sqrt(Pr*Ra)/tau*w*self.sa - dz(self.sa))(z=Lz/2),  # Sherwood number
                'D': np.sqrt(Pr/Ra) * de.Average(self._grad_u2()),  # viscous dissipation
                'I': de.Average((self.te-self.sa/Rrho)*w),  # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),  # ... by temperature-induced buoyancy
                'I_s': de.Average(-self.sa*w/Rrho)}  # ... by salinity-induced buoyancy

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the fields every sim_dt time units, in the folder <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
        snapshots.add_task(self.u, name='u')


# ----------------------------------------------------------------------
# 2. Diffusive convection, periodic
# ----------------------------------------------------------------------
class DiffusiveConvection(DoubleDiffusion):
    """Diffusive convection: cold fresh water lies above warm salty water.

    This model cannot be built yet: build_evp_problem uses self.sigma, which is not defined anywhere, so
    the constructor stops with an AttributeError (except with build=False). It has no flow properties.

    Base state: no flow, and temperature and salinity that decrease upwards, T_b = S_b = -z.
    The fields are the deviations from it. Equations of the initial-value problem:

        div(u) = 0
        dt(u)  + u.grad(u)      = -grad(p) + sqrt(Pr/Ra) lap(u) + (te - Lambda sa) ez
        dt(te) + u.grad(te) - w = 1/sqrt(Pr Ra) lap(te)
        dt(sa) + u.grad(sa) - w = tau/sqrt(Pr Ra) lap(sa)

    Parameters (params):
        Ra       Rayleigh number: strength of the thermal buoyancy
        Pr       Prandtl number: viscosity / diffusivity of heat
        Lambda   density ratio: effect of salinity on density / effect of temperature
        tau      diffusivity of salt / diffusivity of heat

    State vector: u, te, sa.
    Boundary conditions: periodic in all directions. The box averages of u, te, sa and p are zero.
    """

    def build_problems(self):
        """Build both problems when the model is created."""
        self.build_ivp_problem()
        self.build_evp_problem()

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

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param')
        self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'w': self.u @ ez,
             }
        vars = [self.p, self.u, self.te, self.sa,
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum
        self.ivp_problem.add_equation("dt(u) + grad(p) - np.sqrt(Pr/Ra)*lap(u) - (te-Lambda*sa)*ez + tau_u = - u@grad(u)")
        # Temperature and salinity
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*lap(te) - w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - (tau/np.sqrt(Pr*Ra))*lap(sa) - w + tau_sa = - u@grad(sa)")
        # Zero averages: in a periodic box nothing else fixes them
        for v in ['u', 'te', 'sa']:
            self.ivp_problem.add_equation(f"integ({v}) = 0")

    def build_evp_problem(self):
        """The eigenvalue problem for perturbations that grow like exp(sigma t), linearised about
        (u_eq, te_eq, sa_eq). Unlike the initial-value problem it is written in units of the diffusion of
        heat (velocity kappa_T/H): viscosity Pr, buoyancy Pr Ra, diffusivities 1 and tau."""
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

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param')
        self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'ex': ex, 'ey': ey, 'ez': ez,
              'w': self.u @ ez,
              'u_eq': self.u_eq, 'te_eq': self.te_eq, 'sa_eq': self.sa_eq,
              'sigma': self.sigma
             }
        vars = [self.p, self.u, self.te, self.sa,
                tau_p, tau_u, tau_te, tau_sa]
        self.evp_problem = de.EVP(vars, eigenvalue=self.sigma, namespace=ns)
        self.evp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.evp_problem.add_equation("integ(p) = 0")
        self.evp_problem.add_equation("sigma*u + grad(p) - Pr*lap(u) - Pr*Ra*(te-Lambda*sa)*ez + u@grad(u_eq)+u_eq@grad(u) + tau_u = 0")
        self.evp_problem.add_equation("sigma*te - lap(te) - w + u@grad(te_eq)+u_eq@grad(te) + tau_te = 0")
        self.evp_problem.add_equation("sigma*sa - tau*lap(sa) - w + u@grad(sa_eq)+u_eq@grad(sa) + tau_sa = 0")
        # Zero averages
        for v in ['u', 'te', 'sa']:
            self.evp_problem.add_equation(f"integ({v}) = 0")


# ----------------------------------------------------------------------
# 3. Diffusive convection with a sinusoidal background shear, periodic
# ----------------------------------------------------------------------
class ShearedDiffusiveConvection(DoubleDiffusion):
    """Diffusive convection with a horizontal background flow: the thermohaline-shear instability of
    Radko (2019), as in ThermohalineShear, but in free-fall units.

    Base state: the background flow baru = A sin(2 pi z) in x with A = sqrt((Lambda-1)/Ri), and
    temperature and salinity that decrease upwards, T_b = S_b = -z. The fields are the deviations from it:

        div(u) = 0
        dt(u)  + baru dx(u) + w dz(baru) ex + u.grad(u)
                                              = -grad(p) + sqrt(Pr/Ra) lap(u) + (te - Lambda sa) ez
        dt(te) + baru dx(te) + u.grad(te) - w = 1/sqrt(Pr Ra) lap(te)
        dt(sa) + baru dx(sa) + u.grad(sa) - w = tau/sqrt(Pr Ra) lap(sa)

    Parameters (params):
        Ra       Rayleigh number: strength of the thermal buoyancy
        Pr       Prandtl number: viscosity / diffusivity of heat
        Lambda   density ratio: effect of salinity on density / effect of temperature (above 1)
        tau      diffusivity of salt / diffusivity of heat
        Ri       Richardson number: sets the amplitude A of the background flow
        'stokes'   True: no inertia, 0 = -grad(p) + sqrt(Pr/Ra) lap(u) + (te - Lambda sa) ez (default False)

    State vector: u, te, sa.
    Boundary conditions: periodic in all directions, so the height Lz must be a whole number (the period
    of baru is 1). The box averages of u, te, sa and p are zero.
    """
    # baru depends on z, so a solution shifted in z is no longer a solution
    z_shift_symmetry = False
    # diffusivity of the salinity in the units of the model, for advdiff_precond of ECSSolver
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))
    # set_param builds the equations again for these: the background flow depends on them (see FluidModel)
    rebuild_params = ('Ri', 'Lambda')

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

        grad_u = de.grad(self.u)
        grad_te = de.grad(self.te)
        grad_sa = de.grad(self.sa)
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)
        lap_sa = de.div(grad_sa)

        dx = lambda A: de.Differentiate(A, self.coords['x'])
        dz = lambda A: de.Differentiate(A, self.coords['z'])
        z, = self.dist.local_grids(self.bases[-1])

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param')
        self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']

        # Background flow
        A_s = np.sqrt((self.params['Lambda']-1.0)/self.params['Ri'])
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = A_s*np.sin(2*np.pi*z)
        self.shear_velocity = baru*ex

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'Ri': self.Ri_param,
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
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum
        if self.params.get('stokes', False):
            self.ivp_problem.add_equation("grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + tau_u = 0")
        else:
            self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*dz(baru)*ex + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + tau_u = - u@grad(u)")
        # Temperature and salinity
        self.ivp_problem.add_equation("dt(te) + baru*dx(te) - (1.0/np.sqrt(Pr*Ra))*lap_te - w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) + baru*dx(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa - w + tau_sa = - u@grad(sa)")
        # Zero averages: in a periodic box nothing else fixes them
        self.ivp_problem.add_equation("integ(u) = 0")
        self.ivp_problem.add_equation("integ(te) = 0")
        self.ivp_problem.add_equation("integ(sa) = 0")

    def _diagnostics(self):
        """Flow properties, all of them volume averages."""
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
        return {'Nu': 1 + de.Average(w*self.te)*np.sqrt(Pr*Ra),  # Nusselt number
                'Sh': 1 + de.Average(w*self.sa)*np.sqrt(Pr*Ra)/tau,  # Sherwood number
                # viscous dissipation of the deviation from the background shear
                'D': np.sqrt(Pr/Ra) * de.Average(self._grad_u2()),
                'I_shear': de.Average(-ux * w * dz(baru)),  # kinetic energy input by background shear
                'I': de.Average((self.te-Lambda*self.sa)*w),  # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),  # ... by temperature-induced buoyancy
                'I_s': de.Average(-Lambda*self.sa*w)}  # ... by salinity-induced buoyancy

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the fields every sim_dt time units, in the folder <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')


# ----------------------------------------------------------------------
# 4. Diffusive convection between two moving walls
# ----------------------------------------------------------------------
class WallShearedDiffusiveConvection(DoubleDiffusion):
    """Diffusive convection between a bottom and a top wall that move in opposite directions.

    Base state: the linear background flow baru = (z - Lz/2)/sqrt(Ri) in x, and temperature and salinity
    that decrease upwards, T_b = S_b = -z. The fields are the deviations from it:

        div(u) = 0
        dt(u)  + baru dx(u) + w dz(baru) ex + u.grad(u)
                                              = -grad(p) + sqrt(Pr/Ra) lap(u) + (te - Lambda sa) ez
        dt(te) + baru dx(te) + u.grad(te) - w = 1/sqrt(Pr Ra) lap(te)
        dt(sa) + baru dx(sa) + u.grad(sa) - w = tau/sqrt(Pr Ra) lap(sa)

    Parameters (params):
        Ra       Rayleigh number: strength of the thermal buoyancy
        Pr       Prandtl number: viscosity / diffusivity of heat
        Lambda   density ratio: effect of salinity on density / effect of temperature
        tau      diffusivity of salt / diffusivity of heat
        Ri       Richardson number: the background shear is 1/sqrt(Ri)
        'stress-free'   type of the walls, see below (must be given: True or False)

    State vector: u, te, sa.
    Boundary conditions: x (and y) periodic. At both walls te = sa = 0, and
        no-slip       u = 0
        stress-free   w = 0 and dz(ux) = 0 (in 3-D also dz(uy) = 0)
    The model needs bounded=True.
    """
    # diffusivity of the salinity in the units of the model, for advdiff_precond of ECSSolver
    salt_diffusivity = property(lambda self: self.params['tau']/np.sqrt(self.params['Pr']*self.params['Ra']))
    # set_param builds the equations again for these: the background flow depends on them (see FluidModel)
    rebuild_params = ('Ri',)

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms: extra unknowns that make room for the boundary conditions, one for each condition
        # (see DoubleDiffusion). Not to be confused with the parameter tau.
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
            ey = None  # no y direction in 2-D
        else:
            ex, ey, ez = unit_vectors

        # lift(tau) adds a tau term to the highest Chebyshev mode. With a tau term inside each gradient the
        # equations contain first derivatives in z only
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

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Ri_param = self.dist.Field(name='Ri_param'); self.Ri_param['g'] = self.params['Ri']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']
        self.Lambda_param = self.dist.Field(name='Lambda_param')
        self.Lambda_param['g'] = self.params['Lambda']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']

        # Background flow: the walls move with the velocities -Uw*Lz/2 and +Uw*Lz/2
        Uw = 1.0/np.sqrt(self.params['Ri'])
        baru = self.dist.Field(bases=self.bases[-1]); baru['g'] = (z-Lz/2)*Uw
        self.shear_velocity = baru*ex

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param, 'Pr': self.Pr_param, 'Lambda': self.Lambda_param, 'tau': self.tau_param,
              'Ri': self.Ri_param,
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
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum. The nonlinear terms use the plain grad, not grad_u etc.: these contain tau terms, which
        # are not part of the state
        self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*dz(baru)*ex + grad(p) - np.sqrt(Pr/Ra)*lap_u - (te-Lambda*sa)*ez + lift(tau_u2) = - u@grad(u)")
        # Temperature and salinity
        self.ivp_problem.add_equation("dt(te) + baru*dx(te) - (1.0/np.sqrt(Pr*Ra))*lap_te - w + lift(tau_te2) = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) + baru*dx(sa) - (tau/np.sqrt(Pr*Ra))*lap_sa - w + lift(tau_sa2) = - u@grad(sa)")
        # Walls: fixed temperature and salinity
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("sa(z='left') = 0")
        self.ivp_problem.add_equation("sa(z='right') = 0")
        # Walls: velocity
        if self.params['stress-free']:
            self.ivp_problem.add_equation("w(z='left') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='left') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='left') = 0")
            self.ivp_problem.add_equation("w(z='right') = 0")
            self.ivp_problem.add_equation("dz(ux)(z='right') = 0")
            if self.dim==3:
                self.ivp_problem.add_equation("dz(uy)(z='right') = 0")
        else:  # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")

    def _diagnostics(self):
        """Flow properties: fluxes and stresses at the walls, fluxes at mid-height, and volume averages."""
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
        tau_w = Uw+0.5*(h_mean(dz(ux))(z=0)+h_mean(dz(ux))(z=Lz))  # base shear Uw + perturbation
        slip = de.Average(dz(ux))  # zero for no-slip walls
        return {'Jt': 1.0-h_mean(dz(self.te))(z=0),  # heat flux at the wall
                'Js': 1.0-h_mean(dz(self.sa))(z=0),  # salt flux at the wall
                'Nu': 1+h_mean(np.sqrt(Pr*Ra)*w*self.te - dz(self.te))(z=Lz/2),  # Nusselt number, mid-height
                'Sh': 1+h_mean(np.sqrt(Pr*Ra)/tau*w*self.sa - dz(self.sa))(z=Lz/2),  # Sherwood number
                # viscous dissipation of the whole flow, background included
                'D': np.sqrt(Pr/Ra) * (Uw**2 + 2*Uw*slip + de.Average(self._grad_u2())),
                'I_w': np.sqrt(Pr/Ra)*Uw*(tau_w + slip),  # kinetic energy input by wall-shear stress
                'I': de.Average((self.te-Lambda*self.sa)*w),  # kinetic energy input by buoyancy
                'I_t': de.Average(self.te*w),  # ... by temperature-induced buoyancy
                'I_s': de.Average(-Lambda*self.sa*w),  # ... by salinity-induced buoyancy
                'tau_w': tau_w}  # wall-shear stress

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the fields every sim_dt time units, in the folder <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
