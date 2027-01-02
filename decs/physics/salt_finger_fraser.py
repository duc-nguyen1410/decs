"""
Salt-finger convection in a fully periodic box, in units of the finger width, with simpler (reduced)
models for slow diffusion of salt.

The units and the models are those of Fraser, van Kan, Knobloch, Julien & Liu (2025, JFM 1020 R1,
eqs 2.1-2.5 and section 4), "the paper" below. The units follow Xie, Julien & Knobloch (2017, section
3.1). The domain, the fields and the output come from the shared class DoubleDiffusion
(double_diffusion_base.py).

Units:
    length       d = (kT nu / g aT bT)^(1/4)   finger width (as in SaltFinger with Ra = 1)
    time         d^2 / kS                       salinity diffusion time
    velocity     kS / d
    temperature  tau bT d
    salinity     bS d / R
Full equations (paper 2.2-2.5; momentum multiplied by Sc and temperature divided by tau, so
that every dt has unit coefficient; p is Sc times the paper's pressure):
    dt u + u.grad u = -grad p + Sc (T - S) ez + Sc lap u,      div u = 0
    dt T + u.grad T + w/tau = lap T / tau
    dt S + u.grad S + R w   = lap S,                            R = 1 + eps
Parameters (params dict):
    Sc  = nu/kS = Pr/tau                      Schmidt number (Pr may be given instead)
    tau = kS/kT                               inverse Lewis number
    eps = R - 1,  R = 1/(Rrho tau)            supercriticality (0 = onset in an unbounded domain)
All three can be changed in place with set_param (e.g. continuation in 'eps').

Models (params['model'], default 'full'; paper section 4):
    'full'   the equations above, (2.2)-(2.5)
    'LPN'    low-Peclet-number limit: diagnostic temperature  lap T = w  (tau -> 0),
             full momentum equation
    'IFSC'   inertia-free salt convection (Xie et al. 2017; paper 4.1-4.2):
             lap T = w  and  0 = -grad p + Sc (T - S) ez + Sc lap u    (tau -> 0, Sc -> infinity)
    'MIFSC'  modified IFSC (paper 4.14-4.15): as IFSC, but the horizontal mean flow U(z, t)
             (the k_perp = 0 part of u) keeps its inertia and Reynolds stress,
                 dt U + dz <u' w'>_perp = Sc dz^2 U,
             while the fluctuations u' = u - U obey the inertia-free balance. Keeps the
             (helical) mean flow that IFSC loses.
S obeys (2.5) in full in every model. The reduced models are differential-algebraic (no dt on
T, nor on u or u'); tau then only enters the diagnostics. Units are those of the full model.

Relation to SaltFinger (Ra = 1, Pr = Sc tau, Rrho = 1/((1 + eps) tau)):
    t = tau t_SF,  u = u_SF/tau,  T = T_SF/tau,  S = (1 + eps) S_SF,  periods Tp = tau Tp_SF,
    <w S> = (1 + eps)/tau <w S>_SF,  <w T> = <w T>_SF/tau^2,  growth rates s = s_SF/tau.
    SaltFinger options: stokes + temperature_feedback = 'IFSC', temperature_feedback = 'LPN'.
"""
import dedalus.public as de
import numpy as np
from .double_diffusion_base import DoubleDiffusion

# the allowed values of params['model']
MODELS = ('full', 'LPN', 'IFSC', 'MIFSC')


class SaltFingerFraser(DoubleDiffusion):
    """Salt fingers in units of the finger width, with the full equations or a reduced model.

    Base state: no flow, and temperature and salinity that increase upwards. The fields are the
    deviations from it, with w the vertical velocity. Equations for params['model'] = 'full':

        div(u) = 0
        dt(u)  + u.grad(u)                = -grad(p) + Sc lap(u) + Sc (te - sa) ez
        dt(te) + u.grad(te) + w/tau       = lap(te)/tau
        dt(sa) + u.grad(sa) + (1 + eps) w = lap(sa)

    The reduced models 'LPN', 'IFSC' and 'MIFSC' are explained at the top of this file, with the units
    and the relation to SaltFinger.

    Parameters (params):
        Sc      Schmidt number: viscosity / diffusivity of salt. Pr may be given instead: Sc = Pr/tau
        tau     diffusivity of salt / diffusivity of heat
        eps     supercriticality: 0 at the onset of convection in an unbounded domain
        model   'full' (default), 'LPN', 'IFSC' or 'MIFSC'

    State vector: u, te, sa.
    Boundary conditions: periodic in all directions. The box averages of u, te, sa and p are zero.
    """
    # diffusivity of the salinity: 1 in the units of this model. For advdiff_precond of ECSSolver
    salt_diffusivity = 1.0

    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        """Check the parameters, then build the model. Same arguments as FluidModel (decs/physics/base.py)."""
        params = dict(params)
        if 'Sc' not in params:
            if 'Pr' not in params:
                raise KeyError("SaltFingerFraser needs 'Sc' (or 'Pr') in params")
            params['Sc'] = params['Pr']/params['tau']
        params.pop('Pr', None)                       # Sc is the only viscosity parameter
        for key in ('tau', 'eps'):
            if key not in params:
                raise KeyError(f"SaltFingerFraser needs '{key}' in params")
        if 'stokes' in params or 'temperature_feedback' in params:
            raise KeyError("SaltFingerFraser: set params['model'] to 'LPN', 'IFSC' or 'MIFSC' "
                           "instead of 'stokes' / 'temperature_feedback'")
        names = {m.lower(): m for m in MODELS}
        model = str(params.get('model', 'full')).lower()
        if model not in names:
            raise ValueError(f"params['model'] = {params['model']!r}; choose one of {MODELS}")
        params['model'] = names[model]
        super().__init__(params, sizes, bounds, bounded, dealias, comm)

    @property
    def model_name(self):
        """'full', 'LPN', 'IFSC' or 'MIFSC'."""
        return self.params['model']

    def _hmean(self, A):
        """Horizontal average: the k_perp = 0 part of A. Written with Integrate, because
        Dedalus (3.0) cannot take dt of an Average (no new_operand) but can of an Integrate."""
        if self.dim == 2:
            return de.Integrate(A, 'x')/self.bounds[0]
        return de.Integrate(A, ('x', 'y'))/(self.bounds[0]*self.bounds[1])

    def _equations(self, evp):
        """The equations of the chosen model, as a list of strings for Dedalus.
        evp=False: the initial-value problem (IVP), with dt(q) and the nonlinear terms on the right.
        evp=True: the eigenvalue problem (EVP), linearised about u_eq, te_eq, sa_eq in a frame moving with c:
        dt(q) -> sigma*q - c@grad(q), and u@grad(q) -> u@grad(q_eq) + u_eq@grad(q) on the left."""
        model = self.model_name
        if evp:
            dt = lambda q: f"sigma*{q} - c@grad({q})"
            adv = lambda q: f" + u@grad({q}_eq) + u_eq@grad({q}) = 0"
            adv_mean = " + hmean(u@grad(u_eq) + u_eq@grad(u)) = 0"
        else:
            dt = lambda q: f"dt({q})"
            adv = lambda q: f" = - u@grad({q})"
            adv_mean = " = - hmean(u@grad(u))"
        # pressure, viscosity and buoyancy: the same in every model
        forcing = "grad(p) - Sc*lap(u) - Sc*(te - sa)*ez + tau_u"
        # Mass conservation; the average of p is free, so set it to zero
        eqs = ["trace(grad(u)) + tau_p = 0", "integ(p) = 0"]
        # Momentum
        if model in ('full', 'LPN'):
            eqs.append(f"{dt('u')} + {forcing}" + adv('u'))
        elif model == 'IFSC':                        # (4.2): inertia-free momentum
            eqs.append(f"{forcing} = 0")
        else:                                        # MIFSC (4.14)-(4.15): only the mean flow has inertia
            eqs.append(f"{dt('hmean(u)')} + {forcing}" + adv_mean)
        # Temperature
        if model == 'full':
            eqs.append(f"{dt('te')} - lap(te)/tau + w/tau + tau_te" + adv('te'))
        else:                                        # (4.1): diagnostic temperature
            eqs.append("- lap(te) + w + tau_te = 0")
        # Salinity
        eqs.append(f"{dt('sa')} - lap(sa) + (1 + eps)*w + tau_sa" + adv('sa'))
        # Zero averages: in a periodic box nothing else fixes them
        eqs += [f"integ({v}) = 0" for v in ('u', 'te', 'sa')]
        return eqs

    def build_ivp_problem(self):
        """Set up the equations of the chosen model as the initial-value problem self.ivp_problem."""
        # Tau terms: extra unknown constants, one for each integral condition at the end (see
        # DoubleDiffusion). Not to be confused with the parameter tau.
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')
        ez = self.coords.unit_vector_fields(self.dist)[-1]

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Sc_param = self.dist.Field(name='Sc_param'); self.Sc_param['g'] = self.params['Sc']
        self.tau_param = self.dist.Field(name='tau_param'); self.tau_param['g'] = self.params['tau']
        self.eps_param = self.dist.Field(name='eps_param'); self.eps_param['g'] = self.params['eps']

        ns = {'np': np, 'Sc': self.Sc_param, 'tau': self.tau_param, 'eps': self.eps_param,
              'ez': ez, 'w': self.u @ ez, 'hmean': self._hmean}
        vars = [self.p, self.u, self.te, self.sa,
                tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(vars, namespace=ns)
        for eq in self._equations(evp=False):
            self.ivp_problem.add_equation(eq)

    def build_evp_problem(self, coupled=True):
        """The eigenvalue problem (EVP) for small perturbations that grow like exp(sigma t).

        It is the linearisation of the initial-value problem (IVP) about the base state (u_eq, te_eq, sa_eq), in a frame
        moving with velocity c (traveling waves), for the same model as the IVP. Eigenvalues
        are growth rates in units of kS/d^2. coupled: base fields on all bases; False: z-only
        base fields. Used by FluidModel.solve_evp; needs build_ivp_problem first."""
        sigma = self.dist.Field(name='sigma')
        tau_p = self.dist.Field(name='tau_p_evp')
        tau_u = self.dist.VectorField(self.coords, name='tau_u_evp')
        tau_te = self.dist.Field(name='tau_te_evp')
        tau_sa = self.dist.Field(name='tau_sa_evp')
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        u_eq, te_eq, sa_eq = self.evp_base_fields(coupled)

        ns = {'Sc': self.Sc_param, 'tau': self.tau_param, 'eps': self.eps_param,
              'ez': ez, 'w': self.u @ ez, 'c': self.evp_frame_velocity(), 'hmean': self._hmean,
              'u_eq': u_eq, 'te_eq': te_eq, 'sa_eq': sa_eq,
              'sigma': sigma, 'tau_p': tau_p, 'tau_u': tau_u, 'tau_te': tau_te, 'tau_sa': tau_sa}
        variables = [self.p, self.u, self.te, self.sa, tau_p, tau_u, tau_te, tau_sa]
        evp = de.EVP(variables, eigenvalue=sigma, namespace=ns)
        for eq in self._equations(evp=True):
            evp.add_equation(eq)
        return evp

    def _diagnostics(self):
        """Volume averages. Ft = <w T>, Fs = <w S> (the paper's fluxes). Nu = 1 - tau^2 <w T>
        and Sh = 1 - <w S>/R are the same numbers as in SaltFinger. Kinetic energy budget
        d<|u|^2/2>/dt = I - D, with I = Sc <(T - S) w> = I_t + I_s and D = Sc <|grad u|^2>."""
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        w = self.u @ ez
        Sc, tau, R = self.params['Sc'], self.params['tau'], 1 + self.params['eps']
        return {'Ft': de.Average(w*self.te),
                'Fs': de.Average(w*self.sa),
                'Nu': 1 - tau**2*de.Average(w*self.te),          # Nusselt number
                'Sh': 1 - de.Average(w*self.sa)/R,               # Sherwood number
                'D': de.Average(Sc*self._grad_u2()),             # viscous dissipation
                'I': de.Average(Sc*(self.te - self.sa)*w),       # kinetic energy input by buoyancy
                'I_t': de.Average(Sc*self.te*w),                 # ... by temperature-induced buoyancy
                'I_s': de.Average(-Sc*self.sa*w)}                # ... by salinity-induced buoyancy

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save the fields every sim_dt time units, in the folder <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.te, name='te')
        snapshots.add_task(self.sa, name='sa')
        snapshots.add_task(self.u, name='u')

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save horizontal averages (profiles in z) every sim_dt time units, in <odir>/meanprofiles."""
        if self.dim == 2:
            h_mean = lambda A: de.Average(A, 'x')
        else:
            h_mean = lambda A: de.Average(A, ('x', 'y'))
        meanprofiles = solver.evaluator.add_file_handler(
            self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u), name='u')    # horizontally averaged velocity
        meanprofiles.add_task(h_mean(self.te), name='te')  # horizontally averaged temperature
        meanprofiles.add_task(h_mean(self.sa), name='sa')  # horizontally averaged salinity
