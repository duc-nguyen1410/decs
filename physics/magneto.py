"""
Convection of an electrically conducting fluid in a strong vertical magnetic field (magnetoconvection).

"Quasi-static" means that the field made by the currents in the fluid is so weak that only the imposed
vertical field counts. The induction equation then reduces to Ohm's law with an electric potential Phi.
The motion through the imposed field drives a current J, and the Lorentz force J x ez brakes the flow.

How to read this file
---------------------
    1. Onset of convection   critical Rayleigh number, used to scale Ra
    2. Full model            MagnetoConvection                      domain and fields, 2-D or 3-D
                             BoundedQuasiStaticMagnetoConvection    equations and output (validated)
    3. Single-mode model     MagnetoConvection_SingleMode           fields and state vector, 1-D in z
                             BoundedQuasiStaticMagnetoConvection_SingleMode   equations (not validated)

The physics is in the docstrings of the two Bounded... classes. "Tau terms" are extra unknowns that make
room for the boundary conditions; physics/double_diffusion_base.py explains them.
"""
import dedalus.public as de
import numpy as np
import matplotlib.pyplot as plt
from .base import FluidModel


# ======================================================================
# 1. Onset of convection
# ======================================================================
def critical_wavenumbers(Q):
    """Horizontal wavenumber k_c at which convection starts first, for the Chandrasekhar number Q: the
    positive real roots of 2 k^6 + 3 pi^2 k^4 - (pi^6 + Q pi^4) = 0, as a list."""
    coeffs = [2, 0, 3 * np.pi**2, 0, 0, 0, -(np.pi**6 + Q * np.pi**4)]  # of k^6, k^5, ..., k^0
    roots = np.roots(coeffs)
    real_roots = [r.real for r in roots if np.isreal(r) and r.real > 0]
    return real_roots


def critical_rayleigh(Q_val):
    """Rayleigh number at which convection starts, for the Chandrasekhar number Q_val (eq. 2.7 of Yan et
    al. 2019). With the option 'scale_Ra_c' the models measure Ra in units of it."""
    k_c = critical_wavenumbers(Q_val)[0]  # the first real root
    Ra_c = (np.pi**2 + k_c**2) / k_c**2 * ((np.pi**2 + k_c**2)**2 + np.pi**2 * Q_val)
    return Ra_c


# ======================================================================
# 2. Full model
# ======================================================================
class MagnetoConvection(FluidModel):
    """Domain and fields of magnetoconvection in 2-D or 3-D. The equations are in the class below.

    Fields, all of them deviations from the base state:
        u     velocity: (ux, uz) in 2-D, (ux, uy, uz) in 3-D
        Phi   electric potential (used in 3-D only)
        te    temperature
        p     pressure
    State vector (self.fields), in this order:
        2-D   u, te
        3-D   u, Phi, te
    """
    # lap(Phi) is the vertical vorticity. So Phi changes sign in a reflection in x or y and keeps it in a
    # reflection in z, while the other scalars do the opposite (see SymmetryOps in symmetry.py)
    pseudoscalars = ('Phi',)

    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        """Same arguments as FluidModel (physics/base.py)."""
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        # the fields, created in build_fields (*_eq: base state of an eigenvalue problem)
        self.p = None
        self.u = None
        self.u_eq = None
        self.te = None
        self.te_eq = None
        self.Phi = None
        self.Phi_eq = None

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
            x_basis = de.RealFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)
        else:
            x_basis = de.ComplexFourier(self.coords['x'], size=Nx, bounds=(0, Lx), dealias=self.dealias)

        # y: only in 3-D, always periodic
        if self.dim == 3:
            self.y_basis = None
            if not self._complex:
                y_basis = de.RealFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)
            else:
                y_basis = de.ComplexFourier(self.coords['y'], size=Ny, bounds=(0, Ly), dealias=self.dealias)

        # z: walls (Chebyshev) or periodic (Fourier)
        self.z_basis = None
        if self.bounded:
            z_basis = de.ChebyshevT(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            if not self._complex:
                z_basis = de.RealFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)
            else:
                z_basis = de.ComplexFourier(self.coords['z'], size=Nz, bounds=(0, Lz), dealias=self.dealias)

        self.bases = None
        if self.dim == 2:
            self.bases = (x_basis, z_basis)
        else:
            self.bases = (x_basis, y_basis, z_basis)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields. The fields *_eq hold the
        base state of an eigenvalue problem."""
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.u_eq = self.dist.VectorField(self.coords, name='u_eq', bases=self.bases)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.te_eq = self.dist.Field(name='te_eq', bases=self.bases)
        self.Phi = self.dist.Field(name='Phi', bases=self.bases)
        self.Phi_eq = self.dist.Field(name='Phi_eq', bases=self.bases)

        # Order of the state vector. te comes last, because preview() plots the last field
        if self.dim==3:
            self.fields = [self.u, self.Phi, self.te]
            self.eq_fields = [self.u_eq, self.Phi_eq, self.te_eq]
        else:
            self.fields = [self.u, self.te]
            self.eq_fields = [self.u_eq, self.te_eq]


class BoundedQuasiStaticMagnetoConvection(MagnetoConvection):
    """Convection between a hot bottom wall and a cold top wall in a strong vertical magnetic field.

    Base state: no flow, and a temperature that decreases upwards with the slope -1. The fields are the
    deviations from it, with w the vertical velocity and R = Ra (or Ra Ra_c with 'scale_Ra_c'):

        div(u) = 0
        dt(u)  + u.grad(u)      = -grad(p) + sqrt(Pr/R) lap(u) + te ez + Q sqrt(Pr/R) J x ez
        dt(te) + u.grad(te) - w = 1/sqrt(Pr R) lap(te)

    J is the electric current. In 3-D it follows from Ohm's law, and no charge may pile up, div(J) = 0:

        J = -grad(Phi) + u x ez
        lap(Phi) = div(u x ez)

    In 2-D (x, z) the potential drops out: J x ez = -ux ex.

    Units: height H of the layer, free-fall velocity sqrt(g beta_T Delta_T H), time H / free-fall velocity.

    Parameters (params):
        Ra   Rayleigh number: strength of the thermal buoyancy
        Pr   Prandtl number: viscosity / diffusivity of heat
        Q    Chandrasekhar number: strength of the magnetic field
    Options (params, default False):
        'scale_Ra_c'    Ra is given in units of the critical value Ra_c(Q), see critical_rayleigh
        'stress-free'   type of the walls, see below

    State vector: u, te in 2-D; u, Phi, te in 3-D.
    Boundary conditions: x (and y) periodic. At both walls
        temperature   te = 0
        no-slip       u = 0
        stress-free   w = 0 and dz(ux) = 0 (in 3-D also dz(uy) = 0)
        insulating    dz(Phi) = 0 (3-D)
    The box averages of p and Phi are zero. The model needs bounded=True.
    """

    @property
    def slow_scalars(self):
        """The temperature, for advdiff_precond of ECSSolver (see FluidModel)."""
        Rac = critical_rayleigh(self.params['Q']) if self.params.get('scale_Ra_c', False) else 1.0
        return {'te': 1/np.sqrt(self.params['Pr']*self.params['Ra']*Rac)}

    @property
    def rebuild_params(self):
        """With 'scale_Ra_c' the equations contain Ra_c(Q) (see FluidModel)."""
        return ('Q',) if self.params.get('scale_Ra_c', False) else ()

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms, one for each boundary condition or integral condition (see double_diffusion_base.py)
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.VectorField(self.coords, name='tau_u1', bases=self.bases[:-1])
        tau_te1 = self.dist.Field(name='tau_te1', bases=self.bases[:-1])
        tau_u2 = self.dist.VectorField(self.coords, name='tau_u2', bases=self.bases[:-1])
        tau_te2 = self.dist.Field(name='tau_te2', bases=self.bases[:-1])
        if self.dim == 3:
            tau_Phi1 = self.dist.Field(name='tau_Phi1', bases=self.bases[:-1])
            tau_Phi2 = self.dist.Field(name='tau_Phi2', bases=self.bases[:-1])
            tau_Phi_gauge = self.dist.Field(name='tau_Phi_gauge')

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
        lap_u = de.div(grad_u)
        lap_te = de.div(grad_te)

        # Lorentz force J x ez, with the current J = -grad(Phi) + u x ez (Ohm's law)
        if self.dim == 3:
            grad_Phi = de.grad(self.Phi) + ez*lift(tau_Phi1)
            lap_Phi = de.div(grad_Phi)
            J = - grad_Phi + de.cross(self.u, ez)
            Lorentz_force = de.cross(J, ez)
        else:
            # In 2-D no equation for Phi is needed. With u = (ux, 0, w), u x ez = -ux ey, which does not
            # change in y. So div(J) = 0 gives lap(Phi) = 0, and with insulating walls grad(Phi) = 0.
            # What is left is J = -ux ey, and J x ez = -ux ex.
            Lorentz_force = - (self.u @ ex) * ex

        dx = lambda A: de.Differentiate(A, self.coords['x'])
        dz = lambda A: de.Differentiate(A, self.coords['z'])

        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        Rac = critical_rayleigh(Q) if self.params.get('scale_Ra_c', False) else 1.0

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = Ra
        self.Rac_param = self.dist.Field(name='Rac_param'); self.Rac_param['g'] = Rac
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = Pr
        self.Q_param = self.dist.Field(name='Q_param'); self.Q_param['g'] = Q

        # Names used in the equation strings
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
        # Unknowns
        vars = [self.p, self.u, self.te,
                tau_p, tau_u1, tau_te1,
                tau_u2, tau_te2]
        if self.dim == 3:
            vars += [self.Phi, tau_Phi1, tau_Phi2, tau_Phi_gauge]
            ns.update({'lap_Phi': lap_Phi})

        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Momentum. The nonlinear terms use the plain grad, not grad_u etc.: these contain tau terms, which
        # are not part of the state
        self.ivp_problem.add_equation("dt(u) + grad(p) - Q*np.sqrt(Pr/(Ra*Rac))*Lorentz_force - te*ez - np.sqrt(Pr/(Ra*Rac))*lap_u + lift(tau_u2) = - u@grad(u)")
        # Temperature
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*(Ra*Rac)))*lap_te - w + lift(tau_te2) = - u@grad(te)")
        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")

        # Electric potential: div(J) = 0. The average of Phi is free, so set it to zero
        if self.dim == 3:
            # div(u x ez) stands on the left (implicit). On the right, Phi would lag behind u within a
            # time step, and the scheme would only be first order.
            self.ivp_problem.add_equation("lap_Phi - div(cross(u, ez)) + lift(tau_Phi2) + tau_Phi_gauge = 0")
            self.ivp_problem.add_equation("integ(Phi) = 0")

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
        # Walls: fixed temperature
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        # Walls: insulating, no current through them
        if self.dim == 3:
            self.ivp_problem.add_equation("dz(Phi)(z='left') = 0")
            self.ivp_problem.add_equation("dz(Phi)(z='right') = 0")

    def _flow_property_operators(self):
        """The flow properties as Dedalus operators, {name: operator}, without the factors that contain
        parameters: get_flow_properties multiplies by these later.

        The operators are built once and kept until the fields change. Building them anew on every call
        leaks MPI communicators in 3-D (each CrossProduct creates GhostBroadcasters, which call Cart.Sub),
        and long 3-D continuations then stop with 'Too many communicators'."""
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
        # Nusselt number: heat flux at the bottom wall
        ops['Nu_p'] = 1 - h_mean(dz(self.te))(z=0)
        # average of te^2
        ops['te2'] = de.Average(self.te**2)
        # average of |grad u|^2, all components: viscous dissipation without the factor sqrt(Pr/Ra)
        grad_u = de.grad(self.u)
        ops['grad_u2'] = de.Average(sum(de.dot(grad_u @ e, grad_u @ e)
                                        for e in self.coords.unit_vector_fields(self.dist)))
        # kinetic energy input by buoyancy
        ops['I'] = de.Average(self.te*w)
        # work of the Lorentz force, (J x ez).u, without the factor Q*sqrt(Pr/Ra)
        if self.dim == 2:
            # J x ez = -ux ex, as in build_ivp_problem
            ops['lorentz_u'] = de.Average(-ux*ux)
        else:
            J = - de.grad(self.Phi) + de.cross(self.u, ez)  # Ohm's law
            ops['lorentz_u'] = de.Average(de.dot(de.cross(J, ez), self.u))
        self._fp_ops, self._fp_ops_key = ops, key
        return ops

    def get_flow_properties(self):
        """Values for the current state, {name: float}. Under MPI only process 0 gets them, the others get
        an empty dictionary.
            Nu_p      Nusselt number: heat flux at the bottom wall
            L2_temp   sqrt of the average of te^2
            D         viscous dissipation
            I         kinetic energy input by buoyancy
            I_j       work of the Lorentz force (not positive: it brakes the flow)
        """
        Q = self.params['Q']
        Pr = self.params['Pr']
        Ra = self.params['Ra']
        if self.params.get('scale_Ra_c', False):
            Ra = Ra*critical_rayleigh(Q)
        c = np.sqrt(Pr/Ra)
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
        """Save the velocity and the temperature every sim_dt time units, in <odir>/snapshots."""
        snapshots = solver.evaluator.add_file_handler(
            self.odir+'snapshots', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        snapshots.add_task(self.u, name='u')
        snapshots.add_task(self.te, name='te')

    def set_flowproperties(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save Nu, D and I (see get_flow_properties; Nu is Nu_p there) every sim_dt time units, in
        <odir>/flowproperties."""
        Ra = self.params['Ra']
        if self.params.get('scale_Ra_c', False):
            Ra = Ra*critical_rayleigh(self.params['Q'])
        ops = self._flow_property_operators()
        flowproperties = solver.evaluator.add_file_handler(
            self.odir+'flowproperties', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        flowproperties.add_task(ops['Nu_p'], name='Nu')
        flowproperties.add_task(np.sqrt(self.params['Pr']/Ra)*ops['grad_u2'], name='D')
        flowproperties.add_task(ops['I'], name='I')

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        """Save horizontal averages (profiles in z) every sim_dt time units, in <odir>/meanprofiles."""
        if self.dim == 2:
            h_mean = lambda A: de.Average(A,'x')
        else:
            h_mean = lambda A: de.Average(A,('x', 'y'))
        ex = self.coords.unit_vector_fields(self.dist)[0]
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        meanprofiles = solver.evaluator.add_file_handler(
            self.odir+'meanprofiles', sim_dt=sim_dt, max_writes=max_writes, mode=mode)
        meanprofiles.add_task(h_mean(self.u@ex), name='u')
        meanprofiles.add_task(h_mean(self.u@ez), name='w')  # zero: div(u) = 0 and w = 0 at the walls
        meanprofiles.add_task(h_mean(self.te), name='te')


# ======================================================================
# 3. Single-mode model
# ======================================================================
class MagnetoConvection_SingleMode(FluidModel):
    """Fields and state vector of the single-mode model. The equations are in the class below.

    The idea: keep the horizontal average of the flow and one horizontal wave with the wavenumbers
    (kx, ky). Only the dependence on z remains, so the model is one-dimensional:

        ux = U0(z,t) + u(z,t) exp(i kx x + i ky y) + c.c.      (c.c.: complex conjugate)
        uy = V0(z,t) + v(z,t) exp(i kx x + i ky y) + c.c.
        uz =           w(z,t) exp(i kx x + i ky y) + c.c.
        te = T0(z,t) + te(z,t) exp(i kx x + i ky y) + c.c.     (temperature)

    State vector (self.fields), in this order: u, v, w, U0, V0, te, T0. The amplitudes u, v, w, te are
    complex and stored as real part, then imaginary part; the averages U0, V0, T0 are real. With Nz grid
    points this makes 11 Nz real numbers.

    sizes = (Nz,), bounds = (Lz,) and bounded=True are required.
    """

    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        """Same arguments as FluidModel (physics/base.py)."""
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        # the fields, created in build_fields; names with 0 are horizontal averages
        # pressure
        self.p = None
        # velocity
        self.U0 = None
        self.V0 = None
        self.u = None
        self.v = None
        self.w = None
        # electric current
        self.Jx0 = None
        self.Jy0 = None
        self.Jz0 = None
        self.Jx = None
        self.Jy = None
        self.Jz = None
        # temperature
        self.T0 = None
        self.te = None
        # electric potential
        self.Phi0 = None
        self.Phi = None

        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """Create the coordinate z, the distributor and the Chebyshev basis in z (self.bases)."""
        if self.dim == 1:
            Nz, = self.sizes
            Lz, = self.bounds
            self.coords = de.Coordinate('z')
        else:
            raise ValueError("Sizes and bounds in single-mode ansatz must be length 1.")

        # the amplitudes are complex, so all fields are
        if self.dist is None:
            self.dist = de.Distributor(self.coords, dtype=np.complex128, comm=self.comm)

        if self.bounded:
            z_basis = de.ChebyshevT(self.coords, size=Nz, bounds=(0, Lz), dealias=self.dealias)
        else:
            raise ValueError("The single-mode ansatz needs a bounded domain.")
        self.bases = (z_basis,)

    def build_fields(self):
        """Create the fields, and list those of the state vector in self.fields. All but p are put on the
        dealiased grid."""
        # pressure
        self.p = self.dist.Field(name='p', bases=self.bases)
        # velocity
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
        # electric current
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
        # temperature
        self.T0 = self.dist.Field(name='T0', bases=self.bases)
        self.T0.change_scales(self.dealias)
        self.te = self.dist.Field(name='te', bases=self.bases)
        self.te.change_scales(self.dealias)
        # electric potential
        self.Phi0 = self.dist.Field(name='Phi0', bases=self.bases)
        self.Phi0.change_scales(self.dealias)
        self.Phi = self.dist.Field(name='Phi', bases=self.bases)
        self.Phi.change_scales(self.dealias)

        # order of the state vector; p, the current and Phi follow from these fields
        self.fields = [self.u, self.v, self.w, self.U0, self.V0, \
                       self.te, self.T0]

    # ------------------------------------------------------------------
    # State vector. Newton, continuation and stability work on real vectors. The amplitudes (u, v, w, te)
    # are complex, the horizontal averages (U0, V0, T0) real. The state therefore holds the real part and
    # the imaginary part of each amplitude, and the averages, so that the solvers see the whole state.
    # ------------------------------------------------------------------
    complex_fields = ('u', 'v', 'w', 'te')

    def size(self, dealias=False):
        """Number of real numbers in the state vector (on the dealiased grid if dealias is True)."""
        n = int(np.prod(self.get_grid_shape(dealias=dealias)))
        return n*sum(2 if f.name in self.complex_fields else 1 for f in self.fields)

    def _pack(self, fields_data):
        """One real vector from the complex grid values of all fields (list in the order of self.fields)."""
        parts = []
        for field, g in zip(self.fields, fields_data):
            parts.append(g.real.ravel())
            if field.name in self.complex_fields:
                parts.append(g.imag.ravel())
        return np.concatenate(parts)

    def get_state(self, dealias=False):
        """The current state as a real vector (on the dealiased grid if dealias is True)."""
        data = []
        for field in self.fields:
            if not dealias: field.change_scales(1.0)
            data.append(field.allgather_data('g'))
        return self._pack(data)

    def current_state(self):
        """The same as get_state(), but read from copies of the fields. This is safe inside a flow_map
        callback, where the solver's own fields must keep their layout."""
        return self._pack([self._grid_data(field.copy()) for field in self.fields])

    def set_state(self, state_vector):
        """Load a state vector into the fields: the reverse of get_state()."""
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
        """d/dx (k = kx) or d/dy (k = ky) of the state x: i k times each amplitude, 0 for the averages."""
        self.set_state(x)
        data = []
        for field in self.fields:
            field.change_scales(1.0)
            g = field.allgather_data('g')
            data.append(1j*k*g if field.name in self.complex_fields else np.zeros_like(g))
        return self._pack(data)

    def x_derivative(self, x):
        """Derivative of the state x in the direction x, as a state vector."""
        return self._phase_derivative(x, self.params['kx'])

    def y_derivative(self, x):
        """Derivative of the state x in the direction y, as a state vector."""
        return self._phase_derivative(x, self.params['ky'])

    def preview(self):
        """Plot the temperature over one wavelength, in the direction of the wavevector (kx, ky)."""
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
            # temperature = T0(z) + te(z) * exp(i*k*s) + c.c. = T0 + 2*Re(te*exp(i*k*s))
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
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()
            else:
                self.preview_im.set_array(temperature.ravel())
                v_min, v_max = np.min(temperature), np.max(temperature)
                self.preview_im.set_clim(vmin=v_min, vmax=v_max)
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()


class BoundedQuasiStaticMagnetoConvection_SingleMode(MagnetoConvection_SingleMode):
    """The model BoundedQuasiStaticMagnetoConvection, reduced to one horizontal wave (not validated).

    The class above explains the form of the solution. Put it into the full equations and keep only the
    horizontal average and the wave (kx, ky): products that give twice the wavenumber are dropped. With
    k2 = kx^2 + ky^2, R = Ra (or Ra Ra_c with 'scale_Ra_c') and * for the complex conjugate:

      wave (amplitudes)
        i kx u + i ky v + dz(w) = 0
        dt(u)  = -i kx p + sqrt(Pr/R) (dz^2 - k2) u + Q sqrt(Pr/R) Jy - i (kx U0 + ky V0) u - w dz(U0)
        dt(v)  = -i ky p + sqrt(Pr/R) (dz^2 - k2) v - Q sqrt(Pr/R) Jx - i (kx U0 + ky V0) v - w dz(V0)
        dt(w)  = -dz(p)  + sqrt(Pr/R) (dz^2 - k2) w + te              - i (kx U0 + ky V0) w
        dt(te) = w + 1/sqrt(Pr R) (dz^2 - k2) te                      - i (kx U0 + ky V0) te - w dz(T0)
      horizontal averages
        dt(U0) = sqrt(Pr/R) dz^2 U0 + Q sqrt(Pr/R) Jy0 - dz(w* u + w u*)
        dt(V0) = sqrt(Pr/R) dz^2 V0 - Q sqrt(Pr/R) Jx0 - dz(w* v + w v*)
        dt(T0) = 1/sqrt(Pr R) dz^2 T0                  - dz(w* te + w te*)
      electric current, from Ohm's law J = -grad(Phi) + u x ez with div(J) = 0
        Jx = v - i kx Phi,   Jy = -u - i ky Phi,   Jz = -dz(Phi)
        i kx Jx + i ky Jy + dz(Jz) = 0
        Jx0 = V0,   Jy0 = -U0

    Parameters (params): Ra, Pr, Q and the options 'scale_Ra_c' and 'stress-free' as in the full model, and
        kx, ky   horizontal wavenumbers. They are fixed numbers in the equations: set_param does not
                 change them there, so make a new model for other values.

    State vector: u, v, w, U0, V0, te, T0 (see the class above).
    Boundary conditions at both walls:
        w = te = T0 = 0,  dz(Phi) = 0 (insulating)
        no-slip       u = v = U0 = V0 = 0
        stress-free   dz(u) = dz(v) = dz(U0) = dz(V0) = 0
    The average of the pressure amplitude p over z is zero.
    """

    @property
    def rebuild_params(self):
        """The wavenumbers are numbers in the equations; with 'scale_Ra_c' also Ra_c(Q) (see FluidModel)."""
        return ('kx', 'ky') + (('Q',) if self.params.get('scale_Ra_c', False) else ())

    def build_ivp_problem(self):
        """Set up the equations of the class docstring as the initial-value problem self.ivp_problem."""
        # Tau terms, two for each equation of second order in z
        tau_p = self.dist.Field(name='tau_p')
        tau_u1 = self.dist.Field(name='tau_u1'); tau_u2 = self.dist.Field(name='tau_u2')
        tau_v1 = self.dist.Field(name='tau_v1'); tau_v2 = self.dist.Field(name='tau_v2')
        tau_w1 = self.dist.Field(name='tau_w1'); tau_w2 = self.dist.Field(name='tau_w2')
        tau_U01 = self.dist.Field(name='tau_U01'); tau_U02 = self.dist.Field(name='tau_U02')
        tau_V01 = self.dist.Field(name='tau_V01'); tau_V02 = self.dist.Field(name='tau_V02')
        tau_te1 = self.dist.Field(name='tau_te1'); tau_te2 = self.dist.Field(name='tau_te2')
        tau_T01 = self.dist.Field(name='tau_T01'); tau_T02 = self.dist.Field(name='tau_T02')
        tau_Phi1 = self.dist.Field(name='tau_Phi1'); tau_Phi2 = self.dist.Field(name='tau_Phi2')

        # lift1, lift2 add a tau term to the highest and to the second highest Chebyshev mode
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
        # Ra_param holds Ra as given (Ra/Ra_c with scale_Ra_c), so that set_param('Ra', ...) can write it
        # directly. The name Ra in the equations is the product Ra*Rac, as in the full model.
        Rac = critical_rayleigh(Q) if self.params.get('scale_Ra_c', False) else 1.0

        # Parameters, stored as fields <name>_param so that set_param can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = Ra
        self.Rac_param = self.dist.Field(name='Rac_param'); self.Rac_param['g'] = Rac
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = Pr
        self.Q_param = self.dist.Field(name='Q_param'); self.Q_param['g'] = Q

        # Names used in the equation strings
        ns = {'np': np,
              'Ra': self.Ra_param*self.Rac_param, 'Pr': self.Pr_param, 'Q': self.Q_param,
              'kx': self.params['kx'], 'ky': self.params['ky'],
              'k2': self.params['kx']**2 + self.params['ky']**2,
              'dz': dz,
              'i': i, 'conj': conj,
              'lift1': lift1, 'lift2': lift2,
             }
        # Unknowns
        vars = [self.p, tau_p,
                self.U0, tau_U01, tau_U02, self.u, tau_u1, tau_u2,
                self.V0, tau_V01, tau_V02, self.v, tau_v1, tau_v2,
                self.w, tau_w1, tau_w2,
                self.T0, tau_T01, tau_T02, self.te, tau_te1, tau_te2,
                self.Jx0, self.Jy0, self.Jx, self.Jy, self.Jz,
                self.Phi, tau_Phi1, tau_Phi2]

        self.ivp_problem = de.IVP(vars, namespace=ns)
        # Where the tau terms enter, as in the full model: tau_*1 in the first derivative, tau_*2 in the
        # equation itself, and mass conservation uses the same dz(w) with its tau term. The other way, both
        # of them directly in each equation (lift1 + lift2), made the flow between stress-free walls blow up.

        # Momentum of the wave: u, v, w
        self.ivp_problem.add_equation("dt(u) + i*kx*p - np.sqrt(Pr/Ra)*(dz(dz(u)+lift1(tau_u1))-k2*u) - Q*np.sqrt(Pr/Ra)*Jy + lift1(tau_u2) = - U0*i*kx*u - V0*i*ky*u - w*dz(U0)")
        self.ivp_problem.add_equation("dt(v) + i*ky*p - np.sqrt(Pr/Ra)*(dz(dz(v)+lift1(tau_v1))-k2*v) + Q*np.sqrt(Pr/Ra)*Jx + lift1(tau_v2) = - U0*i*kx*v - V0*i*ky*v - w*dz(V0)")
        self.ivp_problem.add_equation("dt(w) + dz(p) - np.sqrt(Pr/Ra)*(dz(dz(w)+lift1(tau_w1))-k2*w) - te  + lift1(tau_w2) = - U0*i*kx*w - V0*i*ky*w")
        # Mass conservation of the wave
        self.ivp_problem.add_equation("i*kx*u+i*ky*v+dz(w) + lift1(tau_w1) + tau_p = 0")
        # Momentum of the horizontal averages
        self.ivp_problem.add_equation("dt(U0) - np.sqrt(Pr/Ra)*dz(dz(U0)+lift1(tau_U01)) - Q*np.sqrt(Pr/Ra)*Jy0 + lift1(tau_U02) = -dz(conj(w)*u+w*conj(u))")
        self.ivp_problem.add_equation("dt(V0) - np.sqrt(Pr/Ra)*dz(dz(V0)+lift1(tau_V01)) + Q*np.sqrt(Pr/Ra)*Jx0 + lift1(tau_V02) = -dz(conj(w)*v+w*conj(v))")
        # Temperature: wave, then horizontal average
        self.ivp_problem.add_equation("dt(te) - (1.0/np.sqrt(Pr*Ra))*(dz(dz(te)+lift1(tau_te1))-k2*te) - w + lift1(tau_te2) = - U0*i*kx*te - V0*i*ky*te - w*dz(T0)")
        self.ivp_problem.add_equation("dt(T0) - (1.0/np.sqrt(Pr*Ra))*dz(dz(T0)+lift1(tau_T01)) + lift1(tau_T02) = -dz(conj(w)*te+w*conj(te))")
        # Electric current and potential of the wave: Ohm's law, then div(J) = 0
        self.ivp_problem.add_equation("Jx + i*kx*Phi = v")
        self.ivp_problem.add_equation("Jy + i*ky*Phi = - u")
        self.ivp_problem.add_equation("Jz + dz(Phi) = 0")
        self.ivp_problem.add_equation("i*kx*Jx + i*ky*Jy + dz(Jz) + lift1(tau_Phi1) + lift2(tau_Phi2) = 0")
        # Electric current of the horizontal averages
        self.ivp_problem.add_equation("Jx0 = V0")
        self.ivp_problem.add_equation("Jy0 = - U0")
        # Set the average of p over z to zero
        self.ivp_problem.add_equation("integ(p) = 0")

        # Walls: velocity
        self.ivp_problem.add_equation("w(z='left') = 0")
        self.ivp_problem.add_equation("w(z='right') = 0")
        if self.params.get('stress-free', False):
            self.ivp_problem.add_equation("dz(u)(z='left') = 0")
            self.ivp_problem.add_equation("dz(u)(z='right') = 0")
            self.ivp_problem.add_equation("dz(v)(z='left') = 0")
            self.ivp_problem.add_equation("dz(v)(z='right') = 0")
            self.ivp_problem.add_equation("dz(U0)(z='left') = 0")
            self.ivp_problem.add_equation("dz(U0)(z='right') = 0")
            self.ivp_problem.add_equation("dz(V0)(z='left') = 0")
            self.ivp_problem.add_equation("dz(V0)(z='right') = 0")
        else:  # no-slip
            self.ivp_problem.add_equation("u(z='left') = 0")
            self.ivp_problem.add_equation("u(z='right') = 0")
            self.ivp_problem.add_equation("v(z='left') = 0")
            self.ivp_problem.add_equation("v(z='right') = 0")
            self.ivp_problem.add_equation("U0(z='left') = 0")
            self.ivp_problem.add_equation("U0(z='right') = 0")
            self.ivp_problem.add_equation("V0(z='left') = 0")
            self.ivp_problem.add_equation("V0(z='right') = 0")

        # Walls: fixed temperature
        self.ivp_problem.add_equation("te(z='left') = 0")
        self.ivp_problem.add_equation("te(z='right') = 0")
        self.ivp_problem.add_equation("T0(z='left') = 0")
        self.ivp_problem.add_equation("T0(z='right') = 0")
        # Walls: insulating, no current through them
        self.ivp_problem.add_equation("dz(Phi)(z='left') = 0")
        self.ivp_problem.add_equation("dz(Phi)(z='right') = 0")

    def get_flow_properties(self):
        """Nusselt number (heat flux at the bottom wall) of the current state, {'Nu_p': float}. Under MPI
        only process 0 gets it, the others get an empty dictionary."""
        dz = lambda A: de.Differentiate(A, self.coords)
        Nu_p = 1-dz(self.T0)(z=0)
        Nu_p_val = Nu_p.evaluate()['g'].real
        if self.dist.comm.rank == 0:
            return {'Nu_p': float(Nu_p_val.item())}
        else:
            return {}
