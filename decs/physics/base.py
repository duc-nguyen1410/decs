"""
FluidModel: the class that every flow model of DECS inherits.

The idea
--------
The solver in decs/ecs_core/ does not know any physics. It only asks a model to run the flow for some
time and to hand back the result as one long vector, the state x. FluidModel does all of this once,
for every flow. A model such as SaltFinger only adds its own grid, fields and equations.

What a model must provide
-------------------------
    create_domain()          self.coords, self.dist and self.bases: the axes and the grid
    build_fields()           self.fields: the fields that form the state, velocity first
    build_ivp_problem()      self.ivp_problem: the equations in time (IVP: initial value problem)
    get_flow_properties()    dictionary of numbers for the log, such as the Nusselt number

Its __init__ calls FluidModel.__init__, then create_domain() and build_fields(). A model may add
build_evp_problem(coupled) (the linearised equations, for solve_evp) and set_snapshots,
set_flowproperties, set_meanprofiles (what a simulation writes to files).
docs/new_problem.md shows how to write a model.

What a model gets from this class
---------------------------------
    get_state, set_state                  between the fields and the vector x
    flow_map(x0, T)                       run the flow from x0 for the time T
    x_derivative, l2norm, ...             derivatives and simple measures of a state
    solve_evp                             growth rates of small disturbances of a steady state
    save_state, load_state                files, from state_io.py
    apply_symmetry, translation_ax, ...   shifts, reflections and rotations, from symmetry.py

How a simulation runs
---------------------
    flow_map(x0, T)
        _new_ivp_solver     take the Dedalus solver, put x0 into the fields, set the time to 0
        _integrate          take time steps until T: equal steps, or steps chosen from the velocity
        get_state           collect the fields into the vector that is returned

How to read this file
---------------------
    1. Set-up               options, building the equations, changing a parameter
    2. The state vector     between the fields and x, and first states
    3. Time integration     flow_map and its steps: the heart of the class
    4. Derivatives and measures of a state
    5. Linear stability     from the eigenvalue problem (EVP)
    6. Plots

Several processes (MPI) may share the work. Each one then holds a part of every field, but the
vector x is complete on all of them. Nearly all functions must therefore be called by all processes.
"""
import numpy as np
import dedalus.public as de
from mpi4py import MPI
import gc
import matplotlib.pyplot as plt
from .domain import components, directions_of
from .symmetry import SymmetryOps, fourier_on_grid
from .state_io import StateIO
from .factor_memory import give_back_memory
import os
import time
import logging
logger = logging.getLogger(__name__)


class EVPTooLargeError(MemoryError):
    """The eigenvalue problem would not fit in memory (raised before anything is built)."""


def available_memory():
    """Memory available now, in bytes (Linux /proc/meminfo, else total physical memory)."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1])*1024
    except OSError:
        pass
    try:
        return os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return float('inf')


class _ReusedCommunicators(MPI.Cartcomm):
    """The process grid of Dedalus, which makes each group of processes (a sub-communicator) only once.

    Dedalus asks for a new group for almost every product in the equations and never releases it. MPI has
    room for about 2000, so a continuation that builds the equations again at every point would stop with
    "Too many communicators". The groups are used for one broadcast at a time, so they can be shared."""
    def Sub(self, remain_dims):
        groups = self.__dict__.setdefault('groups', {})
        key = tuple(bool(keep) for keep in remain_dims)
        if key not in groups:
            groups[key] = super().Sub(remain_dims)
        return groups[key]


class _BuildOnInit(type):
    """Makes Model(...) build the equations after the last line of the model's own __init__.

    FluidModel.__init__ cannot do it, because it runs first: the grid and the fields do not exist
    yet. Model(..., build=False) leaves the equations out, for models used only to load, regrid or
    compare states."""
    def __call__(cls, *args, build=True, **kwargs):
        model = super().__call__(*args, **kwargs)
        if build:
            model._reuse_communicators()
            model.build_problems()
        return model


class FluidModel(StateIO, SymmetryOps, metaclass=_BuildOnInit):
    """Base class of all flow models: state vector, time integration, derivatives, linear stability.

        model = SaltFinger(params, sizes=(128, 128), bounds=(0.6, 1.0))
        x = model.flow_map(model.get_state(), 0.1)      # the state after the time 0.1
    """
    # Fields are real (float64, RealFourier). solve_evp needs complex fields (complex128,
    # ComplexFourier) and runs on a copy of the model made from _complex_class().
    _complex = False
    # Set it to False in models periodic in z whose equations depend on z (e.g. a background shear
    # baru(z)): a z shift of a solution is then no solution, and d/dz is not a neutral direction.
    z_shift_symmetry = True

    # Parameters from which the model computes something else, such as a background flow, when it builds its
    # equations: set_param then builds the equations again. Other parameters are changed in place.
    rebuild_params = ()

    @property
    def slow_scalars(self):
        """{field name: diffusivity} of the scalars that diffuse slowly, for the option advdiff_precond of
        ECSSolver. Here: salinity, if the model has a salt_diffusivity. Override it for other scalars.

        Each scalar s must obey ds/dt + (U + u).grad(s) = diffusivity*lap(s) + linear terms, with
        s = 0 on walls."""
        return {'sa': self.salt_diffusivity} if hasattr(self, 'salt_diffusivity') else {}

    # ==================================================================
    # 1. Set-up
    # ==================================================================
    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        """
        params  : dictionary of physical parameters (Ra, Pr, ...) and options; the options are in
                  _set_run_options
        sizes   : number of grid points, (Nx, Nz) or (Nx, Ny, Nz). In other domains than a box: one number
                  for each direction of the grid, see decs/physics/domain.py
        bounds  : size of the box, (Lx, Lz) or (Lx, Ly, Lz)
        bounded : True: walls below and above (Chebyshev polynomials in z). False: periodic in z
                  (Fourier modes)
        dealias : products of fields are computed on a grid finer by this factor, so that they do
                  not create false large-scale motion (aliasing)
        comm    : the MPI processes that share the model (default MPI.COMM_WORLD)

        The equations are built right after construction; Model(..., build=False) skips that.
        Fields are real (dtype=float64, de.RealFourier), for simulations and for the ECS solver.
        solve_evp needs complex fields and builds a complex copy of the model itself.
        """
        self.comm = MPI.COMM_WORLD if comm is None else comm
        self.params = params
        self.sizes = sizes
        self.bounds = bounds
        self.dim = len(sizes)
        self.bounded = bounded
        self.dealias = dealias
        self._set_run_options((params or {}).get)

        # Set by create_domain(), build_fields() and build_ivp_problem() of the model
        self.coords = None
        self.dist = None
        self.bases = None
        self.fields = []             # the fields that form the state vector: [u, ...]
        self.ivp_problem = None
        self.shear_velocity = None   # background flow on top of fields[0], set by the models that have one
        self._ivp_cache = None       # (ivp_problem, IVP solver, scheme) reused by flow_map / t_derivative

        # For the eigenvalue problem (EVP) of part 5
        self.eq_fields = []          # base state of the EVP (same layout as self.fields)
        self.eq_fields_z = None      # z-only copies, for base states that do not vary horizontally
        self.evp_problem = None
        self._evp_problems = {}      # coupled (True/False) -> EVP built by build_evp_problem
        self.frame_velocity = None   # constant vector field: velocity of the co-moving frame (TW)
        self._evp_serial = None      # (key, single-process copy) for coupled EVPs under MPI
        self._evp_complex = None     # (key, complex copy) for solve_evp on a model with real fields

        # The window of preview()
        self.preview_fig = None
        self.preview_ax = None
        self.preview_im = None

    def _set_run_options(self, option):
        """The options in params that are not physics. option(name, default) reads one of them."""
        self.init_dt = option('init_dt', 2e-4)     # time step (with use_CFL: the first one)
        # Time scheme: only Runge-Kutta schemes, which remember nothing from earlier steps. The solver
        # is used again for every run, and a scheme with a memory (SBDF2, ...) would mix the runs.
        self.time_scheme = option('time_scheme', 'RK222')
        if self.time_scheme not in ('RK222', 'RK443'):
            raise ValueError(f"time_scheme must be 'RK222' or 'RK443', got {self.time_scheme!r}")
        self.odir = option('odir', "sim_output/")  # output folder
        self.ext = option('ext', '.nc')            # type of the state files: '.nc' or '.h5'

        # Time step chosen during the run from the velocity (CFL condition: the flow should not
        # cross more than a part of a grid cell in one step)
        self.use_CFL = option('use_CFL', False)
        self.CFL = None
        self.CFL_cadence = option('cadence', 10)       # choose a new step every so many steps
        self.CFL_safety = option('safety', 0.5)        # part of a grid cell crossed in one step
        self.CFL_threshold = option('threshold', 0.05)  # smaller relative changes are ignored
        self.CFL_min_change = option('min_change', 0.5)  # new step / old step, at least
        self.CFL_max_change = option('max_change', 1.5)  # new step / old step, at most
        self.CFL_max_dt = option('max_dt', 0.1)        # largest step

        # What save_time_dependent_solution writes
        self.save_snapshots = option('save_snapshots', False)
        self.save_flowproperties = option('save_flowproperties', False)
        self.save_meanprofiles = option('save_meanprofiles', False)

    def build_problems(self):
        """Build the equations in time (build_ivp_problem, required). The EVP is optional: solve_evp
        builds it on first use when the model defines build_evp_problem(coupled)."""
        self.build_ivp_problem()

    # Methods that a model writes only if it uses the feature. Without them: a clear error message.
    def _missing(self, method, feature):
        raise NotImplementedError(f"{feature} needs the method {method} in the class {type(self).__name__}. "
                                  f"See docs/new_problem.md.")

    def create_domain(self):
        self._missing('create_domain', 'Changing the size of the box')

    def build_fields(self):
        self._missing('build_fields', 'Changing the size of the box')

    def build_evp_problem(self, coupled=True):
        self._missing('build_evp_problem', 'solve_evp')

    def set_snapshots(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        self._missing('set_snapshots', 'The option save_snapshots')

    def set_flowproperties(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        self._missing('set_flowproperties', 'The option save_flowproperties')

    def set_meanprofiles(self, solver, sim_dt=1.0, max_writes=1000, mode='overwrite'):
        self._missing('set_meanprofiles', 'The option save_meanprofiles')

    def set_param(self, name, value):
        """Change a parameter of the model, e.g. set_param('Ra', 2e5).

        Box sizes ('Lx', 'Ly', 'Lz', or 'Aspect' = Lx/Lz): the grid, the fields and the equations are
        built again, so the state is lost. Physical parameters: params[name], the attribute <name>
        and, inside the equations, the field <name>_param get the new value; for a parameter in
        rebuild_params the equations are built again and the state is kept. Other names: the attribute of
        that name is set."""
        logger.info(f"Setting parameter {name} = {value}")
        GEOMETRY_PARAMS = {'Lx', 'Ly', 'Lz', 'Aspect'}

        if name in GEOMETRY_PARAMS:
            self._set_box_size(name, value)
            self.create_domain()
            self.build_fields()
            self._rebuild_problems()
            logger.info(f"Geometry parameter '{name}' updated to {value}. Full domain & problem rebuilt.")

        elif name in self.params:
            self.params[name] = value
            setattr(self, name, value)
            attr_name = f"{name}_param"
            if name in self.rebuild_params:
                self._rebuild_problems()
                logger.info(f"Parameter '{name}' updated to {value}. Problem rebuilt.")
            elif hasattr(self, attr_name):
                param_field = getattr(self, attr_name)
                param_field['g'] = value
                self._ivp_cache = None  # parameter fields are built into the solver's matrices
                logger.info(f"Parameter '{name}' updated to {value}")
            else:
                logger.info(f"Parameter '{name}' doesn't exist inside model!")

        elif hasattr(self, name):
            setattr(self, name, value)
        else:
            raise KeyError(f"Parameter '{name}' is unknown (not in self.params or model attributes).")

    def _rebuild_problems(self):
        """Build the equations again. First let go of everything made from the old ones, to free its memory."""
        self.ivp_problem = None
        self._ivp_cache = None
        self.evp_problem, self._evp_problems = None, {}
        self.eq_fields_z = self.frame_velocity = None
        gc.collect()
        self.comm.Barrier()
        self._reuse_communicators()
        self.build_problems()

    def _reuse_communicators(self):
        """Let the equations share their MPI communicators (see _ReusedCommunicators)."""
        if not isinstance(self.dist.comm_cart, _ReusedCommunicators):
            self.dist.comm_cart = _ReusedCommunicators(self.dist.comm_cart)

    def _set_box_size(self, name, value):
        """Put a new 'Lx', 'Ly', 'Lz' or 'Aspect' into self.bounds. 'Aspect' = Lx/Lz (= Ly/Lz in 3-D)
        keeps Lz."""
        if name == 'Ly' and self.dim == 2:
            raise ValueError("A 2-D model has no Ly.")
        bounds_list = list(self.bounds)
        if name in ('Lx', 'Ly', 'Lz'):
            bounds_list[self.letters.index(name[1].lower())] = value
        elif name == 'Aspect':
            lz = bounds_list[-1]
            bounds_list[0] = value * lz
            if self.dim == 3:
                bounds_list[1] = value * lz
        self.bounds = tuple(bounds_list)

    # ==================================================================
    # 2. The state vector
    # ==================================================================
    # The state x is one real vector: the grid values of all fields, one field after the other in the
    # order of self.fields, a vector field one component after the other. Within a component the
    # index of z runs fastest.

    def get_grid_shape(self, dealias=False):
        """Number of grid points, (Nx, Nz) or (Nx, Ny, Nz); with dealias=True those of the finer grid."""
        return tuple(points.size for _, points in self.grid_axes(dealias))

    def grid_axes(self, dealias=False):
        """The grid points of every direction, as a list of (name, points): x, (y,) z in a box, phi and
        r in a disk. With dealias=True those of the finer grid."""
        scale = self.dealias if dealias else 1
        points = [p for basis in self.bases for p in basis.global_grids(self.dist, (scale,)*basis.dim)]
        return [(direction.name, p) for direction, p in zip(self.directions, points)]

    @property
    def directions(self):
        """The directions of the grid, read from self.bases: see decs/physics/domain.py."""
        return directions_of(self.bases)

    @property
    def letters(self):
        """The solver's names for the directions of the grid (in ax, Rxsearch, sx, ...), in the order of the
        grid. In a pipe or between cylinders, the grid is (z, phi, r), and z keeps its name."""
        if self.dim == 1:
            return ('z',)
        if self.is_curved and self.directions[0].kind == 'periodic':
            return ('z', 'y', 'x')
        return ('x', 'z') if self.dim == 2 else ('x', 'y', 'z')

    def direction(self, letter):
        """The direction of the grid that the solver calls 'x', 'y' or 'z', see letters."""
        if letter not in self.letters:
            raise ValueError(f"There is no {letter} direction in {self.dim}-D.")
        return self.directions[self.letters.index(letter)]

    @property
    def angle_letter(self):
        """The letter of the angle about the axis of a round domain: 'y' in a pipe, 'x' in the others."""
        for letter, direction in zip(self.letters, self.directions):
            if direction.kind == 'angle':
                return letter
        raise ValueError("`turn` is only possible in round domains. In a box, use the shifts ax, ay and az.")

    @property
    def can_shift_z(self):
        """True if the flow can be shifted in z: in a box without walls, and along a pipe."""
        return self.direction('z').can_shift if self.is_curved else not self.bounded

    @property
    def is_curved(self):
        """True for every domain that is not a box."""
        return any(basis.dim > 1 for basis in self.bases)

    def size(self, dealias=False):
        """Length of the state vector: grid points times components, summed over all fields."""
        grid_shape = self.get_grid_shape(dealias=dealias)
        points_per_field = np.prod(grid_shape)
        total_size = 0
        for field in self.fields:
            total_size += components(field) * points_per_field
        return total_size

    def get_state(self, dealias=False):
        """The state vector x of the current fields, complete on every process.
        dealias=True leaves the fields on the grid they are on now, which may be the finer one."""
        data_slices = []
        for field in self.fields:
            if not dealias: field.change_scales(1.0)
            gdata = field.allgather_data('g').real
            data_slices.append(gdata.ravel())
        return np.concatenate(data_slices)

    def current_state(self):
        """The current state vector like get_state(), but read from copies of the fields, so
        it is safe inside a flow_map callback (get_state changes the solver's field layout)."""
        return np.concatenate([self._grid_data(field.copy()).real.ravel() for field in self.fields])

    def set_state(self, state_vector):
        """Put the state vector x into the fields (the inverse of get_state)."""
        self._fill_fields(self.fields, state_vector)

    def set_eq_state(self, state_vector):
        """Put a state vector into eq_fields, as the base state of the eigenvalue problem."""
        self._fill_fields(self.eq_fields, state_vector)

    def _fill_fields(self, fields, state_vector):
        """Cut the state vector into pieces, one per field, and load them as grid values. Every
        process gets the complete vector and keeps its own part."""
        grid_shape = self.get_grid_shape()
        points_per_field = int(np.prod(grid_shape))
        cursor = 0
        for field in fields:
            size = components(field) * points_per_field
            shape = tuple(system.dim for system in field.tensorsig) + grid_shape   # components first
            data = state_vector[cursor:cursor+size].reshape(shape)
            field.load_from_global_grid_data(data)
            cursor += size

    @staticmethod
    def _grid_data(field):
        """All grid values of a field on the normal (not the finer) grid, on every process. They are
        complex if the model has complex fields."""
        field.change_scales(1)
        return field.allgather_data('g')

    def set_initial_conditions(self, mode='random', scale=1e-3):
        """Fill the fields with a first state for a simulation.

        mode 'random'       : noise of size `scale` in every field
             'vertical_sin' : noise of size 1e-2 in the velocity, -scale*sin(2 pi z) in the scalars
        The noise is the same in every run (fixed seed)."""
        if mode == 'random':
            for field in self.fields:
                field.fill_random('g', seed=42, distribution='normal', scale=scale)
        elif mode == 'vertical_sin':
            z = self.bases[-1].local_grid(self.dist, scale=1)
            for i, field in enumerate(self.fields):
                field.change_scales(1)
                if i==0: # velocity
                    field.fill_random('g', seed=42, distribution='normal', scale=1e-2)
                else: # scalar fields
                    field['g'] = -scale*np.sin(2.0*np.pi*1*z)
        else:
            raise ValueError("Invalid mode for initial conditions")

    def add_perturbation(self, scale=1e-3):
        """Add random noise of size `scale` to every field (different noise in every run)."""
        for field in self.fields:
            field['g'] += scale * np.random.standard_normal(field['g'].shape)

    # ==================================================================
    # 3. Time integration
    # ==================================================================
    def flow_map(self, x0, Tp, callback=None):
        """Run the flow from the state x0 for the time Tp and return the final state.

        callback(solver), if given, is called after every time step. If it returns True, the run
        stops early: the state at that time is returned, and solver.sim_time gives the time reached.
        A callback must not change the layout of self.fields (work on copies of the fields, as
        cross_flow_energy does), or the next time step reads corrupted data. The layout is the form
        in which Dedalus holds a field at the moment: grid values or spectral coefficients."""
        gc.collect() # free unreachable objects in system
        self.comm.Barrier()
        solver = self._new_ivp_solver(x0, Tp, reuse=True)
        self._integrate(solver, Tp, callback)
        return self.get_state()

    def _new_ivp_solver(self, x0, stop_time, reuse=False, scheme=None):
        """A Dedalus solver that starts from the state x0 at t = 0 and stops at stop_time.

        reuse=True takes the solver of the last call, because building one is slow (it factorises
        large matrices). The result is the same as with a new solver: Runge-Kutta schemes
        remember nothing from earlier steps. set_param drops the stored solver.
        Use reuse=False when adding output files, which would otherwise stay on the stored solver.

        scheme is the time-stepping scheme: None for the option time_scheme, or SBDF1 for step_map.

        Do not build solvers from model.ivp_problem yourself between flow_map calls: a new solver
        spoils the earlier ones of the same problem (their steps no longer match those of a fresh
        solver). For the same reason, a new solver built here also drops the stored one."""
        scheme = scheme or getattr(de, self.time_scheme)
        if not reuse:
            self._ivp_cache = None
            solver = give_back_memory(self.ivp_problem.build_solver(scheme))
        else:
            # Only one solver is stored: a change of scheme (flow_map <-> step_map) rebuilds it
            if (self._ivp_cache is None or self._ivp_cache[0] is not self.ivp_problem
                    or self._ivp_cache[2] is not scheme):
                self._ivp_cache = (self.ivp_problem, give_back_memory(self.ivp_problem.build_solver(scheme)), scheme)
            solver = self._ivp_cache[1]
            # Dedalus evaluates the nonlinear terms F and the CFL condition through "handlers", which
            # act only when their own counter increases. Reset the counters. Otherwise the first
            # step after iteration = 0 would use the F of the previous run.
            for handler in solver.evaluator.handlers:
                handler.last_wall_div = handler.last_sim_div = handler.last_iter_div = -1
        self.set_state(x0)
        solver.stop_sim_time = stop_time
        solver.sim_time = 0
        solver.iteration = 0
        solver.stop_wall_time = np.inf
        solver.stop_iteration = np.inf
        return solver

    def _integrate(self, solver, T, callback=None):
        """Take time steps until the time T: steps that follow the velocity if use_CFL is set, else
        equal steps of about init_dt that end exactly at T.
        callback(solver), if given, is called after every step; returning True stops the run early
        (at solver.sim_time < T)."""
        if self.use_CFL:
            if self.CFL is None or self.CFL.solver is not solver:
                self.set_cfl(solver)
            else:  # reused solver: restart the CFL from init_dt, as a fresh one would
                self.CFL.stored_dt = self.init_dt
            while solver.proceed:
                dt = self.CFL.compute_timestep()
                if solver.sim_time + dt > T:
                    dt = T - solver.sim_time
                solver.step(dt)
                if callback is not None and callback(solver):
                    break
        else:
            num_steps = max(1, int(T/self.init_dt))
            dt = T/num_steps
            for i in range(num_steps):
                solver.step(dt)
                if callback is not None and callback(solver):
                    break

    def set_cfl(self, solver):
        """Prepare self.CFL, which chooses the time step of `solver` from the velocity (the first
        field) and the CFL_... options."""
        self.CFL = de.CFL(solver, initial_dt=self.init_dt, cadence=self.CFL_cadence, safety=self.CFL_safety,
                          threshold=self.CFL_threshold, max_change=self.CFL_max_change,
                          min_change=self.CFL_min_change, max_dt=self.CFL_max_dt)
        self.CFL.add_velocity(self.fields[0])

    def cfl_frequency(self, x):
        """How many grid cells the flow of state x crosses per unit time, at the fastest point:
        max(sum_i |u_i|/dx_i). It includes the background flow (shear_velocity) of the models that
        have one. A stable time step is a fraction of 1/cfl_frequency."""
        self.set_state(x)
        u = self.fields[0].copy()
        if self.shear_velocity is not None:
            u = (u + self.shear_velocity).evaluate().copy()
        freq = de.AdvectiveCFL(u, u.tensorsig[0]).evaluate()
        return self.comm.allreduce(np.max(np.abs(freq['g']), initial=0.0), op=MPI.MAX)

    def cfl_timestep(self, x0, Tp, safety=0.3, samples=20):
        """A fixed time step that is safe for flow maps of length Tp from x0.

        It runs the flow once, looks at the velocity at `samples` times, and returns
        safety / (largest cfl_frequency), at most CFL_max_dt. This costs about one flow map.
        Measured limit of safety: 0.4 (2-D) and between 0.3 and 0.4 (3-D) for thermohaline shear."""
        saved, x, freq = self.init_dt, x0, self.cfl_frequency(x0)
        limit = lambda: min(safety/freq if freq > 0 else np.inf, self.CFL_max_dt)
        try:
            for _ in range(samples):
                self.init_dt = limit()
                x = self.flow_map(x, Tp/samples)
                freq = max(freq, self.cfl_frequency(x))
        finally:
            self.init_dt = saved
        return limit()

    def step_map(self, x0, dt, right_side=True):
        """The state after one single, usually very large, time step dt from x0. ECSSolver uses it
        with stokes_precond_dt (Stokes preconditioning, Tuckerman).

        The scheme is SBDF1: first order, linear terms implicit, nonlinear terms explicit. A large
        step is not accurate in time, but a steady state does not change in it either. The change
            step_map(x) - x = (M + dt L)^-1 dt (F(x) - L x)
        is the steady residual F(x) - L x, preconditioned by the linear (Stokes) operator.

        right_side=False leaves out everything that the equations have on their right-hand side. The result
        is then (M + dt L)^-1 M x0."""
        self.comm.Barrier()
        solver = self._new_ivp_solver(x0, dt, reuse=True, scheme=de.SBDF1)
        if right_side:
            solver.step(dt)
        else:
            scheme = solver.timestepper
            coefficients = scheme.compute_coefficients
            # a, b, c are the weights of M x, L x and the right-hand side
            scheme.compute_coefficients = lambda *args: (*coefficients(*args)[:2], np.zeros(2))
            solver.step(dt)
            del scheme.compute_coefficients      # back to the method of the class
        return self.get_state()

    def save_time_dependent_solution(self, x0, Tp:float, ax=0, ay=0, az=0):
        """Run a converged orbit or wave once more and write its history to files: snapshots, flow
        properties and mean profiles, as switched on in the options.

        Without a shift (ax, ay, az all below 0.05) the run takes 2 periods Tp. With a shift it lasts
        until the pattern has moved through the whole box in the direction of the largest shift."""
        self.comm.Barrier()
        logger.info("Saving time-dependent solutions.")
        sim_time = Tp
        n_full_solution_steps = 100   # number of times written during the run
        a_max = max(abs(ax),abs(ay),abs(az))
        if a_max<0.05:                # periodic orbit
            sim_time = 2 * Tp
        else:                         # traveling wave or relative periodic orbit
            sim_time = 1/a_max * Tp
            n_full_solution_steps = 2*100

        solver = self._new_ivp_solver(x0, sim_time)
        if self.save_snapshots:
            self.set_snapshots(solver=solver, sim_dt=sim_time/n_full_solution_steps)
        if self.save_flowproperties:
            self.set_flowproperties(solver=solver, sim_dt=sim_time/n_full_solution_steps)
        if self.save_meanprofiles:
            self.set_meanprofiles(solver=solver, sim_dt=sim_time/n_full_solution_steps)
        self._integrate(solver, sim_time)

    # ==================================================================
    # 4. Derivatives and measures of a state
    # ==================================================================
    # These functions put x into the fields of the model.

    def t_derivative(self, x, delta_T):
        """dx/dt at the state x, from one time step of size delta_T. The fields hold x afterwards."""
        self.comm.Barrier()
        solver = self._new_ivp_solver(x, delta_T, reuse=True)
        solver.step(delta_T)
        x_out = self.get_state()
        self.set_state(x)  # restore state so caller's view is unchanged
        return (x_out - x) / delta_T

    def x_derivative(self, x):
        """The derivative along the first direction of all fields of the state x, as a state vector.
        Along an angle: the change of the components when the state is turned."""
        return self._space_derivative(x, 'x')

    def y_derivative(self, x):
        """As x_derivative, along the second direction (3-D only)."""
        return self._space_derivative(x, 'y')

    def z_derivative(self, x):
        """As x_derivative, along the last direction."""
        return self._space_derivative(x, 'z')

    def _space_derivative(self, x, letter):
        """The derivative of all fields of the state x along 'x', 'y' or 'z', as a state vector."""
        direction = self.direction(letter)
        if direction.kind in ('latitude', 'radius'):
            raise ValueError(f"No derivative along {direction.name}: a shift along it is not possible.")
        self.set_state(x)
        data_slices = []
        for field in self.fields:
            if direction.kind == 'angle':
                gdata = fourier_on_grid(self._grid_data(field), lambda m: 1j*m, direction.axis)
            else:
                derivative = de.Differentiate(field, direction.basis.coord).evaluate()
                derivative.change_scales(1.0)
                gdata = derivative.allgather_data('g').real
            data_slices.append(gdata.ravel())
        return np.concatenate(data_slices)

    def _volume_average(self, operand):
        """Volume average of a scalar expression, as a float on all ranks."""
        basis = self.bases[-1]
        if isinstance(basis.coordsys, de.SphericalCoordinates):   # Dedalus has no Average in a shell or ball
            avg = (de.Integrate(operand)/basis.volume).evaluate()
        else:
            avg = de.Average(operand).evaluate()
        avg.change_scales(1)
        return float(avg.allgather_data('g').real.ravel()[0])

    def l2norm(self, x):
        """L2 norm of the flow field: sqrt(<sum over fields |q|^2>), <.> the volume average."""
        self.set_state(x)
        return np.sqrt(self._volume_average(sum(f @ f if len(f.tensorsig) > 0 else f*f
                                                for f in self.fields)))

    def kinetic_energy(self, x):
        """Kinetic energy 1/2 <|u|^2> of the velocity (the first field)."""
        self.set_state(x)
        u = self.fields[0]
        return 0.5*self._volume_average(u @ u)

    def cross_flow_energy(self, x=None):
        """Cross-flow energy Ecf = 1/2 <w^2>, w the velocity along the last coordinate (z).
        x=None uses the current fields of the model (e.g. inside a flow_map callback). It works on a
        copy of u: changing the layout of the solver's own fields between time steps corrupts the
        integration."""
        if x is not None:
            self.set_state(x)
        w = self.fields[0].copy() @ self.coords.unit_vector_fields(self.dist)[-1]
        return 0.5*self._volume_average(w*w)

    def varies_horizontally(self, x, rtol=1e-10):
        """True if the state x depends on x (or y in 3-D)."""
        scale = max(np.linalg.norm(x), 1e-300)
        derivs = [self.x_derivative(x)] + ([self.y_derivative(x)] if self.dim == 3 else [])
        return any(np.linalg.norm(d) > rtol*scale for d in derivs)

    # ==================================================================
    # 5. Linear stability from the eigenvalue problem (EVP)
    # ==================================================================
    # A small disturbance q of a steady state grows or decays like exp(sigma t). The linearised
    # equations then become an eigenvalue problem for the growth rate sigma and the mode q.
    # It comes in two forms:
    #   coupled = False   The steady state depends on z only. Each horizontal wavenumber (the number of
    #                     waves that fit into the box) then has its own small problem.
    #   coupled = True    The steady state varies horizontally and links all wavenumbers. There is one
    #                     big problem, which needs much memory.

    def solve_evp(self, x_eq, N=10, target=0.0, frame_velocity=None, coupled=None, dense_limit=2000,
                  ncc_cutoff=1e-6, max_memory=None, exclude=None, exclude_overlap=0.9):
        """
        Growth rates and shapes of the small disturbances of a steady state x_eq, from
            sigma M q + L(x_eq) q = 0,      disturbances q ~ exp(sigma t).
        The model must define build_evp_problem. For a traveling wave, give the velocity of the wave:
        the problem is then solved in the frame that moves with it.

        N               : number of modes wanted
        target          : large problems are searched for the eigenvalues nearest to this number
        frame_velocity  : (cx, [cy,] cz), with c = a*L/Tp for a wave shifted by a*L per Tp
        coupled         : see above. None: True exactly when x_eq varies horizontally. Dedalus cannot
                          couple directions that are distributed over processes, so under MPI a
                          coupled EVP is solved by rank 0 alone, on a single-process copy of the
                          model (the others wait). Uncoupled problems are spread over the processes.
        dense_limit     : problems up to this number of unknowns are solved densely (all
                          eigenvalues), larger ones by a sparse shift-invert search for the N
                          eigenvalues nearest `target`
        ncc_cutoff      : relative size below which coefficients of the base state are dropped when
                          building the matrices (Dedalus default)
        max_memory      : memory (GB) the EVP may use; default 80% of the memory available now. A
                          coupled EVP needs ~ n^2 storage (n ~ 5 Nx Nz in 2-D): if the estimate
                          exceeds this, EVPTooLargeError is raised before anything is built (128^2
                          needs ~100 GB)
        exclude         : state vectors, e.g. the neutral shifts d/dx x_eq and d/dz x_eq, whose modes
                          are not wanted. Extra modes are searched so that still N are returned
        exclude_overlap : a mode is dropped if more than this part of its norm lies in their span

        Returns (eigenvalues, modes): the N eigenvalues with the largest real part found, sorted by
        decreasing real part, and the modes as the columns of a matrix, each a state vector (real
        part on the grid, as get_state()). The model's state fields are overwritten.
        """
        if self.is_curved:
            raise NotImplementedError("solve_evp works in boxes only. Use the solver option stability_method="
                                      "'arnoldi' or 'two-grid'.")
        comm = self.dist.comm
        if self.dist.dtype != np.complex128:      # real fields: the EVP is solved on a complex copy
            return self._complex_copy().solve_evp(
                x_eq, N=N, target=target, frame_velocity=frame_velocity, coupled=coupled,
                dense_limit=dense_limit, ncc_cutoff=ncc_cutoff, max_memory=max_memory,
                exclude=exclude, exclude_overlap=exclude_overlap)
        if coupled is None:
            coupled = self.varies_horizontally(x_eq)
        limit = self._check_evp_memory(coupled, max_memory)
        if coupled and comm.size > 1:
            return self._solve_evp_on_root(x_eq, N=N, target=target, frame_velocity=frame_velocity,
                                           dense_limit=dense_limit, ncc_cutoff=ncc_cutoff,
                                           max_memory=limit/1e9, exclude=exclude,
                                           exclude_overlap=exclude_overlap)
        if coupled not in self._evp_problems:
            self._evp_problems[coupled] = self.build_evp_problem(coupled=coupled)
        self.evp_problem = self._evp_problems[coupled]
        self._set_evp_base_state(x_eq, coupled, frame_velocity)

        # orthonormal basis U of the directions to exclude; search a few extra modes for them
        U = None
        if exclude is not None and len(exclude) > 0:
            U, _ = np.linalg.qr(np.array(exclude, dtype=float).T)
        n_search = N + (2*U.shape[1] if U is not None else 0)

        self.comm.Barrier()
        if coupled:
            solver = self.evp_problem.build_solver(matrix_coupling=[True]*self.dim, ncc_cutoff=ncc_cutoff)
        else:
            solver = self.evp_problem.build_solver(ncc_cutoff=ncc_cutoff)
        found = self._solve_evp_subproblems(solver, n_search, target, dense_limit)
        return self._collect_evp_modes(solver, found, N, U, exclude_overlap)

    def _check_evp_memory(self, coupled, max_memory):
        """Raise EVPTooLargeError if the EVP would need too much memory. Returns the limit in bytes."""
        n, need = self.evp_unknowns(coupled), self.evp_memory_estimate(coupled)
        if max_memory is not None:
            limit = max_memory*1e9
        else:   # all processes must take the same decision, so they use the value of rank 0
            limit = 0.8*self.dist.comm.bcast(available_memory(), root=0)
        logger.info(f"EVP ({'coupled' if coupled else 'per wavenumber'}): {n} unknowns per subproblem, "
                    f"estimated memory {need/1e9:.1f} GB (limit {limit/1e9:.1f} GB)")
        if need > limit:
            raise EVPTooLargeError(
                f"The {'coupled ' if coupled else ''}EVP has {n} unknowns and needs about {need/1e9:.0f} GB "
                f"(limit {limit/1e9:.0f} GB). Use Arnoldi (stability_method='arnoldi'), or solve the EVP "
                f"on the base state interpolated to a lower resolution.")
        return limit

    def _set_evp_base_state(self, x_eq, coupled, frame_velocity):
        """Put the steady state and the velocity of the moving frame into the fields of the EVP."""
        self.set_eq_state(x_eq)
        if not coupled:
            # The steady state is the same at every x (and y): keep the values at the first point
            first = (Ellipsis,) + (slice(0, 1),)*(self.dim - 1) + (slice(None),)
            for full, zonly in zip(self.eq_fields, self.eq_fields_z):
                full.change_scales(1)
                zonly.load_from_global_grid_data(full.allgather_data('g')[first])
        c = self.evp_frame_velocity()
        c['g'] = 0
        if frame_velocity is not None:
            for i, ci in enumerate(frame_velocity):
                c['g'][i] = ci

    def _solve_evp_subproblems(self, solver, n_search, target, dense_limit):
        """Solve the subproblems of this process, one after the other.
        Returns its n_search most unstable modes as (eigenvalue, subproblem, eigenvector)."""
        found = []
        for sp in solver.subproblems:
            solver.build_matrices([sp], ['M', 'L'])   # EVP matrices are built lazily
            n = sp.L_min.shape[0]
            if n <= dense_limit:
                solver.solve_dense(sp)
            else:
                solver.solve_sparse(sp, N=min(n_search, n - 2), target=target)
            lams = solver.eigenvalues
            # Equations without a time derivative (e.g. div u = 0) give infinite eigenvalues: drop them
            ok = np.where(np.isfinite(lams) & (np.abs(lams) < 1e12))[0]
            for j in ok[np.argsort(-lams[ok].real)][:n_search]:           # keep the most unstable
                found.append((lams[j], sp, solver.eigenvectors[:, j].copy()))
        found.sort(key=lambda t: -t[0].real)
        return found[:n_search]

    def _collect_evp_modes(self, solver, found, N, U, exclude_overlap):
        """From the modes found by all processes, take the N with the largest real part, without
        those that lie (almost) in the span of U. Returns what solve_evp returns."""
        comm = self.dist.comm
        everything = [(lam, rank, i) for rank, lams in enumerate(comm.allgather([t[0] for t in found]))
                      for i, lam in enumerate(lams)]
        everything.sort(key=lambda t: -t[0].real)
        eigenvalues, modes = [], []
        for lam, rank, i in everything:
            if len(modes) == N:
                break
            # Only the process that found the mode puts it into the fields; the others put zeros
            for var in solver.state:
                var['c'] = 0
            if rank == comm.rank:
                _, sp, vec = found[i]
                sp.subsystems[0].scatter(vec, solver.state)
            if U is not None:
                q = np.concatenate([self._grid_data(f).ravel() for f in self.fields])
                overlap = np.linalg.norm(U.T @ q)/max(np.linalg.norm(q), 1e-300)
                if overlap > exclude_overlap:
                    logger.info(f"EVP: dropped neutral mode lambda = {lam:.6g} (overlap {overlap:.3f})")
                    continue
            eigenvalues.append(lam)
            modes.append(self.get_state())
        return np.array(eigenvalues), np.array(modes).reshape(len(modes), -1).T

    # ---- used by build_evp_problem of the models ----
    def evp_base_fields(self, coupled):
        """Base-state fields for build_evp_problem: the full eq_fields (coupled EVP), or
        z-only copies (one small EVP per horizontal wavenumber)."""
        if coupled:
            return self.eq_fields
        if self.eq_fields_z is None:
            self.eq_fields_z = [
                self.dist.VectorField(self.coords, name=f.name + '_z', bases=self.bases[-1])
                if len(f.tensorsig) > 0 else self.dist.Field(name=f.name + '_z', bases=self.bases[-1])
                for f in self.eq_fields]
        return self.eq_fields_z

    def evp_frame_velocity(self):
        """Constant vector field c for the co-moving-frame term -c.grad(q) of an EVP."""
        if self.frame_velocity is None:
            self.frame_velocity = self.dist.VectorField(self.coords, name='c_frame')
        return self.frame_velocity

    # ---- size and memory ----
    EVP_BYTES_PER_ENTRY = 16   # calibrated on SaltFinger 32^2 / 48^2 (see docs/stability.md)

    def evp_unknowns(self, coupled):
        """Number of unknowns of the EVP matrix: all modes (coupled) or one horizontal wavenumber."""
        if coupled not in self._evp_problems:
            self._evp_problems[coupled] = self.build_evp_problem(coupled=coupled)
        n = 0
        for var in self._evp_problems[coupled].variables:
            components = int(np.prod([cs.dim for cs in var.tensorsig]))
            n += components*int(np.prod([b.size for b in var.domain.bases]))
        if not coupled:
            n //= int(np.prod(self.sizes[:-1]))
        return n

    def evp_memory_estimate(self, coupled):
        """Rough peak memory (bytes) of one EVP subproblem: a horizontally varying base state
        couples almost all modes, so the factorized matrix is nearly dense (~ n^2 entries)."""
        return self.EVP_BYTES_PER_ENTRY*self.evp_unknowns(coupled)**2

    # ---- copies of the model on which the EVP is solved ----
    @classmethod
    def _complex_class(cls):
        """This model class with complex fields (for solve_evp)."""
        return cls if cls._complex else type(cls.__name__, (cls,), {'_complex': True})

    def _complex_copy(self):
        """Copy of this model with complex fields on the same communicator, for solve_evp;
        rebuilt only when the parameters or the domain change."""
        key = (repr(sorted(self.params.items())), tuple(self.sizes), tuple(self.bounds))
        if self._evp_complex is None or self._evp_complex[0] != key:
            copy = self._complex_class()(dict(self.params), self.sizes, self.bounds, self.bounded,
                              self.dealias, comm=self.comm)
            if copy.dist.dtype != np.complex128:
                raise NotImplementedError(f"solve_evp needs complex fields when self._complex is True, and the method "
                                          f"build_evp_problem, in the class {type(self).__name__}. See docs/new_problem.md.")
            self._evp_complex = (key, copy)
        return self._evp_complex[1]

    def _serial_copy(self):
        """Single-process copy of this model (same class, parameters and domain) on rank 0,
        rebuilt only when the parameters or the domain change."""
        key = (repr(sorted(self.params.items())), tuple(self.sizes), tuple(self.bounds))
        if self._evp_serial is None or self._evp_serial[0] != key:
            copy = type(self)(dict(self.params), self.sizes, self.bounds, self.bounded,
                              self.dealias, comm=MPI.COMM_SELF)
            self._evp_serial = (key, copy)
        return self._evp_serial[1]

    def _solve_evp_on_root(self, x_eq, **kwargs):
        """Coupled EVP under MPI: Dedalus cannot couple distributed directions, so rank 0 solves
        it on a single-process copy of the model while the other ranks wait; the result is
        broadcast to all ranks."""
        comm = self.dist.comm
        logger.info(f"Coupled EVP: solving on rank 0 only ({comm.size} processes in the run).")
        result, error = None, None
        if comm.rank == 0:
            try:
                result = self._serial_copy().solve_evp(x_eq, coupled=True, **kwargs)
            except Exception as exc:       # report on all ranks instead of hanging the others
                logger.exception("Coupled EVP failed on rank 0")
                error = f"{type(exc).__name__}: {exc}"
        # The other ranks wait without spinning: a blocking MPI wait polls at 100% CPU and
        # would compete with rank 0's multithreaded factorization.
        request = comm.Ibarrier()
        while not request.Test():
            time.sleep(0.1)
        result, error = comm.bcast((result, error), root=0)
        if error is not None:
            raise RuntimeError(f"Coupled EVP failed on rank 0: {error}")
        eigenvalues, modes = result
        if modes.shape[1] > 0:
            self.set_state(modes[:, -1])   # same side effect as the serial path: state fields overwritten
        return eigenvalues, modes

    # ==================================================================
    # 6. Plots
    # ==================================================================
    def preview(self, field_idx=-1):
        """Show a field of the current state (default: the last field; of a vector the vertical component)
        in a window that is updated at every call. In 3-D it shows the slice at the first y. A running simulation is not disturbed."""
        field = self.fields[field_idx].copy()  # the solver's own field keeps its layout
        field.change_scales(self.dealias)      # same grid as the axes below
        data_g = field.allgather_data('g').real
        if field.tensorsig:
            data_g = data_g[-1]
        if self.dist.comm.rank == 0:
            axes = self.grid_axes(dealias=True)
            (xname, xaxis), (zname, zaxis) = axes[0], axes[-1]
            if self.dim == 3:
                data_g = data_g[:, self._shown_slice(data_g), :]
            if self.preview_fig is None:   # first call: open the window
                plt.ion()                  # interactive mode: the program does not wait for the window
                self.preview_fig, self.preview_ax = plt.subplots(figsize=(4,3))
                self.preview_im = self.preview_ax.pcolormesh(xaxis.ravel(), zaxis.ravel(), data_g.T,
                                                             cmap='RdBu_r', shading='auto')
                self.preview_ax.set_xlabel(xname)
                self.preview_ax.set_ylabel(zname)
                self.preview_fig.colorbar(self.preview_im)
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()
            else:
                self.preview_im.set_array(data_g.T.ravel())
                v_min, v_max = np.min(data_g), np.max(data_g)
                self.preview_im.set_clim(vmin=v_min, vmax=v_max)
                self.preview_fig.canvas.draw()
                self.preview_fig.canvas.flush_events()

    def _shown_slice(self, data):
        """Index of the slice shown in 3-D: the first y, or the equator of a shell or ball."""
        return data.shape[1]//2 if self.direction('y').kind == 'latitude' else 0

    def show_state(self):
        """Plot the last field (e.g. salinity in double-diffusive convection, temperature in
        Rayleigh-Benard convection) and wait until the window is closed. In 3-D it shows the slice at
        the first y."""
        data_g = self.fields[-1].allgather_data('g').real
        if self.dist.comm.rank == 0:
            if self.dim == 3:
                data_g = data_g[:, self._shown_slice(data_g), :]
            axes = self.grid_axes(dealias=True)
            (xname, xaxis), (zname, zaxis) = axes[0], axes[-1]
            fig, ax = plt.subplots(figsize=(4,3))
            im = ax.pcolormesh(xaxis.ravel(), zaxis.ravel(), data_g.T,
                               cmap='RdBu_r', shading='auto')
            ax.set_xlabel(xname)
            ax.set_ylabel(zname)
            fig.colorbar(im)
            plt.show(block=True)
