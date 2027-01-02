# Adding a new problem

This page shows, step by step, how to add your own flow to DECS. You need basic Python and the equations of your flow. You do not need to know how the solvers work. For a finished example with all its checks, see [plane Couette flow](plane_couette.md).

A model is a Python class with three things: a box with its grid, the fields, and the equations as text for [Dedalus](https://dedalus-project.org). If the class follows the rules below, the [ECS solver](ecs_solver.md), stability analysis, continuation, and saving and loading work with it unchanged.

There are two ways to start:

| Your flow has | Start from | You write |
|---|---|---|
| velocity, temperature and salinity | `DoubleDiffusion` ([Option 1](#option-1-velocity-temperature-and-salinity)) | equations and flow properties |
| other fields | `FluidModel` ([Option 2](#option-2-other-fields)) | also the box and the fields |

## Where to put your model

In your own folder. [Install DECS with pip](../ReadMe.md#installation), then write the class in your script or in a file next to it. Nothing in the folder of DECS has to change.

**Start with** [`examples/my_own_flow.py`](../examples/my_own_flow.py). It is a complete script: a new flow, a wrong first guess, and Newton's method, which finds the known exact solution. It runs in less than a minute. Its class has only the required methods. Simulations, stability and continuation (in `Re` and in the box size `Lx`) already work with them, because they come from `FluidModel`.

**For a flow between walls,** copy [`decs/physics/plane_couette.py`](../decs/physics/plane_couette.py) to your folder, for example as `my_wall_flow.py`. Change one line, the import of the base class:

```python
from decs.physics.base import FluidModel      # instead of: from .base import FluidModel
```

Then `from my_wall_flow import PlaneCouette` works in your scripts. Now change the equations to yours. The guide [A complete example](plane_couette.md) explains every part of this class and shows how to check a model against published results.

To make your model a part of DECS, see [Contribute your model](#contribute-your-model).

## Before you start: two ideas

**Implicit and explicit terms.** Dedalus advances the left side of an equation implicitly and the right side explicitly. Put all linear terms on the left, and the nonlinear terms such as `u@grad(u)` on the right.

**Tau terms.** Dedalus needs as many unknowns as equations. Each condition that you add, on a wall or on an average, therefore needs one extra unknown. In a periodic box these are constants (`tau_u`, `tau_te`, ... below), and each stands in the equation of its field. Between walls each second-order equation needs two of them, which enter through `lift(...)`. Copy that part from `PlaneCouette` in [`decs/physics/plane_couette.py`](../decs/physics/plane_couette.py).

## Option 1: velocity, temperature and salinity

The class `DoubleDiffusion` ([`decs/physics/double_diffusion_base.py`](../decs/physics/double_diffusion_base.py)) already creates the box and the fields `p`, `u`, `te`, `sa`, and `u_eq`, `te_eq`, `sa_eq` for an eigenvalue problem. [`decs/physics/salt_finger.py`](../decs/physics/salt_finger.py) is a complete example.

1. **Create the file** `my_model.py` in your folder with a class that builds on `DoubleDiffusion`.
2. **Write `build_ivp_problem`**, the equations, in four parts: tau terms, parameters, names used in the equations, equations.
3. **Write `_diagnostics`**, the flow properties such as the Nusselt number.

```python
# my_model.py
import dedalus.public as de
from decs.physics.double_diffusion_base import DoubleDiffusion


class MyModel(DoubleDiffusion):
    """Say here which flow this is, its equations, parameters, state vector and boundary conditions."""

    def build_ivp_problem(self):
        # Tau terms: one for each condition on an average
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_te = self.dist.Field(name='tau_te')
        tau_sa = self.dist.Field(name='tau_sa')
        ez = self.coords.unit_vector_fields(self.dist)[-1]

        # Parameters, as fields named <name>_param: then model.set_param('Ra', value), which
        # continuation uses, can change them in place
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']
        self.Pr_param = self.dist.Field(name='Pr_param'); self.Pr_param['g'] = self.params['Pr']

        # Names used in the equations. Dedalus knows the fields in `variables` by their own names
        ns = {'Ra': self.Ra_param, 'Pr': self.Pr_param, 'ez': ez, 'w': self.u @ ez}
        variables = [self.p, self.u, self.te, self.sa, tau_p, tau_u, tau_te, tau_sa]
        self.ivp_problem = de.IVP(variables, namespace=ns)

        # Mass conservation; the average of p is free, so set it to zero
        self.ivp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        # Momentum
        self.ivp_problem.add_equation("dt(u) + grad(p) - Pr*lap(u) - Pr*Ra*(te - sa)*ez + tau_u = - u@grad(u)")
        # Temperature and salinity
        self.ivp_problem.add_equation("dt(te) - lap(te) + w + tau_te = - u@grad(te)")
        self.ivp_problem.add_equation("dt(sa) - lap(sa) + w + tau_sa = - u@grad(sa)")
        # Zero averages
        for v in ['u', 'te', 'sa']:
            self.ivp_problem.add_equation(f"integ({v}) = 0")

    def _diagnostics(self):
        """Flow properties {name: operator}, for the solver logs and the simulation output."""
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        return {'Nu': 1 - de.Average((self.u @ ez)*self.te)}
```

4. **Test it:** see [Test](#test).

## Option 2: other fields

Build on `FluidModel` ([`decs/physics/base.py`](../decs/physics/base.py)) and write everything yourself. The example is a flow with velocity `u` and one scalar `b`, heated from below, in a periodic box.

1. **`__init__`** takes the arguments shown and calls `create_domain` and `build_fields`. Keep `comm`: `solve_evp` passes it when it copies the model. Do not call `build_ivp_problem`; it runs by itself afterwards.
2. **`create_domain`** sets `self.coords`, `self.dist` and `self.bases`. Create `self.dist` only once.
3. **`build_fields`** creates the fields and lists those of the state vector in `self.fields`, the velocity first.
4. **`build_ivp_problem`** sets `self.ivp_problem`, as in Option 1.
5. **`get_flow_properties`** returns a dictionary of numbers.

```python
# my_family.py
import numpy as np
import dedalus.public as de
from decs.physics.base import FluidModel


class MyFamily(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        names = ('x', 'z') if self.dim == 2 else ('x', 'y', 'z')
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.CartesianCoordinates(*names)
            dtype = np.complex128 if self._complex else np.float64
            self.dist = de.Distributor(self.coords, dtype=dtype, comm=self.comm)
        # solve_evp needs complex fields: it sets self._complex in its copy of the model
        Fourier = de.ComplexFourier if self._complex else de.RealFourier
        kinds = [Fourier]*(self.dim - 1) + [de.ChebyshevT if self.bounded else Fourier]
        self.bases = tuple(kind(self.coords[name], size=N, bounds=(0, L), dealias=self.dealias)
                           for kind, name, N, L in zip(kinds, names, self.sizes, self.bounds))

    def build_fields(self):
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.b = self.dist.Field(name='b', bases=self.bases)
        self.fields = [self.u, self.b]          # the state vector; velocity first
        self.eq_fields = []                     # base-state fields of an eigenvalue problem, if any

    def build_ivp_problem(self):
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        tau_b = self.dist.Field(name='tau_b')
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        self.Ra_param = self.dist.Field(name='Ra_param'); self.Ra_param['g'] = self.params['Ra']

        ns = {'Ra': self.Ra_param, 'ez': ez, 'w': self.u @ ez}
        self.ivp_problem = de.IVP([self.p, self.u, self.b, tau_p, tau_u, tau_b], namespace=ns)
        self.ivp_problem.add_equation("trace(grad(u)) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        self.ivp_problem.add_equation("dt(u) + grad(p) - lap(u) - Ra*b*ez + tau_u = - u@grad(u)")
        self.ivp_problem.add_equation("dt(b) - lap(b) - w + tau_b = - u@grad(b)")
        self.ivp_problem.add_equation("integ(u) = 0")
        self.ivp_problem.add_equation("integ(b) = 0")

    def get_flow_properties(self):
        ez = self.coords.unit_vector_fields(self.dist)[-1]
        Nu = (1 + de.Average((self.u @ ez)*self.b)).evaluate()['g'].real
        return {'Nu': float(Nu.item())} if self.dist.comm.rank == 0 else {}
```

## Test

1. Run a short simulation before you search for solutions. Here the class `MyModel` is in the file `my_model.py`:

   ```python
   from my_model import MyModel

   model = MyModel({'Ra': 1e3, 'Pr': 1.0, 'init_dt': 1e-4}, sizes=(32, 32), bounds=(1.0, 1.0))
   model.set_initial_conditions('random', scale=1e-3)
   x = model.flow_map(model.get_state(), 0.01)      # the state after the time 0.01
   print(model.get_flow_properties())
   ```

   For a longer run with output see [`examples/simulate.py`](../examples/simulate.py).
2. Compare with a known result, such as the critical Rayleigh number or a published Nusselt number.

## What the solver relies on

| Member | Used for |
|---|---|
| `self.fields` | the state vector: `get_state` and `set_state` go through these fields in order |
| `self.fields[0]` must be the velocity | choice of the time step (CFL), and the sign changes of reflections |
| `build_ivp_problem()` setting `self.ivp_problem` (called when the model is created) | running the flow, `flow_map` |
| `self.bases`: Dedalus bases of any domain | the grid, files, shifts and mirrors. In a box the first one is Fourier; the last one ($z$) may be Fourier (`bounded=False`) or Chebyshev (`bounded=True`). For disks, pipes, spheres, shells and balls see [Domains](domains.md) |
| `get_flow_properties()` returning a dictionary of numbers | logs and `flow_properties.csv`. With `mpiexec`, every process must call it, but only process 0 gets the numbers; the others get `{}` |
| parameters as `<name>_param` fields | continuation in that parameter, through `set_param` |
| `self.dist` created only once in `create_domain` | continuation in the size of the box creates the domain again; a new distributor each time leaks MPI communicators |

`set_param` changes only the field `<name>_param`. If your model computes something else from a parameter, such as a background flow, list the parameter in the class: `rebuild_params = ('Ri',)`. Then `set_param` builds the equations again.

## Optional parts

The features below need methods that only your model can provide. If you use a feature without its method, DECS stops with a message that names the method.

**Output of simulations.** `set_snapshots`, `set_flowproperties` and `set_meanprofiles(solver, sim_dt, max_writes, mode)` add Dedalus file handlers. Simulations use them. With `save_snapshots` etc. they also save the time history of a converged traveling wave or periodic orbit. See [`decs/physics/salt_finger.py`](../decs/physics/salt_finger.py).

**Eigenvalue problem.** `build_evp_problem(self, coupled=True)` gives the equations linearised about a base state. It is needed for `model.solve_evp(...)` and `stability_method='evp'`, and must **return** a `de.EVP`. To get it from the equations of `build_ivp_problem`:

1. Replace `dt(q)` by `sigma*q - c@grad(q)`.
2. Replace each nonlinear term by its linearisation, e.g. `u@grad(u)` by `u@grad(u_eq) + u_eq@grad(u)`, and move it to the left side.
3. Take the base fields from `self.evp_base_fields(coupled)`: full fields, or copies that depend on $z$ only, for base states that do not vary horizontally.
4. Take the frame velocity `c` from `self.evp_frame_velocity()`.

See [`decs/physics/salt_finger.py`](../decs/physics/salt_finger.py) and [`decs/physics/thermohaline_shear.py`](../decs/physics/thermohaline_shear.py).

**Preview.** `preview()` makes a quick plot of the current state. `FluidModel` has one that shows the last field of `self.fields`.

**Background flow that depends on $z$.** If the box is periodic in $z$ and the equations contain a function of $z$, set `z_shift_symmetry = False` in the class: a solution shifted in $z$ is then no longer a solution.

### Slowly diffusing scalars

The option [`advdiff_precond`](preconditioning.md#2-advectiondiffusion-preconditioning-advdiff_precond) helps when something diffuses slowly. Name these scalars, with their diffusivities in the units of the model:

```python
class MyModel(FluidModel):
    @property
    def slow_scalars(self):
        return {'te': 1/np.sqrt(self.params['Pr']*self.params['Ra'])}      # field name: diffusivity
```

Each must obey

$$\partial_t s + (U + u)\cdot\nabla s = \kappa\nabla^2 s + \text{linear terms},$$

with $s = 0$ on walls. A background flow $U$ belongs in `self.shear_velocity` (set it in `build_ivp_problem`). Models with a `salt_diffusivity` name `sa` automatically.

## Contribute your model

A model that others can use may become a part of DECS. It then lives in the folder `decs/physics/`. In your [own copy of the code](../ReadMe.md#installation):

1. Put the file into `decs/physics/`. Inside this folder, import the base class with `from .base import FluidModel`.
2. Export the class in [`decs/physics/__init__.py`](../decs/physics/__init__.py), and add `'MyModel'` to `__all__` there:

   ```python
   from .my_model import MyModel
   ```

3. Follow [CONTRIBUTING.md](../CONTRIBUTING.md#add-a-model) for the comparison with a published result, the test and the docs.
