# DECS (Dedalus-ECS)

A **Dedalus**-based solver finding **E**xact **C**oherent **S**tructures in Fluid Dynamics.

Many flows have solutions that repeat themselves exactly but are unstable, so a simulation passes near them and never stays. They are called *exact coherent structures*: equilibria, traveling waves, periodic orbits and relative periodic orbits. DECS finds them with Newton's method, tells whether they are stable, and follows them while a parameter changes. The flow itself is written with [Dedalus](https://dedalus-project.org/).

**Website:** [duc-nguyen1410.github.io/decs](https://duc-nguyen1410.github.io/decs/), with all the documentation and a search.

**DECS is made for your own equations.** You write them as text in one Python class, and DECS does the rest. New here? Start with the [Quick start](#quick-start), which builds a small model from scratch. Then read [How DECS finds a solution](docs/how_newton_works.md).

## Key features

- **Your own model is one Python class.** It can stay in your own folder, outside DECS. Newton's method, stability, continuation and the tools then work with it unchanged.
- **All four solution types**, in 2-D and 3-D, in periodic boxes or between walls, and in [other domains](docs/domains.md) such as disks, pipes, spheres and balls.
- **Fast solves.** Preconditioners replace long simulations by single implicit time steps, or reduce their number (see [Techniques](#techniques)).
- **Stability of every solution type**, with early stopping, warm start and a two-grid method for slow modes.
- **Continuation** in a parameter or in the domain size, with restart. It can follow a branch around a fold, see [Continuation](docs/continuation.md#through-a-fold-pseudo-arclength).
- **Symmetries:** impose one or several (reflections, shifts, rotations, screw symmetry), and find those of a solution.
- **Tools for initial guesses:** Poincaré sections, recurrence search, multiple shooting, edge tracking, new branches from unstable modes.
- **Parallel** with MPI. There is nothing to compile.

## Installation

DECS is plain Python, so there is nothing to compile.

1. Install [Dedalus v3](https://dedalus-project.org/), for example with conda, following the Dedalus instructions. This also installs `numpy`, `scipy`, `h5py`, `mpi4py` and `matplotlib`.
2. Install `netCDF4`, needed for the stored states of the examples and for `.nc` output.
3. Get the code, which includes the examples: `git clone https://github.com/duc-nguyen1410/decs.git`
4. Run scripts from this folder. The scripts in `examples/` find the code themselves.

**Use DECS from any folder (optional).** Install Dedalus first. If you only want to use DECS, one command is enough, without step 3:

```bash
pip install git+https://github.com/duc-nguyen1410/decs.git
```

If you also want to change DECS, use your copy of step 3 instead. In the folder of DECS, with the Dedalus environment active:

```bash
pip install -e .
```

The installed package is called `dedalus-ecs` in the list of pip, and `decs` in your scripts. Then `from decs import ...` and `from decs.physics import ...` work in every script, and changes to the code count at once. Your own equations can stay in your own folder: see [Keep your model outside DECS](docs/new_problem.md#keep-your-model-outside-decs). The names `physics`, `ecs_core` and `tools` are then taken, so do not use them for folders of your own.

## Quick start

This script builds a new model and finds its steady solution. The flow is a 2-D periodic flow pushed by the force $\sin z$:

$$Re\,(\partial_t u + u\cdot\nabla u) = -\nabla p + \nabla^2 u + \sin z\,e_x, \qquad \nabla\cdot u = 0.$$

Its exact solution is $u = \sin z\,e_x$. The first guess is 30 % too weak, and Newton's method corrects it. DECS has no such model: everything about this flow is in the class.

```python
import numpy as np
import dedalus.public as de
from decs.physics.base import FluidModel
from decs import ECSSolver


class SineFlow(FluidModel):
    z_shift_symmetry = False     # the force depends on z, so a solution shifted in z is no solution

    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()

    def create_domain(self):
        """The grid. Called again when a continuation changes the size of the box (Lx)."""
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.CartesianCoordinates('x', 'z')
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        self.bases = tuple(de.RealFourier(self.coords[n], size=N, bounds=(0, L), dealias=self.dealias)
                           for n, N, L in zip('xz', self.sizes, self.bounds))

    def build_fields(self):
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]                       # the unknowns of the flow, velocity first

    def build_ivp_problem(self):
        p = self.dist.Field(name='p', bases=self.bases)
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        ex, ez = self.coords.unit_vector_fields(self.dist)
        self.Re_param = self.dist.Field(name='Re_param'); self.Re_param['g'] = self.params['Re']
        force = np.sin(self.dist.local_grid(self.bases[1]))*np.ones((1, 1))
        self.F = self.dist.VectorField(self.coords, name='F', bases=self.bases); self.F['g'][0] = force
        self.ivp_problem = de.IVP([p, self.u, tau_p, tau_u], namespace={'Re': self.Re_param, 'F': self.F})
        self.ivp_problem.add_equation("div(u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        self.ivp_problem.add_equation("Re*dt(u) - lap(u) + grad(p) + tau_u = F - Re*u@grad(u)")
        self.ivp_problem.add_equation("integ(u) = 0")

    def get_flow_properties(self):
        E = de.Average(self.u @ self.u).evaluate()['g']
        return {'E': float(E.item())} if self.dist.comm.rank == 0 else {}


model = SineFlow({'Re': 1.0, 'init_dt': 0.01}, sizes=(16, 16), bounds=(2*np.pi, 2*np.pi))
z = model.dist.local_grid(model.bases[1])
model.u.change_scales(1); model.u['g'][0] = 0.7*np.sin(z)      # a guess, 30 % too weak
solver = ECSSolver(model, {'tol': 1e-10, 'odir': 'my_result/'})
solver.solve(model.get_state(), Tp=0.5)
model.u.change_scales(1)
print('largest error of u:', np.abs(model.u['g'][0] - np.sin(z)).max(), ' E =', model.get_flow_properties()['E'], '(exact 0.5)')
```

The last line prints an error of about 1e-15. Copy the script from [`examples/my_own_flow.py`](examples/my_own_flow.py) to any folder and run it with `python my_own_flow.py`.

**What you write**

| Part of the class | Content |
|---|---|
| `create_domain` | the directions, the number of grid points and the size of the box |
| `build_fields` | the unknowns, velocity first |
| `build_ivp_problem` | the equations, as text for [Dedalus](https://dedalus-project.org/): linear terms on the left, nonlinear terms on the right |
| `get_flow_properties` | the numbers that you want in the log, such as the energy |

**What you get without more code**

| To do this | Add this |
|---|---|
| see whether the solution is stable | the option `'computeStability': True` |
| follow the solution while `Re` or the box size `Lx` changes | [`Continuation`](docs/continuation.md) |
| find traveling waves and periodic orbits | [arguments of `solve`](#what-you-can-do) |

**Change it into your flow**

| Your flow | Start from |
|---|---|
| is periodic | the script above, and [Adding a new problem](docs/new_problem.md) |
| has walls | [Plane Couette flow](docs/plane_couette.md): from the equations to a model checked against published results |
| is in a cylinder, pipe, sphere or shell | [Domains](docs/domains.md), and the examples for [cylinders](docs/taylor_couette.md), a [pipe](docs/pipe_flow.md), a [sphere](docs/sphere_flow.md), and a [shell or ball](docs/rotating_convection.md) |
| has temperature and salinity | [`DoubleDiffusion`](docs/new_problem.md#option-1-velocity-temperature-and-salinity), which already has the fields |

To run on several processors: `mpiexec -n 4 python3 my_script.py`.

## Techniques

To correct a state, Newton's method must test how the flow reacts to many small changes. Each test, called a *Krylov vector*, normally costs one simulation over the time `Tp` (a *flow map*). The options below make these tests cheaper or need fewer of them. All are off by default, and none changes the solution.

| Technique | Option | Idea | Use it for |
|---|---|---|---|
| Stokes preconditioning | `stokes_precond_dt` | one large implicit time step instead of a flow map | equilibria, traveling waves |
| Advection–diffusion preconditioning | `advdiff_precond` | also invert the equation of a slowly diffusing scalar, including the flow of the solution | the same, with salinity or with temperature at high $Pr$ |
| Krylov subspace recycling | `krylov_recycle` | keep the GMRES vectors of earlier Newton steps | every solution type |
| Two-grid preconditioning | `stability_method='two-grid'` | find the modes on a coarse grid, correct them on the fine one | stability on large grids |
| Stokes-preconditioned eigenvalue solver | `stability_method='stokes'` | growth rates from single implicit steps | experimental, 2-D equilibria |

Measured:

| Case | Without | With |
|---|---|---|
| Newton, salt-finger equilibrium, 128×128: Stokes preconditioning | not converged after 1634 s | 62 s |
| The same equilibrium, a 5 % parameter step: advection–diffusion preconditioning added to it | 55 s | 17 s |
| Newton, 3-D thermohaline shear, 128×64×48: both, with all symmetries (recycling in both runs) | 12.2 h | 4.0 h |
| Newton, salt-finger periodic orbit, 64×64: recycling | 302 s | 225 s |
| Stability, thermohaline shear, 384×64: two-grid | 2715 s | 918 s |

How they work, and all measurements: [Preconditioning](docs/preconditioning.md).

## Experience guide

| Your problem | Start with |
|---|---|
| Equilibrium, slowly diffusing scalar | `stokes_precond_dt`, `advdiff_precond`, `krylov_recycle` |
| Traveling wave, slowly diffusing scalar | `stokes_precond_dt`, `advdiff_precond` |
| Equilibrium or traveling wave, other models | `stokes_precond_dt` |
| Periodic or relative periodic orbit | `krylov_recycle` with `gmres_rel_tol`; multiple shooting if it is long or unstable |
| Stability | `'arnoldi'` with `arnoldi_tol`; `'two-grid'` on large grids with slow modes |

- **Impose every symmetry of the solution.** Stokes preconditioning then needs fewer vectors; in 3-D the advection–diffusion solve stalls without them.
- **Start small:** converge on a coarse 2-D grid, then move the solution to a finer grid with `change_grid`.
- **Two-grid can miss a mode, or give a false one,** if the coarse grid does not resolve it. Confirm a change of stability with `'arnoldi'`.
- **Use a fixed time step** (`init_dt`, or `cfl_number` 0.3) in Newton, not one that changes with the state.
- **Plan memory for rank 0,** which holds all Krylov vectors.

Starting values, memory, and what to do when a solve stalls: [Guide](docs/guide.md).

## What you can do

Most example scripts use a ready-made model. With your own model, only the lines that create the model change.

**Start with these three short scripts:** [find an equilibrium](examples/first_equilibrium.py), [compute its growth rates](examples/first_stability.py), [follow it while a parameter changes](examples/first_branch.py).

**Find solutions.** The type of solution is chosen by the arguments of `solve`:

| Solution type | Arguments of `solve` | Example |
|---|---|---|
| Equilibrium | `Tp` (length of the simulation; any value) | [find_eq.py](examples/find_eq.py) |
| Traveling wave | `Rxsearch=True` and/or `Rzsearch=True`, first guess of the shift `ax` / `az` | [find_tw.py](examples/find_tw.py) |
| Periodic orbit | `Tsearch=True`, first guess of the period `Tp` | [find_po.py](examples/find_po.py) |
| Relative periodic orbit | `Tsearch=True` and a shift, e.g. `Rxsearch=True` | [find_rpo.py](examples/find_rpo.py) |
| Long or unstable orbits | the same, with [multiple shooting](docs/ecs_solver.md#multiple-shooting): `MultiShootECSSolver` | [find_po_multishoot.py](examples/find_po_multishoot.py) |
| Helical states in 3-D | a [screw symmetry](docs/symmetries.md#rotations-about-z-and-helical-screw-states): `solver.sigma = screw_symmetry(h)` | [find_helical.py](examples/find_helical.py) |

**Follow and branch.**

| Task | Function | Example |
|---|---|---|
| Follow a solution in a parameter | [`Continuation`](docs/continuation.md) | [continuation.py](examples/continuation.py) |
| Start new branches from unstable modes | [`load_unstable_modes`, `branch_guesses`, `search_branches`](docs/stability.md#new-branches-from-unstable-modes) | [find_branches.py](examples/find_branches.py) |

**Get a first guess.**

| Task | Function | Example |
|---|---|---|
| Run a simulation | the time stepper of the model | [simulate.py](examples/simulate.py) |
| Find near-repeats in a simulation | [`PoincareSection`, `recurrence_search`](docs/tools.md#poincaré-sections-and-recurrence-search) | [poincare_recurrence.py](examples/poincare_recurrence.py) |
| Find slow or repeating moments in saved snapshots | [`load_snapshots`, `lag_distances`, `recurrences`, `slow_points`](docs/tools.md#snapshot-series-recurrences-slow-points-and-visits) | [snapshot_analysis.py](examples/snapshot_analysis.py) |
| Find the edge between two flow states | [`EdgeTracker`](docs/tools.md#edge-tracking) | [edge_tracking.py](examples/edge_tracking.py) |
| Move a state to another grid or box | `change_grid` | [change_grid.py](examples/change_grid.py) |

**Study a solution.**

| Task | Function | Example |
|---|---|---|
| Find its symmetries, compare it with known solutions | [`find_symmetries`, `nearest_solution`](docs/symmetries.md#finding-the-symmetry-of-a-solution) | [find_symmetry.py](examples/find_symmetry.py) |
| Measure how a flow approaches and leaves it | [`reference_distances`, `exponential_rate`](docs/tools.md#approach-to-and-escape-from-an-equilibrium) | [approach_escape.py](examples/approach_escape.py), [approach_escape_snapshots.py](examples/approach_escape_snapshots.py) |

The solver classes come from `decs`, the models from `decs.physics`, and all other functions from `decs.tools`, e.g. `from decs.tools import PoincareSection, find_symmetries`.

## Ready-made models

These models come with DECS. Use them as they are, or as a pattern for your own.

| Model | Status | Description |
|---|---|---|
| `SaltFinger` | validated | salt-finger convection, fully periodic |
| `SaltFingerFraser` | validated | salt-finger convection in the units of Fraser et al. (2025), with their reduced models LPN, IFSC and MIFSC; checked against `SaltFinger` |
| `ThermohalineShear` | validated | thermohaline-shear instability (Radko 2019) |
| `BoundedQuasiStaticMagnetoConvection` | validated | quasi-static magnetoconvection; 2-D simulations checked against Bader & Zhu (2023) |
| `PlaneCouette` | validated | flow between two moving walls; the equilibria EQ1 to EQ11 checked against published values, see the [complete example](docs/plane_couette.md) |
| `TaylorCouette` | validated | flow between two turning cylinders; Taylor vortices and wavy vortices, see the [example](docs/taylor_couette.md) |
| `PipeFlow` | validated | flow through a round pipe, see the [example](docs/pipe_flow.md) |
| `SphereFlow` | validated | jets on the surface of a sphere, see the [example](docs/sphere_flow.md) |
| `ShellConvection`, `BallConvection` | validated | convection in a rotating shell or ball, see the [example](docs/rotating_convection.md) |

All models are imported from the package, e.g. `from decs.physics import SaltFinger`.

**Solutions found with DECS.** Salt-finger convection has all four solution types. They are from the paper in [How to cite](#how-to-cite):

<div align="center">
<table border="0" >
    <tr>
        <td align="center"><b>Equilibrium</b></td>
        <td align="center"><b>Traveling wave</b></td>
        <td align="center"><b>Periodic orbit</b></td>
        <td align="center"><b>Relative periodic orbit</b></td>
    </tr>
    <tr>
        <td align="center"><img src="docs/media/WF_Lx0.6.png" height="200" alt="Equilibrium WF, Lx = 0.6"/></td>
        <td align="center"><img src="docs/media/TM1_Lx0.6.webp" height="200" alt="Traveling wave TM1, Lx = 0.6"/></td>
        <td align="center"><img src="docs/media/PO3_Lx0.8.webp" height="200" alt="Periodic orbit PO3, Lx = 0.8"/></td>
        <td align="center"><img src="docs/media/RPO2_Lx0.8.webp" height="200" alt="Relative periodic orbit RPO2, Lx = 0.8"/></td>
    </tr>
    <tr>
        <td align="center">(steady)</td>
        <td align="center"><a href="docs/media/TM1_Lx0.6.mp4">full-resolution video</a></td>
        <td align="center"><a href="docs/media/PO3_Lx0.8.mp4">full-resolution video</a></td>
        <td align="center"><a href="docs/media/RPO2_Lx0.8.mp4">full-resolution video</a></td>
  </tr>
</table>
</div>

## Documentation

| Page | Content |
|---|---|
| [New problems](docs/new_problem.md) | start here: your own model, step by step |
| [How DECS finds a solution](docs/how_newton_works.md) | the solver explained in plain words, with a complete example |
| [Guide](docs/guide.md) | which options to use, starting values, memory, what to do when a solve fails |
| [ECS solver](docs/ecs_solver.md) | equations, all options, time step, multiple shooting, output files |
| [Preconditioning](docs/preconditioning.md) | the techniques above: equations, measurements, limits |
| [Stability](docs/stability.md) | Arnoldi, two-grid, eigenvalue problem, new branches from unstable modes |
| [Symmetries](docs/symmetries.md) | imposing and finding symmetries, helical states |
| [Continuation](docs/continuation.md) | following a branch, restart |
| [Tools](docs/tools.md) | edge tracking, Poincaré sections, analysis of snapshots |
| [Finding periodic orbits from turbulence](docs/finding_po_rpo.md) | step by step, from a simulation to converged orbits |
| [Physical models](docs/models.md) | governing equations and parameters |
| [Domains](docs/domains.md) | disks, pipes, spheres, shells and balls |
| [Complete example: plane Couette flow](docs/plane_couette.md) | from the equations to a model checked against published results |
| Complete examples in other domains | [cylinders](docs/taylor_couette.md), [pipe](docs/pipe_flow.md), [sphere](docs/sphere_flow.md), [shell and ball](docs/rotating_convection.md) |
| [Code layout and tests](docs/development.md) | what each file does, running the test suite |

## Contributing

Questions, bug reports, corrections and new models are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## How to cite

If you use DECS, please cite the release with its DOI, [10.5281/zenodo.23441541](https://doi.org/10.5281/zenodo.23441541), or cite our paper:

- Van Duc Nguyen, Chang Liu (2026) "Exact Coherent Structures of Salt-Finger Convection: Layering and Shear Generation." (Under review by Journal of Fluid Mechanics).

Contact: PhD candidate Van Duc (Duc) Nguyen, School of Mechanical, Aerospace, and Manufacturing Engineering, University of Connecticut, CT, USA

Email: duc.nguyen@uconn.edu

This code is built upon [Dedalus V3.0](https://dedalus-project.org/).
