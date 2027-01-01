# DECS (Dedalus-ECS)

A **Dedalus**-based solver finding **E**xact **C**oherent **S**tructures in Fluid Dynamics.

Many flows have solutions that repeat themselves exactly but are unstable, so a simulation passes near them and never stays. They are called *exact coherent structures*: equilibria, traveling waves, periodic orbits and relative periodic orbits. DECS finds them with Newton's method, tells whether they are stable, and follows them while a parameter changes. The flow itself is written with [Dedalus](https://dedalus-project.org/).

**Website:** [duc-nguyen1410.github.io/decs](https://duc-nguyen1410.github.io/decs/), with all the documentation and a search.

New here? Try the [Quick start](#quick-start), then read [How DECS finds a solution](docs/how_newton_works.md).

This code was used for the paper:
- Van Duc Nguyen, Chang Liu (2026) "Exact Coherent Structures of Salt-Finger Convection: Layering and Shear Generation." (Under review by Journal of Fluid Mechanics).

For example, some solutions identified in salt-finger convection include:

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

## Key features

- **All four solution types**, in 2-D and 3-D, in periodic boxes or between walls, and in [other domains](docs/domains.md) such as disks, pipes, spheres and balls. The solver works with any Dedalus model: a new problem is one Python class.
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
3. Get the code: `git clone https://github.com/duc-nguyen1410/decs.git`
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

This script finds an equilibrium of salt-finger convection. It starts from a stored solution that was made 5 % too strong, and Newton's method corrects it:

```python
from decs.physics import SaltFinger
from decs import ECSSolver

# the flow, on a 128 x 128 grid
model = SaltFinger(params={'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4},
                   sizes=(128, 128), bounds=(0.6, 1.0))

# the initial guess
model.load_state('examples/Lx0.6_WF/solution')
x0 = 1.05*model.get_state()

# the solver, with two options that make it fast, and the symmetry of the solution
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 100.0, 'odir': 'my_run/',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True})
solver.sigma.load_from_file('examples/symmetry_pixz.sym')

xi, success, residual, norm, properties = solver.solve(x0, Tp=0.2)
```

The residual in `my_run/output.log` falls from 70 to 2e-12 in four steps. The solution is saved as `my_run/solution.nc`, which opens directly in ParaView; set `params['ext'] = '.h5'` for HDF5. [How DECS finds a solution](docs/how_newton_works.md) explains this script and what happens inside.

Three short scripts to start from:

| Script | What it does |
|---|---|
| [first_equilibrium.py](examples/first_equilibrium.py) | find an equilibrium |
| [first_stability.py](examples/first_stability.py) | compute its growth rates |
| [first_branch.py](examples/first_branch.py) | follow it while a parameter changes |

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

## Models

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

## Documentation

| Page | Content |
|---|---|
| [How DECS finds a solution](docs/how_newton_works.md) | start here: the solver explained in plain words, with a complete example |
| [Guide](docs/guide.md) | which options to use, starting values, memory, what to do when a solve fails |
| [ECS solver](docs/ecs_solver.md) | equations, all options, time step, multiple shooting, output files |
| [Preconditioning](docs/preconditioning.md) | the techniques above: equations, measurements, limits |
| [Stability](docs/stability.md) | Arnoldi, two-grid, eigenvalue problem, new branches from unstable modes |
| [Symmetries](docs/symmetries.md) | imposing and finding symmetries, helical states |
| [Continuation](docs/continuation.md) | following a branch, restart |
| [Tools](docs/tools.md) | edge tracking, Poincaré sections, analysis of snapshots |
| [Finding periodic orbits from turbulence](docs/finding_po_rpo.md) | step by step, from a simulation to converged orbits |
| [Physical models](docs/models.md) | governing equations and parameters |
| [New problems](docs/new_problem.md) | adding your own model |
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
