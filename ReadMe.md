# DECS (Dedalus-ECS)

A **Dedalus**-based solver finding **E**xact **C**oherent **S**tructures in Fluid Dynamics.

DECS takes a flow model written with [Dedalus](https://dedalus-project.org/), finds its equilibria, traveling waves, periodic orbits and relative periodic orbits with a Newton–Krylov method, computes their stability, and follows them in a parameter.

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

- **All four solution types**, in 2-D and 3-D, in periodic boxes or between walls. The solver works with any Dedalus model: a new problem is one Python class.
- **Fast solves.** Preconditioners replace long simulations by single implicit time steps, or reduce their number (see [Techniques](#techniques)).
- **Stability of every solution type**, with early stopping, warm start and a two-grid method for slow modes.
- **Continuation** in a parameter or in the domain size, around folds, with restart.
- **Symmetries:** impose one or several (reflections, shifts, rotations, screw symmetry), and find those of a solution.
- **Tools for initial guesses:** Poincaré sections, recurrence search, multiple shooting, edge tracking, new branches from unstable modes.
- **Parallel** with MPI. There is nothing to compile.

## Installation

DECS is plain Python on top of [Dedalus v3](https://dedalus-project.org/); there is nothing to build. Install Dedalus (e.g. with conda, following the Dedalus instructions), which brings `numpy`, `scipy`, `h5py`, `mpi4py` and `matplotlib`. For `.nc` output also install `netCDF4`. Then clone this repository and run scripts from it (the examples add the repository root to `sys.path` themselves).

## Quick start

Find an equilibrium of salt-finger convection from a stored state:

```python
from physics import SaltFinger, Symmetry
from ecs_core import ECSSolver

model = SaltFinger(params={'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4},
                   sizes=(128, 128), bounds=(0.6, 1.0))
model.load_state('examples/Lx0.6_WF/solution')       # initial guess

solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 20.0, 'odir': 'eq_output/'})
solver.sigma.load_from_file('examples/symmetry_pixz.sym')   # optional imposed symmetry
# several at once: solver.sigma = SymmetryGroup().load_from_file('examples/symmetry_pixz_shiftreflect.sym')
xi, success, residual, norm, properties = solver.solve(x0=model.get_state(), Tp=0.2)
```

Run in parallel with MPI, e.g. `mpiexec -n 4 python3 find_eq.py`.

For an equilibrium or a traveling wave, add the preconditioners. The solution is the same. The stored state above is almost converged already, so here both take about the same time; from a more distant guess, such as the next point of a continuation, the preconditioned solve is much faster (see [Techniques](#techniques)):

```python
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 20.0, 'odir': 'eq_output/',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True, 'gmres_rel_tol': 1e-3})
```

States are saved as NetCDF (`.nc`), which opens directly in ParaView; set `params['ext'] = '.h5'` for HDF5.

## Techniques

One Krylov vector normally costs one simulation over the period (a *flow map*). These options make it cheaper or need fewer of them. All are off by default, and none changes the solution.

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

| Solution type | `solve` arguments | Example |
|---|---|---|
| Equilibrium | `Tp` (fixed integration time) | [find_eq.py](examples/find_eq.py) |
| Traveling wave | `Rxsearch=True` and/or `Rzsearch=True`, initial shift `ax` / `az` | [find_tw.py](examples/find_tw.py) |
| Periodic orbit | `Tsearch=True`, initial period `Tp` | [find_po.py](examples/find_po.py) |
| Relative periodic orbit | `Tsearch=True` and a shift search, e.g. `Rxsearch=True` | [find_rpo.py](examples/find_rpo.py) |
| PO / RPO by multiple shooting | `MultiShootECSSolver(model, {..., 'n_segments': m})`, same `solve` arguments, see [docs](docs/ecs_solver.md#multiple-shooting) | [find_po_multishoot.py](examples/find_po_multishoot.py) |
| Parameter continuation | `Continuation(solver, params).run_continuation(...)`; resume a stopped run with `restart_continuation(...)` | [continuation.py](examples/continuation.py) |
| Poincaré section, recurrence search | `PoincareSection(model, observable, level).run(x0, T)`, `recurrence_search(...)`, see [docs](docs/tools.md#poincaré-sections-and-recurrence-search) | [poincare_recurrence.py](examples/poincare_recurrence.py) |
| Edge tracking | `EdgeTracker(model, params).track(x_lam, x_turb, T_track)`, see [docs](docs/tools.md#edge-tracking) | [edge_tracking.py](examples/edge_tracking.py) |
| Recurrences, slow points, visits in snapshots | `load_snapshots(...)`, `lag_distances(...)`, `recurrences(...)`, `slow_points(...)`, see [docs](docs/tools.md#snapshot-series-recurrences-slow-points-and-visits) | [snapshot_analysis.py](examples/snapshot_analysis.py) |
| New branches from unstable modes | `load_unstable_modes(...)`, `branch_guesses(...)`, `search_branches(solver, x, guesses, odir)`, see [docs](docs/stability.md#new-branches-from-unstable-modes) | [find_branches.py](examples/find_branches.py) |
| Approach to / escape from an equilibrium (distance vs exp(λt)) | `reference_distances(...)`, `exponential_rate(T, D, window)`, see [docs](docs/tools.md#approach-to-and-escape-from-an-equilibrium) | [approach_escape.py](examples/approach_escape.py), [approach_escape_snapshots.py](examples/approach_escape_snapshots.py) |
| Symmetries of a solution, compare with known ones | `find_symmetries(model, x)`, `nearest_solution(model, x, catalogue)`, see [docs](docs/symmetries.md#finding-the-symmetry-of-a-solution) | [find_symmetry.py](examples/find_symmetry.py) |
| Helical (screw-symmetric) states in 3-D | `solver.sigma = screw_symmetry(h)` (= `Symmetry(rz=1, az=0.25*h)`), `helical_guess(...)`, `helical_diagnostics(...)`, see [docs](docs/symmetries.md#rotations-about-z-and-helical-screw-states) | [find_helical.py](examples/find_helical.py) |
| Change grid / domain size | `change_grid(model_old, model_new)` | [change_grid.py](examples/change_grid.py) |
| Direct simulation | Dedalus IVP solver of a model | [simulate.py](examples/simulate.py) |

The solver classes are imported from `ecs_core`, everything else in the last rows from `tools`, e.g. `from tools import PoincareSection, find_symmetries`.

## Models

| Model | Status | Description |
|---|---|---|
| `SaltFinger` | validated | salt-finger convection, fully periodic |
| `SaltFingerFraser` | validated | salt-finger convection in the units of Fraser et al. (2025), with their reduced models LPN, IFSC and MIFSC; checked against `SaltFinger` |
| `ThermohalineShear` | validated | thermohaline-shear instability (Radko 2019) |
| `BoundedSaltFinger`, `DiffusiveConvection`, `ShearedDiffusiveConvection`, `WallShearedDiffusiveConvection` | not validated | other double-diffusive problems |
| `BoundedQuasiStaticMagnetoConvection` | validated | quasi-static magnetoconvection; 2-D simulations checked against Bader & Zhu (2023) |
| `BoundedQuasiStaticMagnetoConvection_SingleMode` | not validated | its single-mode reduction |

All models are imported from the package, e.g. `from physics import SaltFinger`.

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
| [Code layout and tests](docs/development.md) | what each file does, running the test suite |

## How to cite

If you use DECS, please cite the release with its DOI, [10.5281/zenodo.23441541](https://doi.org/10.5281/zenodo.23441541), or cite our paper:

- Van Duc Nguyen, Chang Liu (2026) "Exact Coherent Structures of Salt-Finger Convection: Layering and Shear Generation." (Under review by Journal of Fluid Mechanics).

Contact: PhD candidate Van Duc (Duc) Nguyen, School of Mechanical, Aerospace, and Manufacturing Engineering, University of Connecticut, CT, USA

Email: duc.nguyen@uconn.edu

This code is built upon [Dedalus V3.0](https://dedalus-project.org/).
