# Changes

## 0.3.0 (in work)

- **All code is now in one package, `decs`**: `from decs import ECSSolver, Continuation`, `from decs.physics import ...`, `from decs.tools import ...`. Scripts with the older names `physics`, `ecs_core` and `tools` still run. In a folder of your own, any name is now free, also `physics` or `tools`.
- Models in every domain of Dedalus: boxes, disks, pipes, spheres, shells and balls. A model only creates its bases; Newton, Arnoldi and two-grid stability, symmetries, files and `change_grid` work there. In round domains, `turn` is the shift along the angle (`Symmetry(turn=1/3)`, `solver.solve(x, Tp, turn=0.1)`), and `az` is the shift along a pipe. See [Domains](docs/domains.md).
- New model `TaylorCouette`: the flow between two turning cylinders, in 2-D and 3-D, compared with published results. See [the example](docs/taylor_couette.md).
- New models `PipeFlow`, `SphereFlow`, `ShellConvection` and `BallConvection`, each with a page that goes from the equations to the comparison with published results: [pipe](docs/pipe_flow.md), [sphere](docs/sphere_flow.md), [shell and ball](docs/rotating_convection.md).

- New tool `dmd_periods`: guesses for periodic orbits from a part of one period of snapshots, before the flow has come back. See [the tools page](docs/tools.md#periods-from-a-short-window).
- Fixed: `stokes_precond_dt` with a searched shift gave a wrong wave, which the flow map then rejected, if a model had linear terms on the right-hand side of its equations. No model of 0.2.0 has such terms. Models with a constant force are now allowed too, also in `stability_method='stokes'`.
- `krylov_recycle` now helps along a whole branch: `Continuation` keeps the stored vectors from one point to the next, and they are also used with `stokes_precond_dt` alone. Preparing them is about 20 times faster. See [the measurements](docs/preconditioning.md#along-a-branch).
- GMRES with `gmres_rel_tol` or `stokes_precond_dt` is faster when it needs many vectors: the test that stops it solved a growing least-squares problem after every vector (0.6 s each at 1000 vectors) and now only when GMRES is about to stop. The step inside the trust region is computed with a direct formula instead of a general optimiser: 0.5 s instead of 47 s at 800 vectors.
- Fixed: long continuations on several processes stopped with "Too many communicators" when the parameter is in `rebuild_params` or is a box size. Each new point made about 60 MPI communicators that were never released; now they are made once and shared.
- Fixed: after `restart_continuation`, the residual of the first guess was computed with the run time `Tp` of the solver (0.2 by default), not that of the continuation. Only the length of the first step was affected, not the solutions.
- A model without an optional method, such as `build_evp_problem` or `set_snapshots`, now gives a message that names the missing method. Before, `solve_evp` could end with "maximum recursion depth exceeded". The example `my_own_flow.py` also works for continuation in the box size.
- The ReadMe and the home page of the website now start with building your own model. The ready-made models come later.
- Fixed: the examples `my_own_flow.py`, `sphere_flow.py` and `plane_couette.py` ended with `KeyError` when run on several processes.
- Fixed: a simulation whose time step changes often needed more and more memory, up to more than twice that of the first steps. The memory now stays constant (Linux). Results are the same up to round-off.
- New `continuation_type` `'pseudo-arclength'`: Newton searches for the parameter too, so a branch can be followed around a fold. The default is unchanged. An unknown `continuation_type` now gives an error; before, it was taken as `'arclength'`. See [Continuation](docs/continuation.md#through-a-fold-pseudo-arclength).
- New model option `time_scheme`: `'RK443'` instead of the default `'RK222'`. It allows larger time steps, each about twice as expensive. See [Models](docs/models.md).
- `pack_xi` warns when a run length or shift that you give is not used. The solver takes these values from its options or from the last `solve`, so `solver.stability(solver.pack_xi(x, 5.0))` silently used the default 0.2.

## 0.2.0 (2026-12-31)

DECS now covers more flows, solves faster and can be installed with pip. All documentation is also on the website, [duc-nguyen1410.github.io/decs](https://duc-nguyen1410.github.io/decs/).

### If you used 0.1.1

**Wave speeds in the output of 0.1.1 are wrong.** The values `cx`, `cy`, `cz` in `flow_properties.csv` and in the log were computed as `a*Tp*L`; the right formula is `a*L/Tp`. Divide the old values by `Tp**2` to correct them. The solutions and the shifts `ax`, `ay`, `az` are not affected.

Stored states of 0.1.1 still load. Scripts need these changes:

| 0.1.1 | 0.2.0 |
|---|---|
| `from ecs_core.ecs_core import ECSSolver` | `from ecs_core import ECSSolver` |
| `from continuation.continuation import Continuation` | `from ecs_core import Continuation` |
| `solver.NewtonSolver(...)` | `solver.solve(...)` |
| `model.set_CFL(...)` | `model.set_cfl(...)` |
| `SaltFinger(..., mode='sim')` or `mode='ecs'` | leave `mode` out |

### New flows

- `PlaneCouette`: plane Couette flow. Its equilibria EQ1 to EQ10 are compared with published values in [a complete example](docs/plane_couette.md), which also shows how to add a flow of your own.
- `ThermohalineShear`: thermohaline-shear instability.
- `SaltFingerFraser`: salt fingers in the units of Fraser et al. (2025), with their reduced models.
- `BoundedQuasiStaticMagnetoConvection`: quasi-static magnetoconvection between walls.

### New in the solvers

- **Faster Newton solves:** Stokes preconditioning (`stokes_precond_dt`), advection–diffusion preconditioning (`advdiff_precond`) and Krylov subspace recycling (`krylov_recycle`). See [Preconditioning](docs/preconditioning.md) for the measured times.
- **Faster stability:** the Arnoldi iteration stops when the leading modes have converged, can start from known modes, and can use a coarse grid (`stability_method='two-grid'`).
- **Symmetries:** several at once (`SymmetryGroup`), rotations and screw symmetry, and a search for the symmetries of a solution.
- **Initial guesses:** multiple shooting, Poincaré sections, recurrence search, edge tracking, and new branches from unstable modes.

### Installation and documentation

- `pip install git+https://github.com/duc-nguyen1410/decs.git`, after Dedalus. Your own equations can stay in your own folder.
- Guides for new readers, three beginner scripts, and a [guide for contributors](CONTRIBUTING.md).
- The Git history no longer holds large snapshot files, so a clone is about 40 MB instead of 520 MB. Copies made before 2026-12-31 have the old history: clone again instead of pulling.
