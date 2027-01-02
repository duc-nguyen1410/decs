# Code layout and tests

This page is for people who want to read or change the code. To use DECS, you do not need it.

## Where to start reading

1. [How DECS finds a solution](how_newton_works.md): the main idea, in plain words.
2. `decs/ecs_core/newton.py`: the solver. Its first lines tell how to read the file.
3. `decs/physics/base.py` and `decs/physics/salt_finger.py`: what a flow model is, and a complete one.
4. `decs/ecs_core/stability.py` and `decs/ecs_core/continuation.py`: what can be done with a solution.

Each file starts with a short text that says what it is for. Most functions say what goes in and what comes out.

## Package layout

```
decs/__init__.py                 from decs import ECSSolver, Continuation
physics.py, ecs_core.py, tools.py   the names before 0.3.0; each stands for the package in decs/

decs/physics/                    physical models (Dedalus problems)
  base.py                   FluidModel: state <-> vector, time integration, derivatives
  domain.py                 the directions of a domain, read from the Dedalus bases: periodic, angle, wall
  state_io.py               save_state / load_state (.h5, .nc)
  factor_memory.py          keeps the memory constant when the time step changes
  symmetry.py               Symmetry, SymmetryGroup and reflection / rotation / translation operators
  rotation.py               rotation by 90 degrees about z on grid data (pure numpy)
  double_diffusion_base.py  DoubleDiffusion: shared base of double-diffusive models
  salt_finger.py            SaltFinger
  salt_finger_fraser.py     SaltFingerFraser: units of Fraser et al. (2025), models full/LPN/IFSC/MIFSC
  thermohaline_shear.py     ThermohalineShear
  magneto.py                BoundedQuasiStaticMagnetoConvection
  taylor_couette.py         TaylorCouette: between two cylinders
  pipe_flow.py              PipeFlow
  sphere_flow.py            SphereFlow: surface of a sphere
  rotating_convection.py    ShellConvection, BallConvection
decs/ecs_core/                   ECS solver
  newton.py                 ECSSolver: Newton-Krylov hookstep solver
  multishoot.py             MultiShootECSSolver: multiple shooting for PO / RPO
  krylov.py                 GMRES, hookstep and trust region (pure numpy)
  stability.py              Floquet stability analysis
  arnoldi.py                Arnoldi iteration, Ritz values, neutral directions
  advdiff_precond.py        advection-diffusion preconditioner
  two_grid.py               two-grid preconditioned stability
  stokes_stability.py       Stokes-preconditioned eigenvalue solver (experimental, 2-D equilibria)
  continuation.py           Continuation: natural / pseudo-arclength continuation
  output.py                 logs, CSV and parameter files
decs/tools/                      tools around the solver (need only a model)
  poincare.py               PoincareSection, recurrence_search: initial guesses for PO / RPO
  edge.py                   EdgeTracker: edge tracking by bisection
  symmetry_search.py        find_symmetries, symmetry_distance, nearest_solution
  change_grid.py            change_grid: state on another grid / domain size (spectral)
  dmd.py                    dmd_periods: periods from less than one period of snapshots
  snapshots.py              load_snapshot(s): states from Dedalus snapshot files
  timeseries.py             lag_distances, recurrences, slow_points, reference_distances, exponential_rate
  branches.py               guesses for new branches from unstable modes, Newton from them
  helical.py                screw symmetry, helical initial guesses and diagnostics (3-D)
examples/                   example scripts and example solutions
tests/                      test suite (pytest), see Tests below
docs/                       documentation
```

## Tests

The tests check that the code still gives the right results. Run them after every change (a few minutes, needs `pytest`):

```bash
python -m pytest tests
```

- `test_krylov.py`: GMRES, hookstep and trust region on small matrices.
- `test_integration.py`: time integration (solver reuse, step callback, parameter changes, observables), symmetry search and grid changes.
- `test_newton_convergence.py` and `test_real_fields.py`: Newton convergence and real fields.
- `test_stokes_precond.py`, `test_advdiff_precond.py`: the preconditioners of the Newton solve; the same solutions as with the flow map, and fewer vectors.
- `test_arnoldi_stop.py`, `test_two_grid.py`, `test_stokes_stability.py`, `test_neutral_basis.py`, `test_stability_save.py`: the stability methods.
- `test_poincare.py`: Poincaré crossings and recurrences of a toy limit cycle.
- `test_multishoot.py`: multiple shooting (one segment equals single shooting exactly; Jacobian against finite differences).
- `test_dmd.py`: period and drift of made-up orbits from 0.8 of a period, and the period of PO3 from 0.9 of a period, 5 % off the orbit.
- `test_edge.py`: edge tracking on a bistable toy model with a known edge state.
- `test_old_names.py`: scripts with the names before 0.3.0 (`physics`, `ecs_core`, `tools`) still run, and get the same classes.
- `test_folds.py`: continuation around a fold on an equation with a known exact solution (Bratu), with both predictors, Stokes preconditioning, a changing box size and a restart.
- `test_branches.py`: reading unstable modes (real and complex), branch guesses and the classification of Newton results.
- `test_tools.py`: snapshot reading, batched distances of a snapshot series (against `shifted_distance`), recurrences, slow points and `symmetry_distance`.
- `test_salt_finger_fraser.py`: `SaltFingerFraser` against `SaltFinger` after unit conversion (flow map, fluxes, parameter update, EVP); reduced models: LPN and IFSC against the `SaltFinger` options, no mean flow in IFSC, inertia-free fluctuations and the mean-flow equation of MIFSC.
- `test_flow_properties.py`: flow properties of the double-diffusive models: solver and simulation output, kinetic-energy balance, stirring raises the fluxes.
- `test_bounded_models.py`: wall-bounded models: a time step depends on the state only.
- `test_rotation.py`: rotation about $z$ on grid data (pure numpy), and with Dedalus: $R^2$ against the reflections, equivariance of the flow map, screw projection and helical diagnostics.
- `test_symmetry_group.py`: several symmetries imposed together (`SymmetryGroup`): orders, commutation, multi-line `.sym` files, the projection, the solver map (single `Symmetry` unchanged) and stability without the constraint.
- `test_regression.py`: two Newton iterations of every solution type (EQ, TW, PO, RPO), with fixed time steps and with CFL, plus Arnoldi stability, on a 32² grid. The results must equal `tests/data/regression_reference.npz` exactly.

If a change is *meant* to alter the numerical results, check the new results, then regenerate the reference with `python tests/make_reference.py` and commit it with the change. On another machine or Dedalus/FFTW build, rounding can differ slightly: run with `DECS_EXACT=0` to accept relative differences below 1e-6.
