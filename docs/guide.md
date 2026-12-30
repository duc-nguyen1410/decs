# Guide: which options to use

Practical advice from the problems solved with DECS so far (salt fingers, thermohaline shear, magnetoconvection, Rayleigh–Bénard convection). The numbers behind it are in [Preconditioning](preconditioning.md); all options are listed in [ECS solver](ecs_solver.md#ecssolvermodel-params). Treat the values as starting points, not as rules.

## What costs time

One GMRES vector (Newton) or one Arnoldi vector (stability) costs one **flow map**: a simulation over $T_p$ on the full grid. A solve is slow because it needs many vectors, because each flow map has many time steps, or both.

- **Stokes preconditioning** replaces the flow map by one large implicit time step (two for a traveling wave).
- **The other techniques** reduce the number of vectors.

None of them changes the solution: it is always accepted on the residual of the original problem.

## Choose the Newton method

| Solution | Model | Options |
|---|---|---|
| Equilibrium | a scalar diffuses much more slowly than momentum: salinity, temperature at high $Pr$ | `stokes_precond_dt`, `advdiff_precond`, `krylov_recycle`, all symmetries |
| Traveling wave | the same | `stokes_precond_dt`, `advdiff_precond`, all symmetries |
| Equilibrium or traveling wave | other models | `stokes_precond_dt`, all symmetries |
| Periodic or relative periodic orbit | any | `krylov_recycle` with `gmres_rel_tol`; [multiple shooting](ecs_solver.md#multiple-shooting) for long or unstable orbits |

Starting values:

```python
# equilibrium with a slowly diffusing scalar
{'stokes_precond_dt': 1.0, 'advdiff_precond': True, 'krylov_recycle': 400, 'gmres_rel_tol': 1e-3}
# periodic orbit (flow map)
{'krylov_recycle': 100, 'gmres_rel_tol': 1e-3, 'krylov_dim': 80, 'krylov_dim_min': 1}
```

- **`stokes_precond_dt`** is not a time step for accuracy: choose it large. Salt fingers use 1, thermohaline shear 10; for convection in free-fall units, 0.1 to 1 thermal diffusion time gave similar counts. The solution does not depend on it.
- **`gmres_rel_tol`** 1e-3 is a good default. In 3-D, 1e-2 was used.
- **`stokes_krylov_dim`** (default 200): raise it for hard 3-D cases (600 for thermohaline shear, 128×64×48).
- **`trust_radius`** must allow the step that is needed: it is an absolute length in the norm of the state.
- **Time step of the flow map:** use a fixed `init_dt`, or `cfl_number` 0.3. A step that changes with the state (`use_CFL`) disturbs the finite differences of Newton.

**When the advection–diffusion solve does not help.** At $Pr = 1$ the velocity is as slow as the temperature, and its advection is still left to GMRES. In convection it saved little at $Ra = 10^4$ and needed more GMRES vectors at higher $Ra$ ($10^5$ in 2-D, $2\times10^4$ in 3-D).

## Impose every symmetry

With Stokes preconditioning, impose all symmetries of the solution, not only one. This cuts the number of vectors, and in 3-D the advection–diffusion solve stalls without them and needs a much more expensive factorisation. Find them with `find_symmetries`; see [how](preconditioning.md#first-impose-every-symmetry-of-the-solution).

Newton then finds only solutions with these symmetries. Drop one to look for a branch that breaks it. Stability is not affected: symmetry-breaking modes are still found.

## Choose the stability method

| Case | `stability_method` |
|---|---|
| Any solution, first choice | `'arnoldi'` |
| Large grid, slow modes that Arnoldi separates only after many vectors | `'two-grid'` |
| Check on a small grid (up to about 48²) | `'evp'` |
| 2-D equilibrium, quick look | `'stokes'` (experimental, not recommended in general) |

- **Stop early:** set `arnoldi_tol` (1e-5 to 1e-6) and `arnoldi_nconv` above the number of unstable modes. `Neigen` is then only the maximum.
- **In a continuation** set `arnoldi_warm_start=True`: each point starts from the modes of the previous one.
- **Two-grid needs a coarse grid that resolves the modes.** In 3-D thermohaline shear ($Ri = 15.3$), half the points in every direction gave a false mode; 96×32×36 worked. Confirm important points, such as a change of stability, with `'arnoldi'`.
- **Oscillating modes** are found by all methods. `'stokes'` finds them only if its coarse grid does.
- **Small growth rates:** check `residual.mtx`, and reduce `init_dt` before trusting a rate close to zero.

## Work from small to large

1. Converge on a small 2-D grid, where every trial takes seconds.
2. Find the symmetries of the solution and impose them.
3. Move it to the production grid with [`change_grid`](../examples/change_grid.py) and converge again.
4. Continue in the parameter in small steps: each converged point is the guess for the next.
5. Repeat one point on a finer grid and with a smaller `init_dt` before using the numbers.

## Memory

Rank 0 holds all Krylov vectors; more processes do not reduce this.

| Item | Vectors on rank 0 |
|---|---|
| GMRES | `krylov_dim` (or `stokes_krylov_dim`) + 1 |
| `krylov_recycle` | a second GMRES basis, and four per pair kept |
| Arnoldi | `Neigen` + 1 |

One vector takes 8 bytes per unknown: 16 MB for thermohaline shear at 128×64×48. On that grid the solve with `krylov_recycle` 400 and `stokes_krylov_dim` 600 took 102.5 GB on rank 0. If memory is short, reduce `krylov_recycle` first, but not too far: with 100 pairs and 300 vectors the same solve fell back to the flow map.

## When something goes wrong

| What you see | Likely cause | What to try |
|---|---|---|
| Log: GMRES did not reach its tolerance, "continuing with the flow map" | the flow carries a slow scalar faster than it diffuses, or a symmetry is missing | `advdiff_precond`, all symmetries, larger `stokes_krylov_dim` |
| Error "advdiff_precond is not available" | the model names no slow scalar | define [`slow_scalars`](new_problem.md#slowly-diffusing-scalars) |
| Error that a symmetry does not map grid points to grid points | the solution is not centered | move it by the `center` that [`find_symmetries`](symmetries.md#finding-the-symmetry-of-a-solution) reports |
| Newton takes many tiny steps | poor guess, or `trust_radius` too small | better guess, smaller continuation step, larger `trust_radius` |
| Newton stagnates at a small residual above `tol` | `tol` is absolute and too small for the size of the state | compare it with the norm of the state |
| Newton returns to the solution you started from | the guess is not close enough to the new branch | [guesses from unstable modes](stability.md#new-branches-from-unstable-modes) |
| Log: "Stability skipped" | the residual over $T_p$ is not below 1e-6 | converge further, or pass `residual_tol` to `solver.stability` |
| Residual of a traveling wave over $T_p$ stays above `tol` | time error of the flow map | normal; the solver checks it with half the time step |
