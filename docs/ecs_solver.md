# ECS solver

`ecs_core` finds exact coherent structures (ECS) of any model in `physics/` with a Newton–Krylov method. This page describes the solver, its options and its output files. See also [Symmetries](symmetries.md), [Stability](stability.md), [Continuation](continuation.md) and [Tools](tools.md).

```python
from ecs_core import ECSSolver, Continuation
```

## The problem being solved

Let $F^{T}(x)$ be the flow map: the state $x$ (all model fields, flattened) integrated forward over time $T$. An ECS satisfies

$$x = \sigma\, S(a_x, a_y, a_z)\, F^{T}(x)$$

where $S$ shifts the state by $(a_x L_x, a_y L_y, a_z L_z)$ and $\sigma$ is an optional imposed symmetry. The unknowns are

$$\xi = [x,\ (T),\ (a_x),\ (a_y),\ (a_z)]$$

where the period and shifts are included only when searched. Each searched parameter adds one phase condition, which removes the neutral direction (time or space translation) that would otherwise make the solution non-unique.

| Solution | Searched unknowns |
|---|---|
| Equilibrium (EQ) | $x$ only; $T$ is a fixed integration time |
| Traveling wave (TW) | $x$, one or more shifts $a$ |
| Periodic orbit (PO) | $x$, $T$ |
| Relative periodic orbit (RPO) | $x$, $T$, one or more shifts $a$ |

Each Newton step solves $J\,\delta\xi = -r$ with GMRES, using only matrix-free products $J v$ (finite-difference time integrations), and limits the step with a hookstep trust region.

## `ECSSolver(model, params)`

`model` is a model built with its problems (the default on construction). Options in `params`, with defaults:

| Key | Default | Meaning |
|---|---|---|
| `odir` | `'ecs_output/'` | output directory |
| `tol` | `1e-6` | convergence: Newton residual norm $\lVert x - G(x)\rVert$ |
| `max_iter` | `20` | maximum Newton iterations |
| `krylov_dim` | `50` | maximum Krylov vectors per Newton step |
| `krylov_dim_min` | `20` | minimum Krylov vectors before GMRES may stop on `gmres_min_error` |
| `gmres_min_error` | `1e-20` | GMRES stopping threshold (squared linear-model residual) |
| `gmres_rel_tol` | `None` | stop GMRES at this relative residual of the linear system, e.g. `1e-3` (`None`: use `krylov_dim` vectors) |
| `krylov_recycle` | `0` | reuse the GMRES vectors of the previous Newton steps to precondition the next one: number of pairs kept (0: off), see [here](preconditioning.md#3-krylov-subspace-recycling-krylov_recycle) |
| `cfl_number` | `None` | automatic time step: `solve()` sets the model's `init_dt` from the initial guess for this CFL number, e.g. `0.3`, see [below](#automatic-time-step) (`None`: the `init_dt` given to the model) |
| `stokes_precond_dt` | `None` | equilibria and traveling waves: Newton on one implicit time step of this size instead of the flow map, see [here](preconditioning.md#1-stokes-preconditioning-stokes_precond_dt) |
| `stokes_krylov_dim` | `200` | maximum Krylov vectors per Newton step with `stokes_precond_dt` |
| `advdiff_precond` | `False` | with `stokes_precond_dt`: also invert the equation of the slowly diffusing scalars (salinity, or temperature at high $Pr$) with the flow of the state; needed for thermohaline shear, see [here](preconditioning.md#2-advectiondiffusion-preconditioning-advdiff_precond) |
| `trust_radius` | `1.0` | initial trust radius of the hookstep |
| `trust_radius_max` | `trust_radius` | largest radius the trust region may grow back to |
| `trust_radius_min` | `1e-4` | smallest radius |
| `eps_x` | `None` | finite-difference step $\lVert\epsilon v\rVert$ for $J v$; `None`: $10^{-7}\,\lVert x\rVert$, near the minimum of round-off and curvature error. A number is used as it is |
| `eps_t` | `1e-6` | time step for $\partial_t x$ (period phase condition) |
| `computeStability` | `False` | run stability analysis after convergence |
| `stability_method` | `'arnoldi'` | `'arnoldi'` (any solution), `'two-grid'` (any solution, corrections from a coarser grid), `'evp'` (equilibria and traveling waves) or `'stokes'` (experimental, 2-D equilibria), see [Stability](stability.md) |
| `Neigen` | `50` | Arnoldi iterations (the maximum with `arnoldi_tol`); with `'evp'`, number of eigenvalues returned |
| `arnoldi_tol` | `None` | Arnoldi: stop once the `arnoldi_nconv` leading modes have relative Ritz residual below this (`None`: always `Neigen` iterations) |
| `arnoldi_nconv` | `5` | Arnoldi: number of leading modes that must converge (and that `arnoldi_warm_start` keeps) |
| `stability_guess` | `None` | Arnoldi: list of state vectors close to the wanted modes, used as the start vector (`None`: random) |
| `arnoldi_warm_start` | `False` | each analysis keeps its `arnoldi_nconv` leading modes as `stability_guess` for the next one (continuation); with `'two-grid'` it also keeps the coarse-grid basis |
| `Nsave_modes` | `5` | number of unstable modes written to disk, most unstable first (`None`: all); the eigenvalue files list all the modes computed |
| `coarse_sizes` | `1/2` | with `'two-grid'` and `'stokes'`: the coarse grid, as a fraction of the points in each direction (a direction with 16 points or fewer is kept) or as a grid, e.g. `(128, 32)` for a `(384, 64)` model |
| `coarse_dt` | `None` | with `'two-grid'`: time step of the coarse grid (`None`: the CFL number of the fine grid, so about twice its `init_dt` on a grid of 1/2) |
| `coarse_krylov` | `250` | with `'two-grid'`: maximum number of Arnoldi vectors on the coarse grid |
| `evp_target` | `0.0` | with `'evp'`: the sparse eigenvalue search returns eigenvalues nearest this value (keep 0, see [Stability](stability.md#eigenvalue-problem-evp)) |
| `projectNeutralDrift` | `False` | Arnoldi: project neutral (shift / time) directions out of the analysis; EVP: drop the modes that are neutral shifts of the base state and return `Neigen` other modes |
| `save_ecs_history` | `False` | keep the iterate of every Newton step (`solution_iter_<i>`) instead of overwriting `solution` |
| `log_filename` | `'output.log'` | run log name |

**Trust region.** If a step does not reduce the residual, the radius is halved and the step recomputed. For the next Newton step the radius is updated from the ratio of actual to predicted residual reduction: doubled (up to `trust_radius_max`) after a good step that was limited by the radius, halved after a poor one, otherwise kept. Each step is logged as `Trust region: used ..., actual/predicted reduction ..., next ...`.

### `solver.solve(x0, Tsearch=False, Rxsearch=False, Rysearch=False, Rzsearch=False, Tp=20.0, ax=0.0, ay=0.0, az=0.0)`

- `x0`: initial state, e.g. `model.get_state()` after `model.load_state(...)`.
- `Tp`: integration time for equilibria, initial period for orbits.
- `ax`, `ay`, `az`: initial shifts as fractions of the domain length (used when the matching `R*search` is on).

Returns `(xi, success, residual, norm, properties)`: the final unknowns, whether `tol` was reached, the residual norm, $\lVert x\rVert$, and a dict of searched parameters plus the model's flow properties. Use `solver.unpack_xi(xi)` to get `(x, Tp, ax, ay, az)`.

### Automatic time step

With `cfl_number`, `solve()` chooses the model's `init_dt` before the first Newton step and then keeps it fixed:

$$\Delta t = \frac{C}{f}, \qquad f = \max_{\mathbf{x},\,t}\ \sum_i \frac{|u_i|}{\Delta x_i},$$

where $C$ is `cfl_number` and $f$ is the largest grid-crossing frequency at 20 times along the flow of the initial guess over $T_p$, with the background shear included. This costs about one flow map. The step used is printed in `output.log` (`initial dt`).

- **Why fixed.** Newton needs the same flow map in every evaluation: a step that changes with the state (`use_CFL`) adds small jumps to $G$, which spoil the finite differences.
- **Why not an automatic $C$.** $C$ belongs to the time scheme (RK222) and varies much less between flows than the step itself. Recommended: 0.3. Measured for thermohaline shear: in 2-D (192×32) 0.4 is stable and 0.5 is not; in 3-D (128×16×48) 0.4 is not stable, and at 0.3 the leading eigenvalues of the flow map are those at 0.25.
- **Accuracy.** An equilibrium does not depend on the step. A traveling wave or an orbit does: the flow map of three salt-finger solutions changed by 1e-4 to 4e-4 (relative) at $C = 0.5$ and by about four times less at 0.25. Use a smaller $C$ for final values.
- The step comes from the initial guess. If the solution is much stronger than the guess (e.g. a base state plus a small eigenmode), give `init_dt` yourself.

`model.cfl_timestep(x0, Tp, safety)` gives the same step without a solver.

### Faster solves

The [guide](guide.md) says which options to use for which problem; [Preconditioning](preconditioning.md) explains the methods.

## Multiple shooting

`MultiShootECSSolver(model, params)` (`ecs_core/multishoot.py`) finds periodic orbits and relative periodic orbits like `ECSSolver`, with the period split into $m$ segments (`'n_segments'`, default 2) of time $\tau = T_p/m$, each with its own initial state:

$$\xi = [x_1, \dots, x_m, T_p, a_x, \dots],\qquad
r_i = x_{i+1} - F^{\tau}(x_i)\ (i < m),\qquad r_m = x_1 - \sigma S(a) F^{\tau}(x_m),$$

with the phase conditions of `ECSSolver` on $x_1$. It is a drop-in replacement: same `solve` arguments, same options, same output; $x_1$ is the saved solution and the stability is that of the full period. The initial segments are obtained by integrating `x0`.

```python
from ecs_core import MultiShootECSSolver
solver = MultiShootECSSolver(model, {'n_segments': 4, 'tol': 1e-9, 'trust_radius': 20.0, 'odir': 'po_ms/'})
xi, success, residual, norm, properties = solver.solve(x0=x0, Tsearch=True, Tp=Tp)
```

- **Cost.** One Jacobian-vector product integrates each segment once, one period in total, as in single shooting; in serial an iteration costs the same. The unknowns and the Krylov basis are $m$ times larger (`krylov_dim` vectors of $m N$ numbers).
- **When it helps.** Perturbations grow over $\tau$ instead of $T_p$, so long or strongly unstable orbits are better conditioned: fewer GMRES vectors and a larger basin of convergence, e.g. from rough recurrences of a turbulent run. For short, mildly unstable orbits single shooting is as good.
- **Residual and trust region.** The residual norm adds the mismatches of all $m$ segments, and `trust_radius` applies to the whole step $(dx_1, \dots, dx_m)$.
- **Limitations.** Segments are integrated one after another (no parallelism over segments yet). With `Continuation`, predicted points are re-split by integrating $x_1$.

With `n_segments=1` the solver is `ECSSolver` exactly (tested bit for bit on the regression cases).

## Output files

In `odir` of a Newton solve:

| File | Content |
|---|---|
| `output.log` | parameters and residual of every Newton iteration |
| `flow_properties.csv` | searched parameters and flow properties of every iterate |
| `solution.<ext>` | current iterate (the converged solution at the end) |
| `T.txt`, `ax.txt`, ... | current period / shifts |
| `tol.txt` | current residual |
| `snapshots/`, `flowproperties/`, `meanprofiles/` | time history of a converged TW / PO / RPO, if `model.save_snapshots` etc. are on |
| `stability/eigenvalues.mtx`, `growthrate.mtx`, `residual.mtx` | Floquet multipliers, growth rates, Ritz residuals (Matrix Market) |
| `stability/unstable_mode_<i>.<ext>` | unstable eigenmodes (real part; `unstable_mode_<i>_imag` holds the imaginary part of a complex mode) |

Each Newton solve starts a new `flow_properties.csv` and `output.log` in its `odir`.

`<ext>` is the model's `params['ext']`, by default `.nc` (NetCDF), the preferred format: solutions and eigenmodes open directly in ParaView and post-process quickly with `netCDF4` / `xarray`. `'.h5'` (HDF5) is the alternative.

Continuation writes each point to `odir/search-<i>/` (the files above plus `mu.txt`), a branch summary `odir/flow_properties.csv` with $\mu$, the flow properties and the search directory of every point, and the restart checkpoint `odir/continuation_state.json`.
