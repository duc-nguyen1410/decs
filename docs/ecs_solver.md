# ECS solver

This is the reference page of the solver in `decs.ecs_core`: all its options, how to call it, and the files it writes. It is for users who write their own scripts. If you are new to DECS, read [How DECS finds a solution](how_newton_works.md) first; the [Guide](guide.md) says which options to use for which problem.

`decs.ecs_core` finds exact coherent structures (ECS) of any model in `decs/physics/`: equilibria, traveling waves and periodic orbits. It uses a Newton–Krylov method. See also [Symmetries](symmetries.md), [Stability](stability.md), [Continuation](continuation.md) and [Tools](tools.md).

```python
from decs import ECSSolver, Continuation
```

## The problem being solved

We look for a state that comes back to itself, up to a shift and a symmetry. Let $F^{T}(x)$ be the flow map: the state $x$ (all model fields in one vector) after the time $T$. An ECS satisfies

$$x = G(x), \qquad G(x) = \sigma\, S(a_x, a_y, a_z)\, F^{T}(x)$$

where $S$ shifts the state by $(a_x L_x, a_y L_y, a_z L_z)$ and $\sigma$ is an optional imposed symmetry. The unknowns are

$$\xi = [x,\ (T),\ (a_x),\ (a_y),\ (a_z)]$$

The period and the shifts are included only when they are searched:

| Solution | Searched unknowns |
|---|---|
| Equilibrium (EQ) | $x$ only; $T$ is a fixed integration time |
| Traveling wave (TW) | $x$, one or more shifts $a$ |
| Periodic orbit (PO) | $x$, $T$ |
| Relative periodic orbit (RPO) | $x$, $T$, one or more shifts $a$ |

Each searched parameter adds one phase condition. A solution moved along itself in time or space is again a solution; the phase condition removes this freedom.

Each Newton step solves a linear system $J\,\delta\xi = x - G(x)$ for the correction $\delta\xi$, where $J$ is the derivative of $G(x) - x$. GMRES solves it with products $J v$ only, and each product is a finite difference of two runs of the flow. The matrix $J$ is never stored. A trust region limits the length of the correction.

## `ECSSolver(model, params)`

`model` is a flow model built with its problems (the default on construction). `params` is a dictionary of options. Those you leave out keep their default.

### Main options

Most runs need only these.

| Key | Default | Meaning |
|---|---|---|
| `odir` | `'ecs_output/'` | output directory |
| `tol` | `1e-6` | convergence: Newton residual norm $\lVert x - G(x)\rVert$ |
| `max_iter` | `20` | maximum Newton iterations |
| `krylov_dim` | `50` | maximum number of GMRES vectors (Krylov vectors) per Newton step; each one costs one run of the flow over $T$ |
| `trust_radius` | `1.0` | initial trust radius: the longest correction $\lVert\delta\xi\rVert$ allowed in the first Newton step, see [Trust region](#trust-region) |
| `stokes_precond_dt` | `None` | equilibria and traveling waves: Newton on one implicit time step of this size instead of the flow map, see [here](preconditioning.md#1-stokes-preconditioning-stokes_precond_dt) |
| `advdiff_precond` | `False` | with `stokes_precond_dt`: also invert the equation of the slowly diffusing scalars (salinity, or temperature at high $Pr$) with the flow of the state; needed for thermohaline shear, see [here](preconditioning.md#2-advectiondiffusion-preconditioning-advdiff_precond) |
| `computeStability` | `False` | run stability analysis after convergence |

`Tsearch`, `Rxsearch`, `Rysearch`, `Rzsearch`, `Tp`, `ax`, `ay` and `az` are also accepted in `params`, but `solve` sets them again from its own arguments: give them to `solve`.

### Expert options: Newton solver

The defaults are usually fine. The [Guide](guide.md) says when to change them.

**GMRES**

| Key | Default | Meaning |
|---|---|---|
| `krylov_dim_min` | `20` | smallest number of GMRES vectors before `gmres_min_error` or `gmres_rel_tol` may stop GMRES |
| `gmres_min_error` | `1e-20` | stop GMRES when the squared residual of the linear system, with the step inside the trust radius, is below this. Not used with `stokes_precond_dt` |
| `gmres_rel_tol` | `None` | stop GMRES when the relative residual of the linear system is below this, e.g. `1e-3` (`None`: not used, so GMRES normally takes all `krylov_dim` vectors; with `stokes_precond_dt`, `None` means `1e-3`) |
| `krylov_recycle` | `0` | reuse the GMRES vectors of the previous Newton steps to precondition the next one: number of pairs kept (0: off), see [here](preconditioning.md#3-krylov-subspace-recycling-krylov_recycle) |
| `stokes_krylov_dim` | `200` | maximum Krylov vectors per Newton step with `stokes_precond_dt` |

**Trust radius, time step and finite differences**

| Key | Default | Meaning |
|---|---|---|
| `trust_radius_max` | `trust_radius` | largest radius the trust region may grow back to |
| `trust_radius_min` | `1e-4` | smallest radius |
| `cfl_number` | `None` | automatic time step: `solve()` sets the model's `init_dt` from the initial guess for this CFL number, e.g. `0.3`, see [below](#automatic-time-step) (`None`: the `init_dt` given to the model) |
| `eps_x` | `None` | size $\lVert\epsilon v\rVert$ of the small change of $x$ used for $J v$. `None`: $10^{-7}\,\max(\lVert x\rVert, 1)$, near the minimum of round-off and curvature error. A number is used as it is |
| `eps_t` | `1e-6` | time step for $\partial_t x$ (period phase condition) |

**Output**

| Key | Default | Meaning |
|---|---|---|
| `save_ecs_history` | `False` | keep the iterate of every Newton step (`solution_iter_<i>`) instead of overwriting `solution` |
| `log_filename` | `'output.log'` | run log name |
| `save_log` | `True` | has no effect at present: `output.log` is always written |

### Expert options: stability analysis

They are used only with `computeStability`, or when you call `solver.stability(xi)`. [Stability](stability.md) explains the methods.

| Key | Default | Meaning |
|---|---|---|
| `stability_method` | `'arnoldi'` | `'arnoldi'` (any solution), `'two-grid'` (any solution, corrections from a coarser grid), `'evp'` (equilibria and traveling waves) or `'stokes'` (experimental, 2-D equilibria), see [Stability](stability.md) |
| `projectNeutralDrift` | `False` | Arnoldi: project neutral (shift / time) directions out of the analysis; EVP: drop the modes that are neutral shifts of the base state and return `Neigen` other modes |
| `Nsave_modes` | `5` | number of unstable modes written to disk, most unstable first (`None`: all); the eigenvalue files list all the modes computed |
| `Neigen` | `50` | Arnoldi iterations (the maximum with `arnoldi_tol`); with `'evp'`, number of eigenvalues returned |
| `arnoldi_tol` | `None` | Arnoldi: stop once the `arnoldi_nconv` leading modes have relative Ritz residual (error of the eigenvalue equation) below this (`None`: always `Neigen` iterations; with `'two-grid'`: `1e-5`) |
| `arnoldi_nconv` | `5` | Arnoldi: number of leading modes that must converge (and that `arnoldi_warm_start` keeps) |
| `stability_guess` | `None` | Arnoldi: list of state vectors close to the wanted modes, used as the start vector (`None`: random) |
| `arnoldi_warm_start` | `False` | each analysis keeps its `arnoldi_nconv` leading modes as `stability_guess` for the next one (continuation); with `'two-grid'` it also keeps the coarse-grid basis |
| `coarse_sizes` | `1/2` | with `'two-grid'` and `'stokes'`: the coarse grid, as a fraction of the points in each direction (a direction with 16 points or fewer is kept) or as a grid, e.g. `(128, 32)` for a `(384, 64)` model |
| `coarse_dt` | `None` | with `'two-grid'`: time step of the coarse grid (`None`: the CFL number of the fine grid, so about twice its `init_dt` on a grid of 1/2) |
| `coarse_krylov` | `250` | with `'two-grid'`: maximum number of Arnoldi vectors on the coarse grid |
| `evp_target` | `0.0` | with `'evp'`: the sparse eigenvalue search returns eigenvalues nearest this value (keep 0, see [Stability](stability.md#eigenvalue-problem-evp)) |

### Trust region

The linear system describes the flow only near the current state, so a long correction can make things worse. The *trust radius* is the longest correction allowed. The *hookstep* is the best correction that is not longer.

- **Within a Newton step.** If the correction does not reduce the residual by at least 1 %, the radius is halved and a shorter correction is computed. This needs no new GMRES vectors, but one more run of the flow.
- **For the next Newton step.** The solver compares the actual with the predicted reduction of the residual. After a good step that was limited by the radius (ratio above 0.75), the radius is doubled, up to `trust_radius_max`. After a poor step (ratio below 0.25) it is halved. Otherwise it is kept.

Each step is logged as `Trust region: used ..., actual/predicted reduction ..., next ...`.

### `solver.solve(x0, Tsearch=False, Rxsearch=False, Rysearch=False, Rzsearch=False, Tp=20.0, ax=0.0, ay=0.0, az=0.0, turn=None)`

- `x0`: initial state, e.g. `model.get_state()` after `model.load_state(...)`.
- `Tp`: integration time for equilibria, initial period for orbits.
- `Tsearch`: `True` to search for the period (PO, RPO).
- `Rxsearch`, `Rysearch`, `Rzsearch`: `True` to search for the shift in $x$, $y$, $z$ (TW, RPO).
- `ax`, `ay`, `az`: initial shifts as fractions of the domain length (used when the matching `R*search` is on).
- `turn`: only in round domains: search for a wave that turns about the axis. The value is the first guess, the part of a full turn made in the time `Tp` ([Domains](domains.md)).

Returns `(xi, success, residual, norm, properties)`: the final unknowns, whether `tol` was reached, the residual norm, $\lVert x\rVert$, and a dict of searched parameters plus the model's flow properties. Use `solver.unpack_xi(xi)` to get `(x, Tp, ax, ay, az)`.

### Automatic time step

The time step must be small enough for the flow to cross less than a certain fraction of a grid cell per step (the CFL number). With `cfl_number`, `solve()` chooses the model's `init_dt` before the first Newton step and then keeps it fixed:

$$\Delta t = \frac{C}{f}, \qquad f = \max_{\mathbf{x},\,t}\ \sum_i \frac{|u_i|}{\Delta x_i},$$

where $C$ is `cfl_number` and $f$ is the largest grid-crossing frequency at 20 times along the flow of the initial guess over $T_p$, with the background shear included. The step is never larger than the model's `CFL_max_dt`. This costs about one flow map. The step used is printed in `output.log` (`initial dt`).

- **Why fixed.** Newton needs the same flow map in every evaluation: a step that changes with the state (`use_CFL`) adds small jumps to $G$, which spoil the finite differences.
- **Why not an automatic $C$.** $C$ belongs to the time scheme (the values here are for the default, RK222) and varies much less between flows than the step itself. Recommended: 0.3. Measured for thermohaline shear: in 2-D (192×32) 0.4 is stable and 0.5 is not; in 3-D (128×16×48) 0.4 is not stable, and at 0.3 the leading eigenvalues of the flow map are those at 0.25.
- **Accuracy.** An equilibrium does not depend on the step. A traveling wave or an orbit does: the flow map of three salt-finger solutions changed by 1e-4 to 4e-4 (relative) at $C = 0.5$ and by about four times less at 0.25. Use a smaller $C$ for final values.
- The step comes from the initial guess. If the solution is much stronger than the guess (e.g. a base state plus a small eigenmode), give `init_dt` yourself.

`model.cfl_timestep(x0, Tp, safety)` gives the same step without a solver.

### Faster solves

The [guide](guide.md) says which options to use for which problem; [Preconditioning](preconditioning.md) explains the methods.

## Multiple shooting

On an unstable orbit small errors grow during the run over the period. If the period is long, they grow so much that Newton has difficulty. Multiple shooting cuts the period into $m$ segments, each with its own initial state, and asks that each segment ends where the next one starts.

`MultiShootECSSolver(model, params)` (`decs/ecs_core/multishoot.py`) does this for periodic orbits and relative periodic orbits. The number of segments $m$ is the option `'n_segments'` (default 2), and each segment has the time $\tau = T_p/m$:

$$\xi = [x_1, \dots, x_m, T_p, a_x, \dots],\qquad
r_i = x_{i+1} - F^{\tau}(x_i)\ (i < m),\qquad r_m = x_1 - \sigma S(a) F^{\tau}(x_m),$$

with the phase conditions of `ECSSolver` on $x_1$. It is a drop-in replacement: same `solve` arguments, same options, same output; $x_1$ is the saved solution and the stability is that of the full period. The initial segments are obtained by integrating `x0`.

```python
from decs import MultiShootECSSolver
solver = MultiShootECSSolver(model, {'n_segments': 4, 'tol': 1e-9, 'trust_radius': 20.0, 'odir': 'po_ms/'})
xi, success, residual, norm, properties = solver.solve(x0=x0, Tsearch=True, Tp=Tp)
```

- **Cost.** One Jacobian-vector product integrates each segment once, one period in total, as in single shooting; in serial an iteration costs the same. The unknowns and the Krylov basis are $m$ times larger (`krylov_dim` vectors of $m N$ numbers).
- **When it helps.** Perturbations grow over $\tau$ instead of $T_p$, so long or strongly unstable orbits are better conditioned: fewer GMRES vectors and a larger basin of convergence, e.g. from rough recurrences of a turbulent run. For short, mildly unstable orbits single shooting is as good.
- **Residual and trust region.** The residual norm adds the mismatches of all $m$ segments, and `trust_radius` applies to the whole step $(dx_1, \dots, dx_m)$.
- **Limitations.** Segments are integrated one after another (no parallelism over segments yet). Do not combine it with `stokes_precond_dt`: the single step would replace only the last segment. With `Continuation`, predicted points are re-split by integrating $x_1$.

With `n_segments=1` the solver is `ECSSolver` exactly (tested bit for bit on the regression cases).

## Output files

A Newton solve writes these files in `odir`:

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

`<ext>` is the model's `params['ext']`: `'.nc'` (default) or `'.h5'`.

Continuation writes each point to `odir/search-<i>/` (the files above plus `mu.txt`), a branch summary `odir/flow_properties.csv` with $\mu$, the flow properties and the search directory of every point, and the restart checkpoint `odir/continuation_state.json`.

### The two file formats

| | `.nc` (NetCDF) | `.h5` (HDF5) |
|---|---|---|
| Good for | a quick look at 2-D and 3-D structures: ParaView opens the file directly | work with other Dedalus tools: HDF5 is the format of Dedalus and well known to its users |
| Read in Python with | `netCDF4`, `xarray` | `h5py` |
| Order of the axes | `[z, y, x]` | `[x, y, z]` |
| Used for | states and eigenmodes, if `ext` is `'.nc'` | states and eigenmodes, if `ext` is `'.h5'`; `snapshots/`, `flowproperties/` and `meanprofiles/` always |

The authors use `.nc` for their own work, so it is the default. Both types hold the same numbers, and `model.load_state` reads both: it takes the type from `ext`.

The time histories are always HDF5, because Dedalus writes them while the flow runs. [Export an orbit](finding_po_rpo.md#export-an-orbit) shows how to turn them into `.nc` files.

**In ParaView**, choose the general NetCDF reader if it asks (`NetCDFReader` in Python scripts), not the one for CAM: that one is for climate data and shows nothing.
