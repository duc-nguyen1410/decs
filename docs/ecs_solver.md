# ECS solver

`ecs_core` finds exact coherent structures (ECS) of any model in `physics/` with a Newton–Krylov method, analyses their linear stability, and continues them in a parameter.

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
| `krylov_reuse` | `0` | reuse the GMRES vectors of the previous Newton steps to precondition the next one: number of pairs kept (0: off), see [here](preconditioning.md#2-reusing-gmres-vectors-krylov_reuse) |
| `cfl_number` | `None` | automatic time step: `solve()` sets the model's `init_dt` from the initial guess for this CFL number, e.g. `0.3`, see [below](#automatic-time-step) (`None`: the `init_dt` given to the model) |
| `steady_dt` | `None` | equilibria and traveling waves: Newton on one implicit time step of this size instead of the flow map, see [here](preconditioning.md#1-one-implicit-step-steady_dt) |
| `steady_krylov_dim` | `200` | maximum Krylov vectors per Newton step with `steady_dt` |
| `salt_solve` | `False` | with `steady_dt`: also invert the equation of the slowly diffusing scalars (salinity, or temperature at high $Pr$) with the flow of the state; needed for thermohaline shear, see [here](preconditioning.md#slowly-diffusing-salinity-salt_solve) |
| `trust_radius` | `1.0` | initial trust radius of the hookstep |
| `trust_radius_max` | `trust_radius` | largest radius the trust region may grow back to |
| `trust_radius_min` | `1e-4` | smallest radius |
| `eps_x` | `None` | finite-difference step $\lVert\epsilon v\rVert$ for $J v$; `None`: $10^{-7}\,\lVert x\rVert$, near the minimum of round-off and curvature error. A number is used as it is |
| `eps_t` | `1e-6` | time step for $\partial_t x$ (period phase condition) |
| `computeStability` | `False` | run stability analysis after convergence |
| `stability_method` | `'arnoldi'` | `'arnoldi'` (any solution), `'coarse'` (any solution, corrections from a coarser grid) `'evp'` (equilibria and traveling waves) or `'steady'` (experimental, 2-D equilibria), see below |
| `Neigen` | `50` | Arnoldi iterations (the maximum with `arnoldi_tol`); with `'evp'`, number of eigenvalues returned |
| `arnoldi_tol` | `None` | Arnoldi: stop once the `arnoldi_nconv` leading modes have relative Ritz residual below this (`None`: always `Neigen` iterations) |
| `arnoldi_nconv` | `5` | Arnoldi: number of leading modes that must converge (and that `arnoldi_warm_start` keeps) |
| `stability_guess` | `None` | Arnoldi: list of state vectors close to the wanted modes, used as the start vector (`None`: random) |
| `arnoldi_warm_start` | `False` | each analysis keeps its `arnoldi_nconv` leading modes as `stability_guess` for the next one (continuation); with `'coarse'` it also keeps the coarse-grid basis |
| `Nsave_modes` | `5` | number of unstable modes written to disk, most unstable first (`None`: all); the eigenvalue files list all the modes computed |
| `coarse_sizes` | `1/2` | with `'coarse'` and `'steady'`: the coarse grid, as a fraction of the points in each direction (a direction with 16 points or fewer is kept) or as a grid, e.g. `(128, 32)` for a `(384, 64)` model |
| `coarse_dt` | `None` | with `'coarse'`: time step of the coarse grid (`None`: the CFL number of the fine grid, so about twice its `init_dt` on a grid of 1/2) |
| `coarse_krylov` | `250` | with `'coarse'`: maximum number of Arnoldi vectors on the coarse grid |
| `evp_target` | `0.0` | with `'evp'`: the sparse eigenvalue search returns eigenvalues nearest this value (keep 0, see below) |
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

[Faster Newton and stability solves](preconditioning.md) explains the options that reduce the number or the cost of the flow maps: one implicit step for equilibria and traveling waves (`steady_dt`, with `salt_solve` for slowly diffusing salinity), reuse of GMRES vectors between Newton steps (`krylov_reuse`), and coarse-grid stability (`stability_method='coarse'`).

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

## Imposed symmetries

Restricting the search to a symmetry subspace removes neutral directions and usually speeds up convergence. Set `solver.sigma` before calling `solve`:

```python
solver.sigma.load_from_file('examples/symmetry_pixz.sym')
# or: from physics import Symmetry; solver.sigma = Symmetry(sx=-1, sz=-1)
```

A `.sym` file holds one line `s sx sy sz ax ay az [rz]` for $u(x,y,z) \to s\,u(s_x x + a_x,\ s_y y + a_y,\ s_z z + a_z)$, with an optional 8th value `rz` (default 0) for rotations about $z$ (below):

| File | Line | Symmetry |
|---|---|---|
| [symmetry_pix.sym](../examples/symmetry_pix.sym) | `1 -1 1 1 0 0 0` | reflection $x \to -x$ |
| [symmetry_pixz.sym](../examples/symmetry_pixz.sym) | `1 -1 1 -1 0 0 0` | reflections $x \to -x$ and $z \to -z$ |
| [symmetry_screw.sym](../examples/symmetry_screw.sym) | `1 1 1 1 0 0 0.25 1` | screw: rotation by $90^\circ$ about $z$, then shift by $L_z/4$ (3-D) |

Reflections flip the sign of the matching velocity component; a $z$-reflection also flips the sign of scalar fields. Scalars named in `model.pseudoscalars` (the electric potential `Phi` of 3-D magnetoconvection) behave like the vertical vorticity instead: they flip under an $x$- or $y$-reflection and not under a $z$-reflection. The global parity `s` is stored but not currently applied.

### Several symmetries at once

To impose several commuting symmetries $\sigma_1, \dots, \sigma_m$ together, put a `SymmetryGroup` in `solver.sigma`. The solver then uses

$$G(x) = P\,S(a)\,F^{T_p}(x), \qquad P = P_1 \cdots P_m, \qquad P_i = \frac{1}{n_i}\sum_{k=0}^{n_i-1} \sigma_i^k \quad (\sigma_i^{n_i} = 1),$$

the projection onto the states invariant under every $\sigma_i$ ($P_i = (1+\sigma_i)/2$ for an involution; for two, $P = (1 + \sigma_1 + \sigma_2 + \sigma_1\sigma_2)/4$). Applying the product $\sigma_1\sigma_2$ alone would not do this: it only imposes the single symmetry $\sigma_1\sigma_2$. Directions that break any $\sigma_i$ are mapped to zero by $DG$, so Newton cannot move along them. The orders $n_i$ come from the shifts and reflections (exact rational arithmetic, override with `group.add(sigma, order=n)`), and generators that do not commute are rejected. A plain `Symmetry` keeps the map $G = \sigma S F^{T_p}$, as before.

Imposing every symmetry the solution has, not only one, saves GMRES vectors with `steady_dt`: see [impose every symmetry](preconditioning.md#first-impose-every-symmetry-of-the-solution).

```python
from physics import Symmetry, SymmetryGroup
solver.sigma = SymmetryGroup().load_from_file('examples/symmetry_pixz_shiftreflect.sym')
# or several one-line files:  SymmetryGroup().load_from_file('symmetry_pixz.sym', 'symmetry_piz_taux0.5_tauz0.5.sym')
# or directly:                solver.sigma = [Symmetry(sx=-1, sz=-1), Symmetry(sz=-1, ax=0.5, az=0.5)]
```

A multi-symmetry `.sym` file has one symmetry per line; as in Channelflow's symmetry lists, an optional first line `% N` gives their number (lines starting with `%` or `#` are skipped). [symmetry_pixz_shiftreflect.sym](../examples/symmetry_pixz_shiftreflect.sym):

```
% 2
1 -1 1 -1 0 0 0
1 1 1 -1 0.5 0 0.5
```

imposes $(x, z) 	o (-x, -z)$ and the shift-reflect $(x, z) 	o (x + L_x/2,\ 1/2 - z)$ together. `Symmetry.load_from_file` refuses a file with several symmetries. The run log lists every generator (`symmetry group: [...] [...]`). Continuation and `MultiShootECSSolver` use the same map. The stability analysis removes all of them (below).

### Rotations about $z$ and helical (screw) states

In 3-D, `Symmetry(rz=q)` rotates the state by $q \times 90^\circ$ about the $z$-axis through the origin (counter-clockwise seen from $+z$), turning the horizontal velocity with it:

$$[R\,q](x, y, z) = Q\,q\big(Q^{-1}(x, y),\ z\big), \qquad Q(x, y) = (-y, x), \qquad (u, v) \to (-v, u).$$

It needs a square box, $L_x = L_y$ and $N_x = N_y$: the rotation then maps grid points to grid points and is an exact permutation of the grid values ([rotation.py](../physics/rotation.py)). A `Symmetry` is applied as shift $\circ$ rotation $\circ$ reflections. $R^2$ equals `Symmetry(sx=-1, sy=-1)`, and the equations of `SaltFinger` are invariant under $R$ (gravity is along $z$). Other rotations are not symmetries of the box (continuous rotations need a cylinder) or of the equations (rotations about horizontal axes, other than the half-turns given by two reflections).

The **screw symmetry** $\sigma_h = T_z(h L_z/4) \circ R$, $h = \pm 1$, is `Symmetry(rz=1, az=0.25*h)` (`screw_symmetry(h)` in [helical.py](../tools/helical.py)), of order 4. With $Z = U + iV$ the horizontally averaged flow, a state with $\sigma_h x = x$ has only the vertical modes $m = -h, 3h, -5h, \dots$ of $Z$: no net mean flow and no planar shear, but a helix whose direction turns with height, $U(z) \propto (\cos 2\pi z/L_z,\ -h \sin 2\pi z/L_z)$. $\sigma_h$ and $\sigma_h^{-1}$ (`rz=3, az=-0.25*h`) give the same subspace; $h = \pm 1$ are mirror images of each other.

| Function | Purpose |
|---|---|
| `model.symmetrize(x, sigma, n)` | projection $\frac1n\sum_k \sigma^k x$ onto the $\sigma$-invariant states ($\sigma^n = 1$) |
| `helical_guess(model_2d, model_3d, sigma, scale)` | 2-D state (e.g. TM1) extended uniformly in $y$ (`change_grid`), then projected; the projection halves the shear, `scale` restores it |
| `helical_diagnostics(model, x, sigma)` | mean-flow rms, `planar_fraction` (1 planar, 0 circular), `winding_number` (energy-weighted turns of the mean flow over $L_z$: $-h$ for the screw helix, 0 for planar shear), mean-flow and total helicity $\langle \boldsymbol{u}\cdot\nabla\times\boldsymbol{u}\rangle$, and $\lVert\sigma x - x\rVert/\lVert x\rVert$ |

With $\sigma_h$ imposed, $x$- and $y$-shifts are not neutral (they move the rotation axis) but the $z$-shift is, so search it (`Rzsearch=True`). For a screw-symmetric state a drift in $z$ is the same as a rotation of the pattern: a solution with $a_z \neq 0$ is a rotating wave, turning at $2\pi a_z/T_p$. [find_helical.py](../examples/find_helical.py) builds the guess from TM1 or from a 3-D state, solves, and writes `helical_diagnostics.txt`. `find_symmetries` does not test rotations yet; check a state with `helical_diagnostics(model, x, screw_symmetry(h))`.

### Finding the symmetry of a solution

`find_symmetries(model, x)` ([symmetry_search.py](../tools/symmetry_search.py)) tests every combination of reflections and, for each, finds the shift $a$ minimising $\|S(a) R x - x\| / \|x\|$ (FFT cross-correlation on the grid, then Newton refinement). Pure translations are tested for half-domain shifts only. It returns all candidates sorted by distance, each with a `Symmetry` in the convention of `solver.sigma` and a `center` shift: moving the state by `center` (`model.apply_symmetry(x, Symmetry(**center))`) removes the shift along the reflected directions, so standard `.sym` files such as `symmetry_pixz.sym` apply. [find_symmetry.py](../examples/find_symmetry.py) prints the table, writes the best symmetry to `<state>_best.sym` and optionally saves the centered state. For example, TM1 gives $x \to -x$ and the shift $(L_x/2, L_z/2)$ (distances $\sim 10^{-13}$); WF, PO3 and RPO2 give $(x, z) \to (-x, -z)$ about some point. Only symmetries of the single state $x$ are found: a periodic orbit whose symmetry maps $x(t)$ to $x(t + T_p/2)$ needs $x$ compared with a later state instead.

## Stability analysis

With `computeStability=True`, a converged solution is analysed automatically (or call `solver.stability(xi)` yourself). If the residual over $T_p$ is not below `1e-6`, the analysis is skipped with a warning in the log; `solver.stability(xi, residual_tol=1e-5)` raises this limit, and a traveling wave accepted by the one-step method is always analysed. The imposed symmetry (every generator of a `SymmetryGroup`) is not applied to perturbations, so symmetry-breaking modes are reported too. Three methods are available (`stability_method`); both write growth rates $\lambda$ and multipliers $\mu = e^{\lambda T}$ sorted from most unstable, plus the unstable modes.

### Arnoldi (`'arnoldi'`, default)

Arnoldi iteration on the linearised flow map gives the Floquet multipliers $\mu$ and growth rates $\lambda = \ln(\mu)/T$. It works for every solution type (it is the only option for periodic and relative periodic orbits), is matrix-free and runs in parallel. It only resolves the leading multipliers well. When many modes decay very slowly (e.g. salinity with small $\tau/Pe$), their multipliers cluster near 1 and `Neigen` Arnoldi vectors may not resolve them: check `residual.mtx`, or cross-check with the EVP.

**Progress file.** After every Arnoldi iteration, rank 0 adds a row to `stability/arnoldi_history.csv`: the step, then for each of the `arnoldi_nconv` leading modes its growth rate (`lambda_real_i`, `lambda_imag_i`) and relative Ritz residual (`residual_i`). It can be read during a long run to follow convergence, and keeps the latest estimates if the job is stopped before the final `.mtx` files are written. It is not enough to restart Arnoldi, which would also need the basis.

**Fewer Arnoldi iterations.** With `arnoldi_tol` (e.g. `1e-6`), Arnoldi checks after each iteration the Ritz residuals $|h_{k+1,k}\,y_k|/|\mu|$ of the `arnoldi_nconv` leading modes and stops once they are all below the tolerance, so `Neigen` is only the maximum. The finite-difference Jacobian limits the residual to roughly `eps_x`, so a tolerance much below about `1e-8` is never reached. A start vector close to the wanted modes saves more iterations: give the modes in `stability_guess`, or set `arnoldi_warm_start=True` in a continuation so that each point starts from the modes of the previous one. The saving depends on how accurate the guess is. Arnoldi still has to reduce the remaining error to `arnoldi_tol`, so a guess accurate to $10^{-4}$ with a tolerance of $10^{-8}$ saves roughly half the iterations, and a guess accurate to only $10^{-2}$ saves much less. A small random part ($10^{-4}$) is added to the guess so that modes missing from it can still appear. Keep `arnoldi_nconv` above the number of unstable modes, so that weakly stable modes that may become unstable are in the guess. Modes from a coarser grid can be used after interpolation:

```python
from tools import change_grid
coarse = SaltFinger(params, sizes=(32, 16, 32), bounds=bounds, build=False)
fine = SaltFinger(params, sizes=model.sizes, bounds=bounds, build=False)  # change_grid writes into it
guess = []
for i in range(3):                        # unstable_mode_<i> of a coarse stability analysis
    coarse.load_state(f'coarse/stability/unstable_mode_{i}')
    guess.append(change_grid(coarse, fine))
nsolver.stability_guess = guess
```

**Memory under MPI.** The Krylov bases of GMRES (`krylov_dim + 1` vectors) and Arnoldi (`Neigen + 1` vectors) are stored on rank 0 only, which also does the orthogonalisation, the hookstep and the small eigenvalue problem. For each Jacobian- or DG-vector product, rank 0 broadcasts the vector, every rank runs the time stepper on it, and the result comes back. Decisions that change the control flow (GMRES stopping, trust-region shrinking, a closed Krylov subspace) are taken on rank 0 and broadcast. The Arnoldi start vector is drawn on rank 0 (`np.random.seed` reproduces it) and broadcast, so every rank perturbs with the same vector. Only the Ritz vectors of the saved modes (`Nsave_modes`) are formed. The basis therefore costs $8 N (k+1)$ bytes on rank 0 and nothing on the other ranks, whatever their number; $N$ is the length of the state vector (e.g. $N = 5 \cdot 128 \cdot 64 \cdot 48 \approx 2\times10^6$ gives 1.6 GB for `Neigen = 100`). Newton and continuation still keep a few full state vectors (the current iterate, residual and map, the branch history) on every rank.

### Coarse-grid preconditioner (`'coarse'`)

The method is explained in detail in [Faster Newton and stability solves](preconditioning.md#3-coarse-grid-stability-stability_methodcoarse); in short:

For slow modes whose multipliers cluster near 1, where Arnoldi needs many fine-grid flow maps. The modes are first computed on a coarser grid of the same model, moved to the fine grid, and then corrected there (Davidson iteration): each iteration takes one fine flow map (two for a complex mode) to measure the residual $\mathcal{D}G\,u-\mu u$ and solves for the correction on the coarse grid, because small scales mostly decay within one flow map.

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'stability_method': 'coarse', 'coarse_sizes': 1/2,
                           'Neigen': 40, 'arnoldi_tol': 1e-5, 'arnoldi_nconv': 3})
```

- **Applies to** every model and solution type: it uses only the return map (flow, shift and period).
- **Options.** `Neigen` is the maximum number of fine-grid vectors (rank 0 stores two per vector: the vector and its image), `arnoldi_nconv` the number of leading modes that must converge and `arnoldi_tol` their relative residual (`None`: `1e-5`). Progress is in `stability/coarse_history.csv`; a warning is logged if the modes have not converged.
- **The coarse grid affects the cost, not the rates:** residuals are those of the fine grid. A mode that the coarse grid does not resolve at all can be missed, so cross-check important points with `'arnoldi'`.
- **Not always faster.** If the leading modes are well separated, or the fine grid is already small, plain Arnoldi is faster.
- Only the `arnoldi_nconv` leading modes are converged; check `residual.mtx` before using the others.

### Single implicit steps (`'steady'`, experimental)

For 2-D equilibria on one process. The leading modes of a coarse grid, steady or oscillating, are refined on the full grid with single implicit steps instead of flow maps; one or two flow maps per mode check the result. **Not recommended in general:** a mode that the coarse grid misses is not found, and 3-D cases converge too slowly (they are refused). Confirm important points with `'arnoldi'` or `'coarse'`. See [Faster Newton and stability solves](preconditioning.md#4-stability-from-single-implicit-steps-stability_methodsteady-experimental).

### Eigenvalue problem (`'evp'`)

> **Use the EVP on low-resolution grids only (up to about 48², 64² at most), for testing and for cross-checking Arnoldi.** For a base state that varies in $x$, its memory grows like $(N_x N_z)^2$: at production resolutions (e.g. 128², about 100 GB) it fails with a `MemoryError`. `ECSSolver` detects this beforehand and falls back to Arnoldi; a direct `model.solve_evp` call raises `EVPTooLargeError`. To check a high-resolution solution, interpolate it to 32²–48², reconverge it there, and compare the EVP with Arnoldi at that grid (see the table below).

For an equilibrium, or a traveling wave in its co-moving frame, the growth rates are the eigenvalues of the linearised equations,

$$\sigma\, \mathcal{M} q + \mathcal{L}(x_{eq})\, q = 0, \qquad q \propto e^{\sigma t},$$

solved directly with a Dedalus eigenvalue problem. There is no time-stepping or finite-difference error, and shift-invert can find eigenvalues anywhere in the spectrum. For a traveling wave the frame velocity is $c = a L / T$ for each searched shift $a$. Available for `SaltFinger` and `ThermohalineShear` (any of their options). The same solver is available directly:

```python
growth_rates, modes = model.solve_evp(x_eq, N=10, target=6.0)        # equilibrium
growth_rates, modes = model.solve_evp(x_tw, N=10, frame_velocity=(cx, 0.0))   # traveling wave
```

How the EVP is solved depends on the base state:

| Base state | EVP | MPI | Cost |
|---|---|---|---|
| independent of $x$ (rest state, laminar shear) | one small EVP per horizontal wavenumber, solved densely (all eigenvalues) | yes, wavenumbers are spread over the processes | cheap |
| varies in $x$ (most ECS) | one coupled EVP for all modes | works in an MPI run, but **rank 0 does all the work**: Dedalus cannot couple directions that are split across processes, so rank 0 solves it on a single-process copy of the model and broadcasts the result while the other ranks wait | large: dense up to `dense_limit` (2000) unknowns, otherwise a sparse search for the `N` eigenvalues nearest `evp_target` |

For a coupled EVP, the sparse search finds the `N` (`Neigen`) eigenvalues **nearest `evp_target`** and returns them sorted by growth rate. Keep the default `evp_target = 0`. The leading modes of an ECS lie close to 0 relative to the bulk of the spectrum, which extends to large negative growth rates. With `Neigen = 60` at 32², the 60 eigenvalues nearest 0 reach down to $\mathrm{Re}\,\lambda \approx -48$ and contain all the leading modes that Arnoldi finds. A target far from the cluster converges much more slowly: with 60 modes at 32², `evp_target = 0` took 39 s, while 0.5 and 6 did not finish within 300 s.

**Neutral modes.** An ECS that is periodic in $x$ (and $z$) has neutral shift modes $\partial_x \mathbf{x}_{eq}$, $\partial_z \mathbf{x}_{eq}$ with $\lambda \approx 0$. With `projectNeutralDrift=True`, each EVP mode is compared with these directions: a mode is dropped (and logged) if more than 90 % of its norm lies in their span, and a few extra modes are searched so that `Neigen` modes are still returned. Directly: `model.solve_evp(x_eq, N, exclude=[...], exclude_overlap=0.9)`.

**Memory.** The base state couples almost every mode, so the factorized matrix of a coupled EVP is nearly dense. With $n \approx 5 N_x N_z$ unknowns in 2-D, it takes about $16 n^2$ bytes:

| Grid | unknowns $n$ | peak memory | time (`Neigen = 60`) |
|---|---|---|---|
| 32² | 5 125 | 0.7 GB (measured) | 64 s |
| 48² | 11 525 | 2.2 GB (measured) | 266 s |
| 64² | ~20 500 | ~7 GB (estimate) | ~15 min |
| 128² | ~82 000 | ~100 GB (estimate) | infeasible |

Before building anything, `solve_evp` estimates this and raises `EVPTooLargeError` if it exceeds `max_memory` (default: 80 % of the memory available). Inside `ECSSolver`, `stability_method='evp'` then logs a warning and falls back to Arnoldi, so a long Newton run still gets its stability results.

A parallel Newton run can therefore keep `stability_method='evp'`. The extra processes don't speed up the coupled EVP, though, and rank 0 also holds an extra copy of the model and the EVP matrices. For large problems you may prefer a separate single-process job on the saved solution (`model.load_state(...)`, then `model.solve_evp(model.get_state(), ...)`).

The EVP evaluates the nonlinear terms as exact spectral products with the base state, while the IVP (and so Newton and Arnoldi) uses dealiased products on the grid. A converged ECS is therefore exactly steady for the IVP but only approximately for the EVP, and the two methods agree to the spatial resolution error. Example, `SaltFinger` WF equilibrium ($Ra=10^5$, $L_x=0.6$):

| Grid | EVP leading $\lambda$ | Arnoldi leading $\lambda$ | EVP shift (neutral) mode | coupled EVP time |
|---|---|---|---|---|
| 32² | 5.38919 | 5.38891 | 0.0034 | 25 s |
| 48² | 5.38855 | 5.38853 | 0.00006 | 191 s |

A shift mode noticeably away from 0 indicates an under-resolved base state. The coupled EVP is practical up to roughly 48²–64² in 2-D; at higher resolution use Arnoldi, and the EVP on the base state interpolated to 48² as a cross-check.

### New branches from unstable modes

An unstable mode $v$ of a converged solution $x$ points to the solutions created where its eigenvalue crossed zero: steady bifurcations (real $\lambda$) give new equilibria (traveling waves for a traveling-wave base), Hopf bifurcations ($\lambda = \mu \pm i\omega$) periodic orbits with $T_p \approx 2\pi/\omega$ (relative periodic orbits). [branches.py](../tools/branches.py) builds the guesses and runs Newton from them, for any model:

```python
from tools import load_unstable_modes, branch_guesses, unstable_manifold_guesses, search_branches
modes = load_unstable_modes(model, 'EQ/stability')                   # [(lambda, v)], v complex
guesses = branch_guesses(model, x, modes, eps=(1e-2, 1e-1), n_phases=4, odir='branches/')
guesses += unstable_manifold_guesses(model, x, modes, eps=1e-3, T=1.0)  # optional, see below
results = search_branches(solver, x, guesses, odir='branches/')        # branches/branches.csv
```

- **Guesses** are $x + \varepsilon\lVert x\rVert\, w/\lVert w\rVert$ with $w = \mathrm{Re}(v e^{i\phi})$: both signs for a real mode, `n_phases` phases for a complex one. Each guess records its `kind` (`eq`, `tw`, `po`, `rpo`), `Tp` and the symmetries of $x$ the perturbation keeps and breaks (`keeps`, `breaks`, from `find_symmetries`). Imposing a kept symmetry in Newton (`solver.sigma`) removes neutral directions; a broken reflection allows a drift along the reflected direction: search the shift as well, e.g. `solve_kwargs={'eq': dict(Tp=0.2, Rxsearch=True)}`.
- **Near the bifurcation** (small $\lambda$) the new branch is close to $x$ and Newton from these guesses reaches it. Far from it, follow the unstable manifold instead: `unstable_manifold_guesses` integrates $x + \varepsilon w$ for a time `T` and returns the slowest states of each trajectory, after it has left $x$ (a drift there makes it a `tw` guess with that drift as the starting shift).
- **`search_branches`** runs `solver.solve` from every guess in `odir/guess_<k>/` (solve arguments by kind, overridable with `solve_kwargs`) and labels each converged result `original` (within `new_tol` of $x$ up to shifts and reflections, `symmetry_distance`), `new`, or `same as <k>`.
- **Complex modes need both parts.** The stability analysis saves the imaginary part of a complex mode as `unstable_mode_<i>_imag`; runs from before that only have the real part, so their phases reduce to $\pm\mathrm{Re}\,v$. The older `eigen_unstable.h5` files (complex, on the dealiased grid) are read too.
- **Modes from `projectNeutralDrift=True` lack their shift component**: Arnoldi then works with the translation directions $\partial_x x, \partial_z x$ projected out, so a saved mode is the true eigenvector minus its (non-growing) shift part. Checked on WF at 48²: $x + \varepsilon w$ evolves as $\mathrm{Re}(v e^{\lambda t})$ plus a constant shift to $10^{-5}$ (steady mode) and $4\times10^{-3}$ (Hopf mode), but without the shift directions the Hopf mode leaves 96 % of the deviation unexplained. For guesses this is harmless (the missing part only shifts the guess); a large shift part, as in WF's Hopf mode (z), means the bifurcating solution may drift in that direction.

Example: [find_branches.py](../examples/find_branches.py) on WF (one steady mode, $\lambda = 5.39$, which breaks WF's point reflection; one Hopf pair, $\lambda = 0.82 \pm 9.87i$, $T_p \approx 0.64$).

## Parameter continuation

```python
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
model.load_state('solution')     # converged starting solution
cont.run_continuation(mu_start=0.6, dmu=0.005, n_steps=500, mu_target=0.3)
```

`run_continuation(mu_start, dmu, n_steps=50, mu_target=None)` first solves at `mu_start`, `mu_start + dmu` and `mu_start + 2*dmu`. It then predicts each next point from the branch history, adjusts the step until the residual of the prediction is acceptable, corrects it with `solve`, and stops after `n_steps` points or once $\mu$ crosses `mu_target`.

| Key | Default | Meaning |
|---|---|---|
| `mu_name` | `'Lx'` | continued parameter: a model parameter (e.g. `'Ra'`) or `'Lx'`, `'Ly'`, `'Lz'`, `'Aspect'` |
| `continuation_type` | `'arclength'` | `'arclength'` or `'natural'` |
| `predictor` | `'tangent'` | arclength predictor: `'tangent'` (secant) or `'quadratic'` (last 3 points) |
| `odir` | `'./'` | output directory |
| `Tsearch`, `Rxsearch`, `Rysearch`, `Rzsearch` | `False` | solution type, as in `solve` |
| `Tp`, `ax`, `ay`, `az` | `1.0`, `0`, `0`, `0` | initial period / shifts |
| `mu_ref` | `1` | scale of $\mu$ in the arclength metric |
| `ds_min`, `ds_max` | `1e-4`, `0.01` | step-size bounds (dimensionless arclength) |
| `guess_error_min`, `guess_error_max` | `0.1`, `10` | accepted residual range of a predicted point |
| `Ndsadjust` | `5` | maximum step adjustments per point |

The arclength metric is $ds^2 = (\lVert\Delta x\rVert/\lVert x\rVert)^2 + (\Delta\mu/\max(|\mu|, |\mu_{ref}|))^2$. In natural continuation the step in $\mu$ is $ds \cdot \max(|\mu|, |\mu_{ref}|)$. A physical parameter can only be continued if the model stores it as a Dedalus field named `<name>_param` (e.g. `Ra_param`); geometry parameters rebuild the domain.

### Restarting a continuation

A stopped or crashed continuation can be resumed from its output directory. Create the model, solver and `Continuation` exactly as in the original run (same `odir`, `mu_name` and searched parameters), then call `restart_continuation` instead of `run_continuation`:

```python
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
cont.restart_continuation(n_steps=200, mu_target=0.3)   # up to 200 more points
```

`restart_continuation(n_steps=50, mu_target=None)` reloads the converged states of the last three points from their `search-<i>/solution` files and continues numbering at the next `search-<i>`. Here `n_steps` counts new points only.

After every accepted point the continuation writes `odir/continuation_state.json` (step size, branch history and folders). With this file the restart continues exactly as an uninterrupted run would. Runs made before this file existed are restarted from `odir/flow_properties.csv` instead, with the step size estimated from the last step, so they continue along the same branch with slightly different step sizes. At least three converged points are needed.

## Edge tracking

`EdgeTracker(model, params)` (`tools/edge.py`) follows the edge of chaos, the boundary between the basins of attraction of the laminar state and of turbulence, by repeated bisection (Skufca, Yorke & Eckhardt 2006). States are classified by the cross-flow energy $E_{cf} = \tfrac12\langle w^2\rangle$ (`model.cross_flow_energy(x)`): a state is integrated until $E_{cf} < E_{lo}$ (laminar) or $E_{cf} > E_{hi}$ (turbulent).

```python
from tools import EdgeTracker
tracker = EdgeTracker(model, {'E_lo': 1e-8, 'E_hi': 1e-3, 'T_max': 50.0, 'dt_check': 1.0,
                              'delta_max': 1e-2, 'bisect_tol': 1e-6, 'odir': 'edge/'})
x_edge = tracker.track(x_lam, x_turb, T_track=200.0)
```

1. **Bisect** on the segment $x_a + \lambda(x_b - x_a)$ from a laminar state $x_a$ to a turbulent state $x_b$ until the bracket states are closer than `bisect_tol` (L2 norm `model.l2norm`).
2. **Follow** both bracket states, checking every `dt_check`, until they are further apart than `delta_max` or one leaves $E_{lo} < E_{cf} < E_{hi}$.
3. **Refine**: bisect again between the pair from the last check before that; repeat until time `T_track`.

| Key | Default | Meaning |
|---|---|---|
| `E_lo`, `E_hi` | required | $E_{cf}$ thresholds of the laminar / turbulent classification; the edge must lie between them |
| `T_max` | required | longest integration to classify one state; still undecided states are classified by $E_{cf}$ against $\sqrt{E_{lo}E_{hi}}$, with a warning |
| `dt_check` | required | time between separation checks while following the edge |
| `delta_max` | required | separation (L2 norm) that triggers a new bisection |
| `bisect_tol` | required | bracket width (L2 norm) at which a bisection stops, below `delta_max` |
| `bisect_in` | `'l2'` | bisection midpoint in the L2 norm of the perturbation $x - x_a$ (`'l2'`) or in its cross-flow energy (`'ecf'`) |
| `check_every` | `10` | classify every this many time steps |
| `odir` | `'./edge/'` | output directory |

Output in `odir`: `edge_history.csv` (`t, Ecf, L2norm` of the edge trajectory) and `edge_state` (latest edge state). A converged edge trajectory is a good initial guess for an edge state with `ECSSolver` (an equilibrium, traveling wave or periodic orbit with one unstable direction).

## Poincaré sections and recurrence search

`PoincareSection(model, observable, level, direction)` (`tools/poincare.py`) records where a trajectory crosses $g(x) = $ `level`, with $g$ an observable of the current model state, counted only when $g$ increases (`direction=+1`), decreases (`-1`) or both (`0`). Each crossing is detected between two time steps and refined by regula falsi: integrate from the last state before the crossing until $g$ equals `level` to a relative `tol`. `recurrence_search` then compares the crossings pairwise to find near-returns, which give initial guesses for `ECSSolver`.

```python
from tools import PoincareSection, recurrence_search
section = PoincareSection(model, lambda m: m.cross_flow_energy(), level=E_mean, direction=1)
crossings = section.run(x0, T=50.0, odir='section/')      # [{'t', 'x', 'g'}, ...]
best = recurrence_search(model, [c['x'] for c in crossings], [c['t'] for c in crossings],
                         shift_axes=('x',), T_max=5.0)       # RPO drifting in x
r = best[0]
solver.solve(x0=crossings[r['i']]['x'], Tsearch=True, Rxsearch=True, Tp=r['Tp'], ax=r['ax'])
```

| Argument | Default | Meaning |
|---|---|---|
| `observable` | required | `function(model) -> float` of the **current** state. It runs between time steps, so it must not change the layout of `model.fields`: evaluate on field copies, as `cross_flow_energy()` and `current_state()` do (`get_state()` is not safe there) |
| `level`, `direction` | `0.0`, `+1` | the section $g = $ `level` and the crossing direction |
| `check_every` | `1` | test for a crossing every this many time steps |
| `refine`, `tol`, `max_refine` | `True`, `1e-10`, `20` | refine crossings to $\lvert g - \text{level}\rvert \le$ `tol` $\cdot\max(\lvert\text{level}\rvert, \lvert\Delta g\rvert)$; `refine=False` interpolates linearly between the two steps |

`run(x0, T, max_crossings=None, odir=None)` integrates up to `T` (or until `max_crossings`) and returns the crossings as dicts `{'t', 'x', 'g'}`. With `odir` it also writes `crossings.csv`, with columns `i` (crossing index), `t` (time from the start of this `run`) and `g` (the observable at the crossing, equal to `level` to the tolerance), and the state of crossing `i` as `crossing_<i>` (format `ext`); an example file is explained in [Finding periodic orbits from turbulence](finding_po_rpo.md#output-files). The state at the end of the run is `section.final_state` (the model state itself has moved to the last crossing refinement). For the whole workflow from a turbulent run to converged orbits, see [Finding periodic orbits from turbulence](finding_po_rpo.md).

`recurrence_search(model, states, times, shift_axes=(), T_min=0, T_max=inf, n_best=5)` returns the `n_best` pairs $j > i$ sorted by

$$d_{ij} = \min_{a} \frac{\lVert S(a)\,x_j - x_i\rVert}{\lVert x_i\rVert},\qquad S(a) f(x) = f(x + a L),$$

as dicts with `i`, `j`, `Tp` $= t_j - t_i$, `distance` and the shifts (`ax`, `az`, ...). $S(a)$ is the shift convention of `ECSSolver`, so `Tp` and the shifts are its starting values directly. The minimum over shifts uses an FFT over the periodic `shift_axes`; the shift is refined between grid points by a parabola, while `distance` is that at the best grid shift. `shift_axes=()` compares without shifts (periodic orbits). Every multiple of a period is a recurrence too, so bound the search with `T_max`. A section of a symmetric orbit can be crossed several times per period (e.g. twice for PO3, whose Ecf has period $T_p/2$); the recurrence search still finds the true period. `shifted_distance(model, x, y, shift_axes)` gives the minimum for one pair.

## Snapshot series: recurrences, slow points and visits

A simulation that writes snapshots (`model.set_snapshots`, as in [simulate.py](../examples/simulate.py)) gives guesses without re-running it: all snapshots are compared at once with batched FFTs ([timeseries.py](../tools/timeseries.py)), so thousands of snapshots take minutes, where the pairwise `recurrence_search` is meant for tens of section crossings. Example: [snapshot_analysis.py](../examples/snapshot_analysis.py) finds the period and shift of RPO2 from its own snapshots.

```python
from tools import load_snapshots, lag_distances, recurrences, slow_points, reference_distances, reflections
T, X = load_snapshots(model, 'run/snapshots', (20, 300))       # X[i].ravel() is a state vector
dist, shifts = lag_distances(model, X, max_lag=50, shift_axes=('x', 'z'))
returns = recurrences(T, dist, shifts, leave=0.5)              # [{'t', 'Tp', 'ax', 'az', 'distance', ...}]
slow = slow_points(T, dist, shifts)                            # [{'t', 'speed', 'ax', 'az', ...}]
d = reference_distances(model, X, [model.apply_symmetry(x_sol, s) for s in reflections(model)], ('x', 'z'))
```

| Function | Returns |
|---|---|
| `load_snapshots(model, folder, t_range, dtype=float32)` | times and states of the files `<name>_s<k>.h5` in `folder` (numeric order), the tasks named after `model.fields`; `load_snapshot(model, folder, t, tol)` gives the state vector nearest to `t` |
| `lag_distances(model, X, max_lag, shift_axes)` | `dist[i, L]` $= \min_a \lVert S(a)\,x_{i+L} - x_i\rVert / \lVert x_i\rVert$ and the shifts, in the `ECSSolver` convention |
| `recurrences(T, dist, shifts, leave, n_best, exclude)` | returns: lags where `dist` has a local minimum after it first rose above `leave` (so neighbouring snapshots and slow passages do not count), best first, at least `exclude = (di, dL)` apart; `Tp` and the shifts are starting values for `solve` |
| `slow_points(T, dist, shifts, n, min_separation)` | the snapshots that change least per snapshot interval (drift removed): equilibrium guesses, or travelling waves with speed shift $\cdot L/\Delta t$ |
| `reference_distances(model, X, refs, shift_axes)` | distance of every snapshot to the nearest of the states `refs` (e.g. a solution and its reflections): when the flow visits it |

The minimum over shifts is refined between grid points (Newton on the Fourier series of the correlation): a grid shift alone would leave a floor of order (grid spacing) × gradient, about $3	imes10^{-2}$ for WF at 128². Distances are accurate to the square root of round-off, since $\lVert x - y\rVert^2$ is computed as $\lVert x\rVert^2 + \lVert y\rVert^2 - 2C$: about $10^{-4}$ (relative) with the default float32 states, $10^{-8}$ with `dtype=np.float64`; the period is known only to within a snapshot interval, which Newton refines. Every multiple of a period recurs too, so bound `max_lag`. To compare one state with known solutions up to reflections and shifts, use `symmetry_distance(model, x, y)` or `nearest_solution(model, x, catalogue)` ([symmetry_search.py](../tools/symmetry_search.py)).

### Approach to and escape from an equilibrium

Near an equilibrium the dynamics are linear, so the distance of a passing trajectory, plotted on a log scale, follows straight lines $e^{\lambda t}$: in along the weakest stable eigenvalue, out along the leading unstable one (as in Zheng, Tuckerman & Schneider, Fig. 7b, for a periodic orbit near a homoclinic bifurcation). [approach_escape.py](../examples/approach_escape.py) integrates a state with fine sampling, takes the distance to the equilibrium up to shifts and reflections (`reference_distances` with `reflections(model)`; with plain distances a pass near a shifted copy shows no straight lines), fits the slopes with `exponential_rate(T, D, (t0, t1))` and plots them against the eigenvalues from `stability/growthrate.mtx`; [approach_escape_snapshots.py](../examples/approach_escape_snapshots.py) does the same on stored snapshots.

On the Lx = 0.6 DNS passing within 0.054 of WF (`Lx0.6_WF/dns_t100.5`), the escape follows WF's leading eigenvalue 5.39 only roughly (fit 6.7): at distances 0.1–0.3 the dynamics are already nonlinear, and the approach (from distance 1) is nonlinear throughout. With the deviation from WF shrunk 1000 times (`scale = 1e-3`) the escape fits 5.33 over three decades. Slopes test the eigen-directions only where the distance is small: check by shrinking the deviation, or by fitting the lowest part of the curve. Complex eigenvalues add oscillations around the line (compare with the real part).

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
