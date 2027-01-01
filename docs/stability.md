# Stability analysis

Is a solution stable? This page is for everyone who has a converged solution and wants the growth rates of small disturbances: first how to get and read them with the default settings, then the other methods.

## Quick start

A small disturbance of a solution grows or decays like $e^{\lambda t}$. The number $\lambda$ is its **growth rate**. If the real part of any $\lambda$ is positive, the solution is unstable. If $\lambda$ has an imaginary part, the disturbance also oscillates.

Set `computeStability` and DECS computes the growth rates of every solution that it finds:

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True, 'odir': 'my_run/'})
xi, success, residual, norm, properties = solver.solve(x0, Tp=0.2)
```

For a solution that you have already, for example the laminar flow, give the length of the runs with the option `Tp`:

```python
solver = ECSSolver(model, {'Tp': 5.0, 'Neigen': 40, 'odir': 'my_run/'})
solver.stability(solver.pack_xi(x, 5.0))
```

**Do not forget the option `Tp`.** The solver uses it, or the value of the last `solve`, and not the second argument of `pack_xi` (it warns if they differ). The default 0.2 is short: Arnoldi then needs many more vectors.

Both ways write into the folder `my_run/stability/`. Read the results with:

```python
import scipy.io
growth_rates = scipy.io.mmread('my_run/stability/growthrate.mtx').ravel()      # most unstable first
residuals = scipy.io.mmread('my_run/stability/residual.mtx').ravel()           # their errors
model.load_state('my_run/stability/unstable_mode_0')                           # the most unstable mode, if there is one
```

## The output files

All lists start with the most unstable mode.

| File | Content |
|---|---|
| `growthrate.mtx` | growth rates $\lambda$ |
| `eigenvalues.mtx` | multipliers $\mu = e^{\lambda T}$: the factor by which a mode grows during $T = T_p$ |
| `residual.mtx` | size of the error $\mathcal{D}G\,u - \mu u$ of each mode $u$ (not for `'evp'`) |
| `unstable_mode_<i>` | the unstable modes as states (real part); at most `Nsave_modes` of them (default 5, `None`: all) |
| `unstable_mode_<i>_imag` | the imaginary part, for a complex mode |
| `arnoldi_history.csv` | progress of `'arnoldi'`, see [below](#arnoldi-arnoldi-default) |
| `coarse_history.csv` | progress of `'two-grid'` |

**Check the errors.** Only the leading modes are accurate, the last ones in the list are rough estimates. Compare `residual.mtx` with $|\mu|$ before you use a mode.

**Neutral modes.** A shifted solution is a solution too. A disturbance that only shifts it neither grows nor decays, so $\lambda \approx 0$. For an orbit, the same holds for the motion along the orbit. `projectNeutralDrift=True` removes these known modes from the analysis.

**What else to know**

- If the residual over $T_p$ is not below `1e-6`, the analysis is skipped with a warning in the log. `solver.stability(xi, residual_tol=1e-5)` raises this limit. A traveling wave accepted by the one-step method is always analysed.
- The symmetry imposed on the solution (every generator of a `SymmetryGroup`) is not applied to the disturbances, so modes that break the symmetry are reported too.

## Which method

| `stability_method` | Use it for | Solutions |
|---|---|---|
| [`'arnoldi'`](#arnoldi-arnoldi-default) (default) | everything, first | all |
| [`'two-grid'`](#two-grid-preconditioning-two-grid) | many slow modes, where Arnoldi needs very many simulations | all |
| [`'stokes'`](#stokes-preconditioned-eigenvalue-solver-stokes-experimental) | experiments only | 2-D equilibria |
| [`'evp'`](#eigenvalue-problem-evp) | tests on small grids, cross-checks of Arnoldi | equilibria, traveling waves |

## Arnoldi (`'arnoldi'`, default)

**Idea.** Disturb the solution a little, let the flow run for $T$, and see what became of the disturbance. This is a matrix-vector product with the linearised flow map $\mathcal{D}G$. The eigenvalues of $\mathcal{D}G$ are the Floquet multipliers $\mu$, and

$$\lambda = \ln(\mu)/T .$$

Arnoldi iteration finds the largest $\mu$ from such products only, each one a simulation. The matrix is never stored.

It works for every solution type and runs in parallel. For periodic and relative periodic orbits, only `'arnoldi'` and `'two-grid'` can be used.

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'Neigen': 100, 'arnoldi_tol': 1e-6, 'arnoldi_nconv': 5})
```

| Option | Meaning | Default |
|---|---|---|
| `Neigen` | maximum number of Arnoldi vectors, i.e. of simulations | 50 |
| `arnoldi_tol` | stop earlier, once the leading modes are this accurate | `None` (never) |
| `arnoldi_nconv` | number of these leading modes | 5 |
| `stability_guess` | states close to the wanted modes, to start from | `None` (random start) |
| `arnoldi_warm_start` | in a continuation: start from the modes of the previous point | `False` |

**Limit.** Arnoldi only resolves the leading multipliers well. When many modes decay very slowly (e.g. salinity with small $\tau/Pe$), their multipliers cluster near 1, and `Neigen` vectors may not resolve them. Check `residual.mtx`, or cross-check with the EVP.

**Progress file.** After every Arnoldi iteration, rank 0 (the first process) adds a row to `stability/arnoldi_history.csv`: the step, then for each of the `arnoldi_nconv` leading modes its growth rate (`lambda_real_i`, `lambda_imag_i`) and relative residual (`residual_i`). You can read it during a long run to follow convergence. It also keeps the latest estimates if the job is stopped before the final `.mtx` files are written. It is not enough to restart Arnoldi, which would also need the basis.

### Fewer Arnoldi iterations

**Stop early.** With `arnoldi_tol` (e.g. `1e-6`), Arnoldi checks after each iteration the relative residuals $|h_{k+1,k}\,y_k|/|\mu|$ of the `arnoldi_nconv` leading modes. It stops once they are all below the tolerance, so `Neigen` is only the maximum. The Jacobian is a finite difference, which limits the residual to roughly `eps_x`: a tolerance much below about `1e-8` is never reached.

**Start close.** A start vector close to the wanted modes saves more iterations. Give the modes in `stability_guess`, or set `arnoldi_warm_start=True` in a continuation.

- The saving depends on how accurate the guess is, because Arnoldi still has to reduce the remaining error to `arnoldi_tol`. A guess accurate to $10^{-4}$ with a tolerance of $10^{-8}$ saves roughly half the iterations. A guess accurate to only $10^{-2}$ saves much less.
- A small random part ($10^{-4}$) is added to the guess, so that modes missing from it can still appear.
- Keep `arnoldi_nconv` above the number of unstable modes, so that weakly stable modes that may become unstable are in the guess.

Modes from a coarser grid can be used after interpolation:

```python
from decs.tools import change_grid
coarse = SaltFinger(params, sizes=(32, 16, 32), bounds=bounds, build=False)
fine = SaltFinger(params, sizes=model.sizes, bounds=bounds, build=False)  # change_grid writes into it
guess = []
for i in range(3):                        # unstable_mode_<i> of a coarse stability analysis
    coarse.load_state(f'coarse/stability/unstable_mode_{i}')
    guess.append(change_grid(coarse, fine))
solver.stability_guess = guess
```

### Memory under MPI

The Arnoldi basis (`Neigen + 1` vectors) and the GMRES basis (`krylov_dim + 1` vectors) are stored on rank 0 only. They cost $8 N (k+1)$ bytes there for $k$ vectors and nothing on the other ranks, whatever their number. $N$ is the length of the state vector: $N = 5 \cdot 128 \cdot 64 \cdot 48 \approx 2\times10^6$ gives 1.6 GB for `Neigen = 100`.

- Rank 0 also does the orthogonalisation, the hookstep (the GMRES step limited by the trust radius) and the small eigenvalue problem.
- For each product with the Jacobian or $\mathcal{D}G$, rank 0 broadcasts the vector, every rank runs the time stepper on it, and the result comes back.
- Decisions that change the control flow (GMRES stopping, trust-region shrinking, a closed Krylov subspace) are taken on rank 0 and broadcast.
- The Arnoldi start vector is drawn on rank 0 (`np.random.seed` reproduces it) and broadcast, so every rank perturbs with the same vector.
- Only the modes that are saved (`Nsave_modes`) are formed.
- Newton and continuation still keep a few full state vectors (the current iterate, residual and map, the branch history) on every rank.

## Two-grid preconditioning (`'two-grid'`)

**Idea.** Slow modes are mostly large-scale, so a coarser grid of the same model describes them nearly as well. The modes are first computed on the coarse grid, moved to the fine grid, and then corrected there (Davidson iteration). Each iteration takes one simulation on the fine grid (two for a complex mode) to measure the residual $\mathcal{D}G\,u-\mu u$, and solves for the correction on the coarse grid, because small scales mostly decay within one flow map.

Use it when slow modes cluster near $\mu = 1$ and Arnoldi needs many simulations. [Faster Newton and stability solves](preconditioning.md#4-two-grid-preconditioning-of-the-stability-stability_methodtwo-grid) explains the method in detail.

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'stability_method': 'two-grid', 'coarse_sizes': 1/2,
                           'Neigen': 40, 'arnoldi_tol': 1e-5, 'arnoldi_nconv': 3})
```

- **Applies to** every model and solution type: it uses only the return map (flow, shift and period).
- **Options.** `Neigen` is the maximum number of fine-grid vectors (rank 0 stores two per vector: the vector and its image), `arnoldi_nconv` the number of leading modes that must converge and `arnoldi_tol` their relative residual (`None`: `1e-5`). Progress is in `stability/coarse_history.csv`. A warning is logged if the modes have not converged.
- **The coarse grid affects the cost, not the rates:** residuals are those of the fine grid. A mode that the coarse grid does not resolve at all can be missed, so cross-check important points with `'arnoldi'`.
- **Not always faster.** If the leading modes are well separated, or the fine grid is already small, plain Arnoldi is faster.
- Only the `arnoldi_nconv` leading modes are converged; check `residual.mtx` before using the others.

## Stokes-preconditioned eigenvalue solver (`'stokes'`, experimental)

**Idea.** The leading modes of a coarse grid, steady or oscillating, are refined on the full grid with single implicit time steps instead of simulations. One or two simulations per mode check the result. It is for 2-D equilibria on one process.

**Not recommended in general:** a mode that the coarse grid misses is not found, and 3-D cases converge too slowly (they are refused). Confirm important points with `'arnoldi'` or `'two-grid'`. See [Faster Newton and stability solves](preconditioning.md#5-stokes-preconditioned-eigenvalue-solver-stability_methodstokes-experimental).

## Eigenvalue problem (`'evp'`)

**Idea.** For a steady solution the growth rates are also the eigenvalues of the linearised equations themselves. They can be computed directly, without any simulation. The price is memory: the matrix has to be stored.

> **Use the EVP on low-resolution grids only (up to about 48², 64² at most), for testing and for cross-checking Arnoldi.** To check a high-resolution solution, interpolate it to 32²–48², reconverge it there, and compare the EVP with Arnoldi at that grid (see the table below).

For an equilibrium, or a traveling wave in the frame that moves with it, the equations are

$$\sigma\, \mathcal{M} q + \mathcal{L}(x_{eq})\, q = 0, \qquad q \propto e^{\sigma t},$$

solved with a Dedalus eigenvalue problem (EVP). There is no time-stepping or finite-difference error, and shift-invert can find eigenvalues anywhere in the spectrum. For a traveling wave the frame velocity is $c = a L / T$ for each searched shift $a$. The EVP is available for `SaltFinger` and `ThermohalineShear` (any of their options). You can also call it directly:

```python
growth_rates, modes = model.solve_evp(x_eq, N=10, target=6.0)        # equilibrium
growth_rates, modes = model.solve_evp(x_tw, N=10, frame_velocity=(cx, 0.0))   # traveling wave
```

How the EVP is solved depends on the solution $x_{eq}$, also called the base state:

| Base state | EVP | MPI | Cost |
|---|---|---|---|
| independent of $x$ (rest state, laminar shear) | one small EVP per horizontal wavenumber, solved densely (all eigenvalues) | yes, wavenumbers are spread over the processes | cheap |
| varies in $x$ (most ECS) | one coupled EVP for all modes | works in an MPI run, but **rank 0 does all the work**: Dedalus cannot couple directions that are split across processes, so rank 0 solves it on a single-process copy of the model and broadcasts the result while the other ranks wait | large: dense up to `dense_limit` (2000) unknowns, otherwise a sparse search for the `N` eigenvalues nearest `evp_target` |

**Which eigenvalues.** For a coupled EVP, the sparse search finds the `N` (`Neigen`) eigenvalues **nearest `evp_target`** and returns them sorted by growth rate. Keep the default `evp_target = 0`:

- The leading modes of an ECS lie close to 0 relative to the bulk of the spectrum, which extends to large negative growth rates. With `Neigen = 60` at 32², the 60 eigenvalues nearest 0 reach down to $\mathrm{Re}\,\lambda \approx -48$ and contain all the leading modes that Arnoldi finds.
- A target far from the cluster converges much more slowly: with 60 modes at 32², `evp_target = 0` took 39 s, while 0.5 and 6 did not finish within 300 s.

**Neutral modes.** An ECS that is periodic in $x$ (and $z$) has neutral shift modes $\partial_x \mathbf{x}_{eq}$, $\partial_z \mathbf{x}_{eq}$ with $\lambda \approx 0$. With `projectNeutralDrift=True`, each EVP mode is compared with these directions. A mode is dropped (and logged) if more than 90 % of its norm lies in their span, and a few extra modes are searched so that `Neigen` modes are still returned. Directly: `model.solve_evp(x_eq, N, exclude=[...], exclude_overlap=0.9)`.

**Memory.** A base state that varies in $x$ couples almost every mode, so the factorised matrix is nearly dense. With $n \approx 5 N_x N_z$ unknowns in 2-D, it takes about $16 n^2$ bytes, which grows like $(N_x N_z)^2$:

| Grid | unknowns $n$ | peak memory | time (`Neigen = 60`) |
|---|---|---|---|
| 32² | 5 125 | 0.7 GB (measured) | 64 s |
| 48² | 11 525 | 2.2 GB (measured) | 266 s |
| 64² | ~20 500 | ~7 GB (estimate) | ~15 min |
| 128² | ~82 000 | ~100 GB (estimate) | infeasible |

- Before building anything, `solve_evp` estimates the memory. It raises `EVPTooLargeError` (a `MemoryError`) if the estimate exceeds `max_memory` (default: 80 % of the memory available).
- Inside `ECSSolver`, `stability_method='evp'` then logs a warning and falls back to Arnoldi, so a long Newton run still gets its stability results. A parallel Newton run can therefore keep `stability_method='evp'`.
- The extra processes don't speed up the coupled EVP, though, and rank 0 also holds an extra copy of the model and the EVP matrices. For large problems you may prefer a separate single-process job on the saved solution (`model.load_state(...)`, then `model.solve_evp(model.get_state(), ...)`).

**Agreement with Arnoldi.** The EVP evaluates the nonlinear terms as exact spectral products with the base state. The time stepper (and so Newton and Arnoldi) uses dealiased products on the grid. A converged ECS is therefore exactly steady for the time stepper but only approximately for the EVP, and the two methods agree to the spatial resolution error. Example, `SaltFinger` WF equilibrium ($Ra=10^5$, $L_x=0.6$):

| Grid | EVP leading $\lambda$ | Arnoldi leading $\lambda$ | EVP shift (neutral) mode | coupled EVP time |
|---|---|---|---|---|
| 32² | 5.38919 | 5.38891 | 0.0034 | 25 s |
| 48² | 5.38855 | 5.38853 | 0.00006 | 191 s |

A shift mode noticeably away from 0 indicates an under-resolved base state.

## New branches from unstable modes

**Idea.** Where the growth rate of a mode crosses zero, new solutions are created (a bifurcation). An unstable mode $v$ of a converged solution $x$ points towards them, so $x$ plus a little of $v$ is a good first guess for Newton.

| Growth rate | Bifurcation | New solutions |
|---|---|---|
| real | steady | equilibria (traveling waves if $x$ is a traveling wave) |
| complex, $\lambda = \lambda_r \pm i\omega$ | Hopf | periodic orbits with $T_p \approx 2\pi/\omega$ (relative periodic orbits if $x$ is a traveling wave) |

[branches.py](../decs/tools/branches.py) builds the guesses and runs Newton from them, for any model:

```python
from decs.tools import load_unstable_modes, branch_guesses, unstable_manifold_guesses, search_branches
modes = load_unstable_modes(model, 'EQ/stability')                   # [(lambda, v)], v complex
guesses = branch_guesses(model, x, modes, eps=(1e-2, 1e-1), n_phases=4, odir='branches/')
guesses += unstable_manifold_guesses(model, x, modes, eps=1e-3, T=1.0)  # optional, see below
results = search_branches(solver, x, guesses, odir='branches/')        # branches/branches.csv
```

- **Guesses** are $x + \varepsilon\lVert x\rVert\, w/\lVert w\rVert$ with $w = \mathrm{Re}(v e^{i\phi})$: both signs for a real mode, `n_phases` phases for a complex one. Each guess records its `kind` (`eq`, `tw`, `po`, `rpo`), `Tp` and the symmetries of $x$ the perturbation keeps and breaks (`keeps`, `breaks`, from `find_symmetries`).
- **Symmetries.** Imposing a kept symmetry in Newton (`solver.sigma`) removes neutral directions. A broken reflection allows a drift along the reflected direction, so search the shift as well, e.g. `solve_kwargs={'eq': dict(Tp=0.2, Rxsearch=True)}`.
- **Near the bifurcation** (small $\lambda$) the new branch is close to $x$ and Newton from these guesses reaches it. Far from it, follow the unstable manifold instead: `unstable_manifold_guesses` integrates $x + \varepsilon w$ for a time `T` and returns the slowest states of each trajectory, after it has left $x$ (a drift there makes it a `tw` guess with that drift as the starting shift).
- **`search_branches`** runs `solver.solve` from every guess in `odir/guess_<k>/` (solve arguments by kind, overridable with `solve_kwargs`) and labels each converged result `original` (within `new_tol` of $x$ up to shifts and reflections, `symmetry_distance`), `new`, or `same as <k>`.
- **Complex modes need both parts.** The stability analysis saves the imaginary part of a complex mode as `unstable_mode_<i>_imag`; runs from before that only have the real part, so their phases reduce to $\pm\mathrm{Re}\,v$. The older `eigen_unstable.h5` files (complex, on the dealiased grid) are read too.
- **Modes from `projectNeutralDrift=True` lack their shift component**: Arnoldi then works with the translation directions $\partial_x x, \partial_z x$ projected out, so a saved mode is the true eigenvector minus its (non-growing) shift part. Checked on WF at 48²: $x + \varepsilon w$ evolves as $\mathrm{Re}(v e^{\lambda t})$ plus a constant shift to $10^{-5}$ (steady mode) and $4\times10^{-3}$ (Hopf mode), but without the shift directions the Hopf mode leaves 96 % of the deviation unexplained. For guesses this is harmless (the missing part only shifts the guess); a large shift part, as in WF's Hopf mode (z), means the bifurcating solution may drift in that direction.

Example: [find_branches.py](../examples/find_branches.py) on WF (one steady mode, $\lambda = 5.39$, which breaks WF's point reflection; one Hopf pair, $\lambda = 0.82 \pm 9.87i$, $T_p \approx 0.64$).
