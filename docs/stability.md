# Stability analysis

With `computeStability=True`, a converged solution is analysed automatically (or call `solver.stability(xi)` yourself). If the residual over $T_p$ is not below `1e-6`, the analysis is skipped with a warning in the log; `solver.stability(xi, residual_tol=1e-5)` raises this limit, and a traveling wave accepted by the one-step method is always analysed. The imposed symmetry (every generator of a `SymmetryGroup`) is not applied to perturbations, so symmetry-breaking modes are reported too. Three methods are available (`stability_method`); both write growth rates $\lambda$ and multipliers $\mu = e^{\lambda T}$ sorted from most unstable, plus the unstable modes.

## Arnoldi (`'arnoldi'`, default)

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
solver.stability_guess = guess
```

**Memory under MPI.** The Krylov bases of GMRES (`krylov_dim + 1` vectors) and Arnoldi (`Neigen + 1` vectors) are stored on rank 0 only, which also does the orthogonalisation, the hookstep and the small eigenvalue problem. For each Jacobian- or DG-vector product, rank 0 broadcasts the vector, every rank runs the time stepper on it, and the result comes back. Decisions that change the control flow (GMRES stopping, trust-region shrinking, a closed Krylov subspace) are taken on rank 0 and broadcast. The Arnoldi start vector is drawn on rank 0 (`np.random.seed` reproduces it) and broadcast, so every rank perturbs with the same vector. Only the Ritz vectors of the saved modes (`Nsave_modes`) are formed. The basis therefore costs $8 N (k+1)$ bytes on rank 0 and nothing on the other ranks, whatever their number; $N$ is the length of the state vector (e.g. $N = 5 \cdot 128 \cdot 64 \cdot 48 \approx 2\times10^6$ gives 1.6 GB for `Neigen = 100`). Newton and continuation still keep a few full state vectors (the current iterate, residual and map, the branch history) on every rank.

## Two-grid preconditioning (`'two-grid'`)

The method is explained in detail in [Faster Newton and stability solves](preconditioning.md#4-two-grid-preconditioning-of-the-stability-stability_methodtwo-grid); in short:

For slow modes whose multipliers cluster near 1, where Arnoldi needs many fine-grid flow maps. The modes are first computed on a coarser grid of the same model, moved to the fine grid, and then corrected there (Davidson iteration): each iteration takes one fine flow map (two for a complex mode) to measure the residual $\mathcal{D}G\,u-\mu u$ and solves for the correction on the coarse grid, because small scales mostly decay within one flow map.

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'stability_method': 'two-grid', 'coarse_sizes': 1/2,
                           'Neigen': 40, 'arnoldi_tol': 1e-5, 'arnoldi_nconv': 3})
```

- **Applies to** every model and solution type: it uses only the return map (flow, shift and period).
- **Options.** `Neigen` is the maximum number of fine-grid vectors (rank 0 stores two per vector: the vector and its image), `arnoldi_nconv` the number of leading modes that must converge and `arnoldi_tol` their relative residual (`None`: `1e-5`). Progress is in `stability/coarse_history.csv`; a warning is logged if the modes have not converged.
- **The coarse grid affects the cost, not the rates:** residuals are those of the fine grid. A mode that the coarse grid does not resolve at all can be missed, so cross-check important points with `'arnoldi'`.
- **Not always faster.** If the leading modes are well separated, or the fine grid is already small, plain Arnoldi is faster.
- Only the `arnoldi_nconv` leading modes are converged; check `residual.mtx` before using the others.

## Stokes-preconditioned eigenvalue solver (`'stokes'`, experimental)

For 2-D equilibria on one process. The leading modes of a coarse grid, steady or oscillating, are refined on the full grid with single implicit steps instead of flow maps; one or two flow maps per mode check the result. **Not recommended in general:** a mode that the coarse grid misses is not found, and 3-D cases converge too slowly (they are refused). Confirm important points with `'arnoldi'` or `'two-grid'`. See [Faster Newton and stability solves](preconditioning.md#5-stokes-preconditioned-eigenvalue-solver-stability_methodstokes-experimental).

## Eigenvalue problem (`'evp'`)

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

## New branches from unstable modes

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
