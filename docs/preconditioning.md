# Faster Newton and stability solves

Almost all the time of a DECS run goes into flow maps. One GMRES vector, or one Arnoldi vector, needs one time integration over $T_p$ on the full grid. A solve that needs 80 vectors therefore costs 80 time integrations, however small the Newton step is.

Three options reduce the number, or the cost, of these flow maps. All are off by default.

| Option | Speeds up | Works for | Section |
|---|---|---|---|
| `steady_dt` | Newton | equilibria; good for salt fingers, not for thermohaline shear | [1](#1-one-implicit-step-steady_dt) |
| `krylov_reuse` | Newton | every solution type and model | [2](#2-reusing-gmres-vectors-krylov_reuse) |
| `stability_method='coarse'` | stability | every solution type and model | [3](#3-coarse-grid-stability-stability_methodcoarse) |

Notation: $x$ is the state, $G(x)$ the return map (flow over $T_p$, then shift and imposed symmetries), $DG$ its derivative at $x$, $r = x - G(x)$ the residual.

**Preconditioning in one sentence.** GMRES needs many vectors when the system $A\,y = b$ mixes very different scales; if a cheap approximation $M^{-1} \approx A^{-1}$ is available, GMRES can solve $A M^{-1} z = b$, $y = M^{-1} z$ instead, which needs fewer vectors because $A M^{-1}$ is close to the identity. The approximation changes the number of vectors, not the solution.

## 1. One implicit step (`steady_dt`)

**Idea.** An equilibrium does not move, so it is a fixed point of *any* time step, also of one that is much too large to be accurate in time. The flow map over $T_p$ (hundreds of steps) can then be replaced by a single first-order step of size $\Delta t$.

**Equations.** Write the model as $M\,\partial_t x = -L x + N(x)$, with $L$ the linear terms treated implicitly and $N$ the terms treated explicitly. One step gives

$$x^{+} - x = (M + \Delta t\, L)^{-1}\, \Delta t\, \left[N(x) - L x\right].$$

The bracket is the steady residual, so $x^{+} = x$ exactly when $x$ is an equilibrium. The factor in front is the inverse of the linear (Stokes) operator, applied by Dedalus at the cost of one time step: this is Tuckerman's Stokes preconditioning.

**What the solver does**

1. Newton–GMRES on $x^{+} - x = 0$. Each GMRES vector costs one time step instead of $T_p/\Delta t$ steps.
2. When this residual is below `tol`, the usual residual over $T_p$ is computed. Only that one decides whether the solution is accepted.
3. If GMRES does not reach its tolerance within `steady_krylov_dim` vectors, or the residual over $T_p$ stops decreasing, the solve continues with the ordinary flow map and a warning is logged.

```python
solver = ECSSolver(model, {'steady_dt': 1.0, 'steady_krylov_dim': 200, 'gmres_rel_tol': 1e-3})
```

**Where it works.** It is efficient when the stiff part of the problem is inside $L$ (diffusion, pressure, buoyancy). It fails when strong advection, which is explicit, dominates: thermohaline shear has a background shear and nearly undiffused salinity, and GMRES then stalls. It cannot be used with a searched period or shift, because orbits and waves are not fixed points of an arbitrary step.

| Case | One step | Flow map |
|---|---|---|
| Salt finger, 128×128 | converged to 1e-10 in 62 s | residual 6e-5 after 1634 s (stopped) |
| Fraser's salt-finger model, 128×128 | converged to 1e-10 in 75 s | not measured |
| Thermohaline shear, 384×64 | not converged after 18 Newton steps | converges |

## 2. Reusing GMRES vectors (`krylov_reuse`)

**Idea.** During a Newton step, GMRES tries a set of directions $z_i$ and computes for each, by one flow map, the image $w_i = J z_i$ with $J = DG - I$. Normally these pairs are thrown away. But the next Newton step starts from almost the same state, so its Jacobian is almost the same, and the pairs still tell how the flow responds in those directions. Keeping them costs memory, but no flow map.

**Equations.** Put the pairs in the columns of $Z$ and $W = J Z$. The preconditioner is

$$M^{-1} v = Z\,W^{+} v \;-\; \left(v - W W^{+} v\right),$$

where $W^{+}$ is the pseudo-inverse of $W$. It splits $v$ into two parts:

- **the part inside the span of $W$**, $W W^{+} v$: a combination of known images, so the direction that produces it is known: $Z W^{+} v$. This is $J^{-1}$, up to the change of $J$ since the pairs were computed.
- **the rest**: most other directions decay over $T_p$, so $DG \approx 0$ and $J \approx -I$ there, whose inverse is $-I$.

The slow directions, which make GMRES need many vectors, are the ones it found in the previous steps and are in $W$. The new solve has to find only what changed.

**What the solver does**

1. First Newton step: ordinary GMRES. Its vectors and images are stored.
2. Later steps: each new GMRES vector $q$ is replaced by $M^{-1} q$, orthonormalised against the earlier ones, and one flow map gives its image under the *current* Jacobian (flexible GMRES).
3. The new pairs are added. At most `krylov_reuse` pairs are kept, the latest ones.

The residual that GMRES reports is that of the current Jacobian, so an outdated pair can cost extra vectors but cannot give a wrong step. The trust region works as before, because the step is still written in an orthonormal basis.

**Accuracy of the images.** The images are finite differences, $w = [G(x + \epsilon z) - G(x)]/\epsilon - z$, so their quality depends on the step: too small, and round-off dominates; too large, and curvature does. By default the step is $10^{-7}\,\|x\|$, which had the smallest error in all three cases measured:

| Relative error of $DG\,v$ for a step of | $10^{-9}\,\Vert x\Vert$ | $10^{-8}\,\Vert x\Vert$ | $10^{-7}\,\Vert x\Vert$ | $10^{-6}\,\Vert x\Vert$ | $10^{-5}\,\Vert x\Vert$ |
|---|---|---|---|---|---|
| Thermohaline shear, equilibrium, 192×32 | 2.6e-5 | 1.7e-6 | 2.0e-7 | 2.0e-6 | 2.0e-5 |
| Salt finger, traveling wave, 64×64 | 3.2e-6 | 2.6e-7 | 7.6e-8 | 7.6e-7 | 7.6e-6 |
| Salt finger, periodic orbit, 64×64 | 4.3e-6 | 3.1e-7 | 3.1e-7 | 3.1e-6 | 3.1e-5 |

A number given for `eps_x` is used as it is, so an old script with `eps_x=1e-7` or `1e-6` keeps a step that is usually too small; remove the option to use the automatic one.

```python
solver = ECSSolver(model, {'krylov_reuse': 100, 'gmres_rel_tol': 1e-3, 'krylov_dim': 80, 'krylov_dim_min': 1})
```

- **Set `gmres_rel_tol`** and a small `krylov_dim_min`. Without a tolerance GMRES uses all `krylov_dim` vectors: the step is then more accurate, not cheaper.
- **Memory.** Rank 0 holds two GMRES bases instead of one, plus four vectors per pair during a solve. With `krylov_dim` 80 and 100 pairs this is about 560 vectors instead of 81: 8.8 GB instead of 1.3 GB for a 128×64×48 thermohaline-shear state.
- The first Newton step gains nothing.
- The pairs are discarded at the start of each `solve`, and are not used with `steady_dt`.

**Measured** (GMRES vectors in each Newton step, `gmres_rel_tol` 1e-3, 100 pairs; both runs of a case at the same time on the same machine, same solution to all digits printed):

| Case | Without reuse | With reuse | Vectors | Time |
|---|---|---|---|---|
| Thermohaline shear, equilibrium, 192×32 | 14, 17, 18, 19 | 14, 12, 7, 8 | 68 → 41 | 491 → 322 s |
| Salt finger, periodic orbit, 64×64 | 9, 13, 12 | 9, 7, 6 | 34 → 22 | 302 → 225 s |
| Salt finger, traveling wave, 64×64 | 11, 20 | 11, 5 | 31 → 16 | 376 → 248 s |

## 3. Coarse-grid stability (`stability_method='coarse'`)

**The problem.** The growth rates come from the eigenvalues of $DG$: $\mu = e^{\lambda T_p}$. When many modes are slow, their multipliers crowd near 1 and Arnoldi needs many vectors to separate them, each one a flow map on the fine grid.

**Idea.** Slow modes are mostly large-scale, so a coarser grid already describes them well, at a fraction of the cost. The coarse grid is used to *find* the modes and to *correct* them; the fine grid is used only to *measure* the error.

**Equations.** Let $R$ truncate a fine state to the coarse grid, $P$ pad it back with zeros, and $DG_c$ be the return-map derivative on the coarse grid. For a mode estimate $(\mu, u)$ with $\|u\| = 1$, the error is measured by one fine flow map,

$$\rho = DG\,u - \mu\,u,$$

and the correction needs $(DG - \mu)^{-1}\rho$, which is approximated by

$$M^{-1} v = P\,(DG_c - \mu)^{-1} R\,v \;-\; \frac{1}{\mu}\left(v - P R\,v\right).$$

The first term treats the large scales on the coarse grid. The second treats the scales that the coarse grid does not have: they decay over $T_p$, so $DG \approx 0$ and $(DG - \mu)^{-1} \approx -1/\mu$.

**What the solver does**

1. **Coarse grid:** Arnoldi for the leading modes. The basis is kept.
2. **Transfer:** the leading modes are moved to the fine grid and span the first subspace $V$.
3. **Measure:** the best approximations $(\mu, u)$ in $V$ and their fine-grid residuals $\rho$ (Rayleigh–Ritz).
4. **Correct:** for the first mode that has not converged, $V$ is extended by the correction $-M^{-1}\rho$, kept orthogonal to the leading modes (Jacobi–Davidson form). This takes one fine flow map, two for a complex mode, and a few coarse ones.
5. Back to 3 until the `arnoldi_nconv` leading modes have relative residual $\|\rho\|/|\mu|$ below `arnoldi_tol`.

Only the return map is used, so equilibria, traveling waves and (relative) periodic orbits are treated alike: a shift or a period is part of $G$ on both grids. With `projectNeutralDrift` the neutral directions are removed on both grids.

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'stability_method': 'coarse', 'coarse_sizes': 1/2,
                           'Neigen': 40, 'arnoldi_tol': 1e-5, 'arnoldi_nconv': 3})
```

**Choosing the coarse grid.** `coarse_sizes` is a fraction of the points in each direction (default 1/2; a direction with 16 points or fewer is kept) or a grid such as `(128, 32)`. The best choice is the coarsest grid that still resolves the leading modes: a finer one needs fewer fine flow maps but makes the coarse work dearer. Its time step follows from the CFL number of the fine grid unless `coarse_dt` is given. On the case measured below, 1/2 and 1/3 took the same time (15 fine and 109 coarse flow maps against 22 and 138), but the leading modes of the 1/3 grid were much less accurate.

**Limits**

- The rates are those of the fine grid, whatever the coarse grid. But a mode that does not exist on the coarse grid can be *missed*: check important points with `'arnoldi'`.
- For long or strongly unstable orbits the coarse orbit drifts away from the fine one, and the corrections become poor.
- If the leading modes are well separated, or the fine grid is small, plain Arnoldi is faster.
- Only the `arnoldi_nconv` leading modes are converged. The other values in the output are rough estimates; see `residual.mtx`.

**Measured** (thermohaline shear, equilibrium at Ri = 10.5, 384×64, coarse grid 128×32 with `coarse_dt` 4e-3, $T_p = 1$, three leading modes to 1e-5, 3 MPI ranks, both runs at the same time on the same machine):

| | Fine flow maps | Time | Leading growth rates |
|---|---|---|---|
| `'arnoldi'` | 79 | 2715 s | +0.013813, −0.006975, −0.012094 |
| `'coarse'` | 16 | 918 s | +0.013814, −0.006974, −0.012094 |

For the periodic orbit [Lx0.8_PO3](../examples/Lx0.8_PO3) (128×128, coarse grid 64×64) three modes converged to 1e-5 in 9 fine flow maps. On a 48×24 grid, where the leading modes are well separated, `'coarse'` was about twice as slow as `'arnoldi'`.

## Which one to use

| Task | Suggestion |
|---|---|
| Equilibrium, salt-finger models | `steady_dt` |
| Equilibrium with strong shear | `krylov_reuse` with `gmres_rel_tol` |
| Traveling wave, periodic orbit | `krylov_reuse` with `gmres_rel_tol` |
| Stability, large grid and slow modes | `stability_method='coarse'` |
| Stability, small grid or well-separated modes | `'arnoldi'` with `arnoldi_tol` |

The Newton and stability options are independent and can be combined.
