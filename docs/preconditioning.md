# Faster Newton and stability solves

This page explains how to make a slow Newton or stability run faster. It is for users whose runs take too long, and for readers who want to know why the methods work and how much they gain. For short advice on which to use, see the [guide](guide.md). If you have not met the solver yet, read [How DECS finds a solution](how_newton_works.md) first.

**What costs time.** Almost all the time of a DECS run goes into simulations. One GMRES vector (Newton) or one Arnoldi vector (stability) needs one time integration over $T_p$ on the full grid, called a **flow map**. A solve that needs 80 vectors costs 80 time integrations, however small the Newton step is.

Five options reduce the number, or the cost, of these flow maps. All are off by default.

| Method | Option | Earlier name | Speeds up | Works for |
|---|---|---|---|---|
| [Stokes preconditioning](#1-stokes-preconditioning-stokes_precond_dt) | `stokes_precond_dt` | `steady_dt` | Newton | equilibria and traveling waves |
| [Advection–diffusion preconditioning](#2-advectiondiffusion-preconditioning-advdiff_precond) | `advdiff_precond` (with `stokes_precond_dt`) | `salt_solve` | Newton | the same, with a slowly diffusing scalar: salinity (salt fingers, needed for thermohaline shear), temperature at high $Pr$ |
| [Krylov subspace recycling](#3-krylov-subspace-recycling-krylov_recycle) | `krylov_recycle` | `krylov_reuse` | Newton | every solution type and model |
| [Two-grid preconditioning](#4-two-grid-preconditioning-of-the-stability-stability_methodtwo-grid) | `stability_method='two-grid'` | `'coarse'` | stability | every solution type and model |
| [Stokes-preconditioned eigenvalue solver](#5-stokes-preconditioned-eigenvalue-solver-stability_methodstokes-experimental) | `stability_method='stokes'` | `'steady'` | stability | 2-D equilibria; experimental |

The earlier names of the options still work (also `steady_krylov_dim`, now `stokes_krylov_dim`).

**Preconditioning in plain words.** GMRES solves a linear system $A\,y = b$ by trying one direction (vector) after another. It needs many when $A$ mixes very different scales. Suppose we have a cheap approximation $M^{-1} \approx A^{-1}$. Then GMRES can solve $A M^{-1} z = b$, $y = M^{-1} z$ instead. This needs fewer vectors, because $A M^{-1}$ is close to the identity. The approximation changes the number of vectors, not the solution.

**Notation.** $x$ is the state, $G(x)$ the return map (flow over $T_p$, then shift and imposed symmetries), $DG$ its derivative at $x$, $r = x - G(x)$ the residual.

## First: impose every symmetry of the solution

**Idea.** The equations allow slow patterns that the solution does not contain, because its symmetries forbid them. If a symmetry is not imposed, round-off and unconverged steps put a little of these patterns into the state. GMRES has to remove them, which takes many vectors because they are slow. With the symmetry imposed they cannot appear.

This costs nothing and saves GMRES vectors with `stokes_precond_dt` (measured below). With the flow map it changes little: in the first two Newton steps of the salt-finger equilibrium, 55 vectors instead of 57.

**How to.** One symmetry is often not all. Each 2-D solution in the table below has a group of at least four, usually $(x,z)\to(-x,-z)$ and a reflection combined with a half-box shift. `find_symmetries` lists them for a converged solution, and a list in `solver.sigma` imposes them together:

```python
from decs.tools.symmetry_search import find_symmetries
found = [r for r in find_symmetries(model, x) if r['distance'] < 1e-6]   # x: a converged solution
for r in found: print(r['symmetry'], r['distance'], r['center'])
solver.sigma = [r['symmetry'] for r in found]                            # becomes a SymmetryGroup
```

They must commute (give the same result in any order), otherwise they are rejected. If a reflection has a shift other than 0 or 1/2, first move the state by `center` ([Finding the symmetry of a solution](symmetries.md#finding-the-symmetry-of-a-solution)). If some still do not commute, keep the largest set that does.

**Measured.** GMRES vectors of a whole Newton solve with `stokes_precond_dt` (continuation step of 5 %, magnetoconvection 2 %; `gmres_rel_tol` 1e-3, tolerance 1e-9):

| 2-D solution | No symmetry | One | All that commute |
|---|---|---|---|
| Salt finger, equilibrium, 64×64 | 511 | 362 | 280 |
| Salt finger, equilibrium, 128×128 | – | 362 | 280 |
| Fraser's salt-finger model, the same equilibrium, 64×64 | 593 | 430 | 341 |
| Salt finger, traveling wave, 64×64 | – | 201 | 124 |
| Magnetoconvection, equilibrium, 64×64 | 210 | 238 | 181 |

The bounded salt-finger and the sheared diffusive-convection models have not been tested (no saved solution).

**Limits.** Newton then finds only solutions with these symmetries. So check them on a converged solution first, and drop one to look for a branch that breaks it. The stability analysis is not affected: it never applies the imposed symmetry to perturbations, so symmetry-breaking modes are still found.

**Detail.** With `stokes_precond_dt` a single `Symmetry` is imposed as a projection too, like a `SymmetryGroup`. Applied once, as with the flow map, it leaves the round-off in, which cost 452 instead of 333 vectors for the salt-finger equilibrium at 32×32.

## 1. Stokes preconditioning (`stokes_precond_dt`)

**Idea.** An equilibrium does not move, so it does not move in *any* time step either, not even in one that is much too large to be accurate in time. The flow map over $T_p$ (hundreds of steps) can then be replaced by a single first-order step of size $\Delta t$. A GMRES vector costs one time step instead of a simulation.

- **It helps** for equilibria and traveling waves when the stiff part of the problem is linear: diffusion, pressure, buoyancy.
- **It does not help** when the solution's own flow carries a field much faster than the field diffuses, as for salinity in thermohaline shear. GMRES then stalls ([why](#why-it-stalls-when-something-diffuses-slowly)), and [section 2](#2-advectiondiffusion-preconditioning-advdiff_precond) is the remedy.
- **It cannot be used** with a searched period, because orbits are not fixed points of one large step.

**Equations.** Write the model as $M\,\partial_t x = -L x + N(x)$, with $L$ the linear terms treated implicitly and $N$ the terms treated explicitly. One step gives

$$x^{+} - x = (M + \Delta t\, L)^{-1}\, \Delta t\, \left[N(x) - L x\right].$$

The bracket is the steady residual, so $x^{+} = x$ exactly when $x$ is an equilibrium. The factor in front is the inverse of the linear (Stokes) operator, applied by Dedalus at the cost of one time step: this is Tuckerman's Stokes preconditioning.

**Example**

```python
solver = ECSSolver(model, {'stokes_precond_dt': 1.0, 'stokes_krylov_dim': 200, 'gmres_rel_tol': 1e-3})
```

**What the solver does**

1. Newton–GMRES on $x^{+} - x = 0$, with at most `stokes_krylov_dim` vectors per step.
2. When this residual is below `tol`, the usual residual over $T_p$ is computed. Only that one decides whether the solution is accepted.
3. If GMRES does not reach its tolerance within `stokes_krylov_dim` vectors, or the residual over $T_p$ stops decreasing, the solve continues with the ordinary flow map and a warning is logged.

**Measured**

| Case | One step | Flow map |
|---|---|---|
| Salt finger, 128×128 | converged to 1e-10 in 62 s | residual 6e-5 after 1634 s (stopped) |
| Fraser's salt-finger model, 128×128 | converged to 1e-10 in 75 s | not measured |
| Thermohaline shear, 384×64 | not converged after 18 Newton steps | converges |

### Traveling waves

**Idea.** A wave moves, so it is not a fixed point of one large step. Shifting the result does not repair this, because the step is not accurate in time: after one step from a converged wave and the best possible shift, the mismatch is 0.7 % for $\Delta t = 0.01$ and 42 % for $\Delta t = 0.1$ (salt finger, 64×64). In the frame moving with the wave, however, the wave stands still.

**Equations.** In this frame

$$0 = -L x + N(x) + M\,\frac{a L_z}{T_p}\,\partial_z x,$$

with $a$ the shift over $T_p$ in units of the box length $L_z$, i.e. the same unknown `az` as with the flow map (likewise `ax`, `ay`). One step then gets the additional term

$$\frac{a\,\Delta t}{T_p}\,(M + \Delta t\,L)^{-1} M\,(L_z\,\partial_z x).$$

The equations of the model do not change. The solver obtains $(M + \Delta t\,L)^{-1} M\,g$ by one step from $g$ in which the right-hand side of the equations is left out. A GMRES vector therefore costs two steps instead of one. Imposed symmetries act on the result as before.

**Use.** Set `stokes_precond_dt` and call `solve` with `Rxsearch`, `Rysearch` or `Rzsearch` as usual. A poor guess of the shift is enough (0 worked in the test below), because the residual is linear in it.

**When a wave is accepted.** The flow map moves a wave with a time error of order `init_dt`², which the one-step solution does not have. The residual over $T_p$ of a converged wave therefore stops at this error, well above `tol`. The solver repeats the flow map with half the time step:

- If the residual falls to less than half (second order: a quarter), the wave is accepted, and the residual reported is that of the one-step equation.
- Otherwise the solve continues as for equilibria.

The stability of an accepted wave has the same time error. For the wave of the table below on a 32×32 grid (`init_dt` 0.002), the unstable growth rates (1.29 to 1.52) agree to 0.03 % with those of the wave converged with the flow map, but one of the two neutral modes is −0.021 instead of 0 (−0.004 with half the time step). Reduce `init_dt` before judging a growth rate that is this small.

**Measured**

| Salt-finger wave (`examples/Lx0.6_TM1`, one process) | Flow map | One step, $\Delta t = 1$ |
|---|---|---|
| 64×64, same parameters | 30 vectors, 31 s | 177 vectors, 13 s |
| 64×64, continuation step $R_\rho$ 40 → 42 | 75 vectors, 64 s | 252 vectors, 14 s |
| 128×128, continuation step $R_\rho$ 40 → 42 | 96 vectors, 431 s | 325 vectors, 50 s |

The times include the acceptance check. $\Delta t$ = 0.1, 1 and 10 give the same wave to all digits shown (speed and norm). The shift of the flow map, −0.24470, differs from that of the one-step method, −0.24461, by the time error of the flow map at `init_dt` 2.3e-3.

**Limit.** The step treats only the terms on the left-hand side of the equations implicitly. A strong linear term on the right-hand side, such as the Coriolis force of fast rotation, makes the method slow or useless (see [rotating convection](rotating_convection.md)).

### Why it stalls when something diffuses slowly

The step inverts $L$, but the transport by the flow of the solution, $u\cdot\nabla$, stays in $N$. For one wave of wavenumber $k$, carried at speed $u$ and diffused with $\kappa$, a large step gives the eigenvalue

$$-1 - i\,\frac{u}{\kappa k},$$

while a perfect preconditioner would give $-1$. The second term is the ratio of advection to diffusion. When it is large, the eigenvalues spread out and GMRES needs many vectors. (This is a picture for a uniform flow, not a proof for the full operator.)

In thermohaline shear, the background shear is not the cause. It depends on $z$ only, so it does not couple the horizontal wavenumbers; it is part of $L$ and is inverted together with the diffusion. The flow $u(x,z)$ of the solution itself couples all wavenumbers and stays in $N$.

The table shows the linear system of one implicit step ($\Delta t = 1$, at most 200 vectors) at one 2-D equilibrium of each model, on small grids (salt finger 64×64, thermohaline shear 128×32). The ratio is that of the rms advection to the rms diffusion of salinity, for a smooth perturbation and the total flow. Only the salt diffusivity is changed between cases of one model, the state is kept.

| Linear system | Advection / diffusion of salinity | Vectors to relative residual 1e-2 |
|---|---|---|
| Thermohaline shear, background shear only (no flow of the solution) | – | 9 |
| Thermohaline shear, $\tau = 1$ | 1.2 | 8 |
| Thermohaline shear, $\tau = 0.1$ | 1.9 | 40 |
| Salt finger, $\tau = 0.01$ | 3 | 44 |
| Thermohaline shear, $\tau = 0.01$ | 6.9 | not reached (0.10 after 200) |
| Thermohaline shear, $\tau = 0.01$, background shear switched off | – | not reached (0.022 after 200) |
| Salt finger, $\tau = 0.001$ | 12 | not reached (0.012 after 200) |

The ratio decides, not the model: salt fingers with a small enough $\tau$ stall as well. The flow map does not have this limit, because it follows the advection with small steps instead of inverting it. The test has not been repeated on production grids or in 3-D.

## 2. Advection–diffusion preconditioning (`advdiff_precond`)

**Idea.** Stokes preconditioning stalls because it ignores how the flow carries a slowly diffusing scalar, such as salt. This missing part is known, so we can invert it too. With `advdiff_precond=True`, every GMRES vector also passes through a solve of that scalar's equation *with* the flow of the current state.

- **It helps** when a scalar diffuses more slowly than momentum: salinity, or temperature at high $Pr$.
- **It does not help** when the velocity is as slow as the scalar (temperature at $Pr = 1$). At high $Ra$ it then makes things worse.
- **It costs** a matrix factorisation per Newton step, and memory on rank 0 (the first process). In 3-D, [impose all symmetries](#in-3-d-impose-all-symmetries).

**Equations.** Let $v$ be the GMRES vector with velocity part $v_u$ and salinity part $v_s$, $U$ the background flow, $u$ and $s$ the velocity and salinity of the current state. The preconditioner solves

$$\Delta t\,\left[\kappa\nabla^2 - (U+u)\cdot\nabla\right] z_s = \left[1 - \Delta t\,(\kappa\nabla^2 - U\cdot\nabla)\right] v_s - \Delta t\; v_u\cdot\nabla s ,$$

and leaves the other fields alone ($z = -v$). The left-hand side becomes a sparse matrix on the grid (third-order upwind differences), factorised once per Newton step. The differences are less accurate than the spectral model, but they only steer GMRES: the solution does not change.

**Example**

```python
solver = ECSSolver(model, {'stokes_precond_dt': 10.0, 'advdiff_precond': True, 'gmres_rel_tol': 1e-3, 'krylov_recycle': 400})
solver.sigma = [...]        # every symmetry of the solution, see above
```

`krylov_recycle` ([section 3](#3-krylov-subspace-recycling-krylov_recycle)) can be added: the stored vectors treat the part of $v$ they cover, the advection–diffusion solve the rest. It helps for equilibria, not for the traveling wave. It needs memory on rank 0: the first 3-D run below peaked at 17 GB, nearly all of it for the GMRES vectors, so choose a smaller number on finer grids.

### Measured with salinity

**2-D.** GMRES vectors of a whole Newton solve (parameter step of 5 %, all symmetries, tolerance 1e-9, one process):

| Case | `stokes_precond_dt` alone | with `advdiff_precond` | and `krylov_recycle` 400 |
|---|---|---|---|
| Thermohaline shear, equilibrium, 96×24 | not finished in 90 s | 338 (25 s) | 173 (18 s) |
| Thermohaline shear, equilibrium, 384×64 | not converged | 218 (103 s) | 166 (88 s) |
| Salt finger, equilibrium, 64×64 | 280 (25 s) | 72 (8 s) | 48 (6 s) |
| Salt finger, equilibrium, 128×128 | 280 (55 s) | 53 (17 s) | 36 (14 s) |
| Salt finger, traveling wave, 64×64 | 124 (37 s) | 75 (28 s) | 124 (30 s) |

**3-D** (thermohaline shear, 128×16×48, Ri 20.29 → 20.54, same start; other jobs were running on the machine):

| Method | Processes | Symmetries imposed | Vectors | Residual over $T_p = 0.5$ | Time |
|---|---|---|---|---|---|
| Flow map, `krylov_recycle` | 8 | 1 | 215 | 1.1e-10 | 14,632 s |
| `stokes_precond_dt` 10, `advdiff_precond`, `krylov_recycle` 400, `gmres_rel_tol` 1e-2 | 4 | 8 | 1246 | 3.4e-11 | 1,950 s |

The two solutions differ by 1.0e-9 relative to their norm (both centered in $x$ and projected on the eight symmetries).

**Full 3-D grid** (thermohaline shear, 128×64×48, 1,966,080 unknowns, Ri 21.685; cluster, 8 processes; both from the same 128×16×48 solution interpolated in $y$, `gmres_rel_tol` 1e-2):

| Method | Symmetries imposed | Newton steps | Residual over $T_p = 0.5$ | Time |
|---|---|---|---|---|
| Flow map, `krylov_recycle` 100 | 1 | 5 | 1.2e-10 | 12.2 h |
| `stokes_precond_dt` 10, `advdiff_precond`, `krylov_recycle` 400, `stokes_krylov_dim` 600 | 8 | 5 | 1.0e-10 | 4.0 h |

The one-step solve was 3 times faster, partly thanks to the symmetries, which it needs. It took 102.5 GB on rank 0. With `krylov_recycle` 100 and `stokes_krylov_dim` 300 it did not finish on its own: it fell back to the flow map and took 8.5 h. The one-step solutions agree with a third, independent flow-map solve to 5e-9 of their norm.

### In 3-D, impose all symmetries

They do two things:

1. **Without them the solve stalls.** With only the $y$ mirror of the 3-D equilibrium imposed, the residual stopped at 2e-7.
2. **They reduce the factorisation**, because the salinity is only needed at one grid point per symmetry orbit (the set of points that the symmetries map onto each other).

With the eight symmetries of that equilibrium:

| Grid | Unknowns | Factorisation | Factors |
|---|---|---|---|
| 128×16×48 | 13,823 of 98,304 | 4 s | 0.17 GB |
| 128×64×48 | 50,687 of 393,216 | 93 s | 1.7 GB |

Without symmetries, 64×32×24 (49,152 unknowns) already takes 67 s and 1.4 GB, and the time grows with about the square of the number of unknowns. The factorisation and its use run on rank 0 only; more processes speed up the time steps, not this part.

### Other slow scalars, and walls

The same solve works for any scalar that the flow carries and that diffuses slowly, in a periodic box or between walls in $z$ (Chebyshev; DECS takes the matching differences from the model, there is nothing to set). The model names its slow scalars and their diffusivities: salinity in the double-diffusive models, temperature in `BoundedQuasiStaticMagnetoConvection`. For your own model see [New problems](new_problem.md#slowly-diffusing-scalars).

**Measured in 2-D.** Steady rolls of Rayleigh–Bénard convection between walls (`BoundedQuasiStaticMagnetoConvection` with $Q = 0$, $L_x = 2\sqrt2$), temperature as the slow scalar. GMRES vectors of a whole Newton solve, each roll started from the one at the next lower $Ra$:

| $Pr$, walls, grid | $Ra$ | `stokes_precond_dt` alone | with `advdiff_precond` |
|---|---|---|---|
| 100, stress-free, 64×32 | $10^4$ | 123 | 49 |
| 100, stress-free, 64×32 | $10^5$ | 467 | 255 |
| 7, no-slip, 64×48 | $10^4$ | 76 | 35 |
| 7, no-slip, 64×48 | $5\times10^4$ | 171 | 93 |
| 1, stress-free, 64×32 | $10^4$ | 140 | 117 |
| 1, stress-free, 64×32 | $10^5$ | 524 | 751 |

The rolls with and without the solve agree to 1e-10. It pays when the scalar diffuses more slowly than momentum (high $Pr$). At $Pr = 1$ the velocity is as slow as the temperature, and its advection is still left to GMRES.

**Measured in 3-D.** Steady square cells ($L_x = L_y = 2\sqrt2$) with all their symmetries imposed (`stokes_precond_dt` 0.1 diffusion times, `gmres_rel_tol` 1e-3):

| $Pr$, walls, grid | $Ra$ | `stokes_precond_dt` alone | with `advdiff_precond` |
|---|---|---|---|
| 100, stress-free, 32×32×24 | $10^4$ | 235 | 115 |
| 100, stress-free, 32×32×24 | $2\times10^4$ | 539 | 285 |
| 7, stress-free, 32×32×24 | $10^4$ | 239 | 123 |
| 7, stress-free, 32×32×24 | $2\times10^4$ | 513 | 317 |
| 7, stress-free, 48×48×32 | $10^4$ | 239 | 121 |
| 7, no-slip, 32×32×24 | $1.05\times10^4$ | 112 | 58 |
| 1, stress-free, 32×32×24 | $10^4$ | 257 | 239 |
| 1, stress-free, 32×32×24 | $2\times10^4$ | 521 | 589 |

The cells with and without the solve agree to 4e-10. On these small grids the time gains less than the vectors: at $Ra = 10^4$, two solves of each kind on a shared machine took 47–80 s without and 40–51 s with it at $Pr = 7$ and 100, and it gained nothing at $Pr = 1$. With one mirror symmetry only ($Pr = 7$, $Ra = 10^4$), GMRES did not converge in 200 vectors without the solve; with it Newton converged, in 847 vectors.

### Limits

- The model must name its slow scalars, and they must be zero on the walls.
- Between walls it has been tested on thermal convection only, in 3-D up to 48×48×32.
- The symmetries must map grid points to grid points: center the state so that their shifts are 0 or 1/2.
- In the double-diffusive models only salinity gets this solve; temperature diffuses fast enough in the cases tested.

## 3. Krylov subspace recycling (`krylov_recycle`)

**Idea.** During a Newton step, GMRES tries a set of directions and learns, by one flow map each, how the flow responds to them. Normally this knowledge is thrown away. But the next Newton step starts from almost the same state, so the responses are almost the same. We keep them and use them as a preconditioner. That costs memory, but no flow map.

- **It helps** every solution type and model, from the second Newton step on.
- **It does not help** in the first Newton step, or without a GMRES tolerance (see below).

**Equations.** For a direction $z_i$ the flow map gives the image $w_i = J z_i$ with $J = DG - I$. Put the pairs in the columns of $Z$ and $W = J Z$. The preconditioner is

$$M^{-1} v = Z\,W^{+} v \;-\; \left(v - W W^{+} v\right),$$

where $W^{+}$ is the pseudo-inverse of $W$. It splits $v$ into two parts:

- **the part inside the span of $W$**, $W W^{+} v$: a combination of known images, so the direction that produces it is known: $Z W^{+} v$. This is $J^{-1}$, up to the change of $J$ since the pairs were computed.
- **the rest**: most other directions decay over $T_p$, so $DG \approx 0$ and $J \approx -I$ there, whose inverse is $-I$.

The slow directions, which make GMRES need many vectors, are the ones it found in the previous steps and are in $W$. The new solve has to find only what changed.

**Example**

```python
solver = ECSSolver(model, {'krylov_recycle': 100, 'gmres_rel_tol': 1e-3, 'krylov_dim': 80, 'krylov_dim_min': 1})
```

**Set `gmres_rel_tol`** and a small `krylov_dim_min`. Without a tolerance GMRES uses all `krylov_dim` vectors: the step is then more accurate, not cheaper.

**What the solver does**

1. First Newton step: ordinary GMRES. Its vectors and images are stored.
2. Later steps: each new GMRES vector $q$ is replaced by $M^{-1} q$, orthonormalised against the earlier ones, and one flow map gives its image under the *current* Jacobian (flexible GMRES).
3. The new pairs are added. At most `krylov_recycle` pairs are kept, the latest ones.

The residual that GMRES reports is that of the current Jacobian, so an outdated pair can cost extra vectors but cannot give a wrong step. The trust region works as before, because the step is still written in an orthonormal basis.

**Measured** (GMRES vectors in each Newton step, `gmres_rel_tol` 1e-3, 100 pairs; both runs of a case at the same time on the same machine, same solution to all digits printed):

| Case | Without reuse | With reuse | Vectors | Time |
|---|---|---|---|---|
| Thermohaline shear, equilibrium, 192×32 | 14, 17, 18, 19 | 14, 12, 7, 8 | 68 → 41 | 491 → 322 s |
| Salt finger, periodic orbit, 64×64 | 9, 13, 12 | 9, 7, 6 | 34 → 22 | 302 → 225 s |
| Salt finger, traveling wave, 64×64 | 11, 20 | 11, 5 | 31 → 16 | 376 → 248 s |

**Limits**

- **Memory.** Rank 0 holds two GMRES bases instead of one, plus two vectors per pair (four for a moment, while new pairs are added). With `krylov_dim` 80 and 100 pairs this is about 560 vectors instead of 81: 8.8 GB instead of 1.3 GB for a 128×64×48 thermohaline-shear state.
- A separate `solve` starts without pairs. In a continuation they stay, see below.

### Along a branch

Use it in every continuation. Two neighbouring points of a branch have almost the same Jacobian, so `Continuation` keeps the pairs: each point starts with those of the last one. This works with the flow map, with `stokes_precond_dt` alone, and with `advdiff_precond`.

**Measured:** the equilibrium EQ7 of plane Couette flow ($Re = 400$) with stable stratification, 32×32×35, 8 processes, solved at $Ri = 10^{-4}$, 0.01 and 0.02, each from the one before. Time steps (each GMRES vector costs one) and time of all three solves:

| Scalar | Options | Without recycling | `krylov_recycle` 100 | 200 | 400 |
|---|---|---|---|---|---|
| one, $Pr = 1$ | `stokes_precond_dt` 2 | 832 steps, 126 s | 412, 115 s | 380, 101 s | – |
| one, $Pr = 30$ | also `advdiff_precond` | 3227 steps, 598 s | 1484, 271 s | 773, 166 s | 701, 221 s |
| two, $Pr$ = 7 and 30 | also `advdiff_precond` | 1757 steps | 971 | 676 | 597 |

Without `advdiff_precond` the two cases with slow scalars did not finish in 20 minutes.

The solutions agree to all digits printed (dissipation, 7 digits). The times come from a shared cluster and vary with the load of the node, so compare the counts first. Fewer pairs cost less memory and less work on rank 0, but save fewer steps. Not measured yet: traveling waves.

**Accuracy of the images.** The images are finite differences, $w = [G(x + \epsilon z) - G(x)]/\epsilon - z$, so their quality depends on the step: too small, and round-off dominates; too large, and curvature does. By default the step is $10^{-7}\,\|x\|$, which had the smallest error in all three cases measured:

| Relative error of $DG\,v$ for a step of | $10^{-9}\,\Vert x\Vert$ | $10^{-8}\,\Vert x\Vert$ | $10^{-7}\,\Vert x\Vert$ | $10^{-6}\,\Vert x\Vert$ | $10^{-5}\,\Vert x\Vert$ |
|---|---|---|---|---|---|
| Thermohaline shear, equilibrium, 192×32 | 2.6e-5 | 1.7e-6 | 2.0e-7 | 2.0e-6 | 2.0e-5 |
| Salt finger, traveling wave, 64×64 | 3.2e-6 | 2.6e-7 | 7.6e-8 | 7.6e-7 | 7.6e-6 |
| Salt finger, periodic orbit, 64×64 | 4.3e-6 | 3.1e-7 | 3.1e-7 | 3.1e-6 | 3.1e-5 |

A number given for `eps_x` is used as it is, so an old script with `eps_x=1e-7` or `1e-6` keeps a step that is usually too small; remove the option to use the automatic one.

## 4. Two-grid preconditioning of the stability (`stability_method='two-grid'`)

**Idea.** The growth rates come from the eigenvalues of $DG$, the multipliers $\mu = e^{\lambda T_p}$. When many modes are slow, their multipliers crowd near 1. Arnoldi then needs many vectors to separate them, each one a flow map on the fine grid. But slow modes are mostly large-scale, so a coarser grid already describes them well, at a fraction of the cost. The coarse grid is used to *find* the modes and to *correct* them; the fine grid is used only to *measure* the error.

- **It helps** every solution type and model when many slow modes crowd together.
- **It does not help** when the leading modes are well separated, or the fine grid is small: plain Arnoldi is then faster.

**Equations.** Let $R$ truncate a fine state to the coarse grid, $P$ pad it back with zeros, and $DG_c$ be the return-map derivative on the coarse grid. For a mode estimate $(\mu, u)$ with $\|u\| = 1$, the error is measured by one fine flow map,

$$\rho = DG\,u - \mu\,u,$$

and the correction needs $(DG - \mu)^{-1}\rho$, which is approximated by

$$M^{-1} v = P\,(DG_c - \mu)^{-1} R\,v \;-\; \frac{1}{\mu}\left(v - P R\,v\right).$$

The first term treats the large scales on the coarse grid. The second treats the scales that the coarse grid does not have: they decay over $T_p$, so $DG \approx 0$ and $(DG - \mu)^{-1} \approx -1/\mu$.

**Example**

```python
solver = ECSSolver(model, {'computeStability': True, 'projectNeutralDrift': True,
                           'stability_method': 'two-grid', 'coarse_sizes': 1/2,
                           'Neigen': 40, 'arnoldi_tol': 1e-5, 'arnoldi_nconv': 3})
```

**What the solver does**

1. **Coarse grid:** Arnoldi for the leading modes. The basis is kept.
2. **Transfer:** the leading modes are moved to the fine grid and span the first subspace $V$.
3. **Measure:** the best approximations $(\mu, u)$ in $V$ and their fine-grid residuals $\rho$ (Rayleigh–Ritz).
4. **Correct:** for the first mode that has not converged, $V$ is extended by the correction $-M^{-1}\rho$, kept orthogonal to the leading modes (Jacobi–Davidson form). This takes one fine flow map, two for a complex mode, and a few coarse ones.
5. Back to 3 until the `arnoldi_nconv` leading modes have relative residual $\|\rho\|/|\mu|$ below `arnoldi_tol`.

Only the return map is used, so equilibria, traveling waves and (relative) periodic orbits are treated alike: a shift or a period is part of $G$ on both grids. With `projectNeutralDrift` the neutral directions are removed on both grids.

**Choosing the coarse grid.** `coarse_sizes` is a fraction of the points in each direction (default 1/2; a direction with 16 points or fewer is kept) or a grid such as `(128, 32)`. The best choice is the coarsest grid that still resolves the leading modes: a finer one needs fewer fine flow maps but makes the coarse work dearer. Its time step follows from the CFL number of the fine grid unless `coarse_dt` is given. On the case measured below, 1/2 and 1/3 took the same time (15 fine and 109 coarse flow maps against 22 and 138), but the leading modes of the 1/3 grid were much less accurate.

**Measured** (thermohaline shear, equilibrium at Ri = 10.5, 384×64, coarse grid 128×32 with `coarse_dt` 4e-3, $T_p = 1$, three leading modes to 1e-5, 3 MPI ranks, both runs at the same time on the same machine):

| | Fine flow maps | Time | Leading growth rates |
|---|---|---|---|
| `'arnoldi'` | 79 | 2715 s | +0.013813, −0.006975, −0.012094 |
| `'two-grid'` | 16 | 918 s | +0.013814, −0.006974, −0.012094 |

For the periodic orbit [Lx0.8_PO3](../examples/Lx0.8_PO3) (128×128, coarse grid 64×64) three modes converged to 1e-5 in 9 fine flow maps. On a 48×24 grid, where the leading modes are well separated, `'two-grid'` was about twice as slow as `'arnoldi'`.

### In a continuation

**Idea.** The coarse grid only decides how fast the iteration converges, not the result. So the coarse basis of one point can be used at the next point as it is, and step 1 is skipped. Set `arnoldi_warm_start=True`:

- $V$ starts from the modes of the previous point. The $2\times$`arnoldi_nconv` leading coarse modes (at least 6) are measured again at the new point, and a leading one that $V$ does not contain is added, so that a mode that has become unstable is not overlooked.
- New coarse vectors are still added when a correction needs them. When the basis has more than `coarse_krylov` vectors, only the slowest modes are kept.
- The basis is built anew if an analysis did not converge, needed more than 1.5 times the fine flow maps of the analysis that built the basis, or if $T_p$ changed by more than 10 %.

The basis stays in the memory of rank 0 between two points.

**Measured.** Fine / coarse flow maps and time for three points of the thermohaline-shear equilibrium (192×48, coarse grid 128×32, $T_p = 0.5$, three modes to 1e-5, one process, on a busy machine), `arnoldi_warm_start` on in both columns:

| Ri | Only the modes kept | Modes and coarse basis kept |
|---|---|---|
| 10.0 (first point) | 18 / 180, 650 s | 18 / 180, 681 s |
| 10.1 | 18 / 131, 449 s | 22 / 47, 295 s |
| 10.2 | 23 / 139, 455 s | 18 / 32, 223 s |

Over eight points of a salt-finger equilibrium (1 % steps of $R_\rho$) the coarse maps stayed at 12 to 26 per point instead of 44 to 55, and the fine ones at 12 to 15 instead of 15 to 17. Only coarse maps are saved, so the gain is smaller when a fine map costs many coarse ones, or when the modes are well separated and the coarse stage is short. A growth rate that occurs twice because of a symmetry is usually found once from a random start, and may appear twice here: allow for this in `arnoldi_nconv`.

### Limits of the method

- The rates are those of the fine grid, whatever the coarse grid. But a mode that does not exist on the coarse grid can be *missed*: check important points with `'arnoldi'`.
- For long or strongly unstable orbits the coarse orbit drifts away from the fine one, and the corrections become poor.
- Only the `arnoldi_nconv` leading modes are converged. The other values in the output are rough estimates; see `residual.mtx`.

## 5. Stokes-preconditioned eigenvalue solver (`stability_method='stokes'`, experimental)

**Idea.** For an equilibrium the growth rates also follow from the steady equations, without any simulation. As in [section 1](#1-stokes-preconditioning-stokes_precond_dt), one large implicit time step replaces the flow map, here in the eigenvalue problem. It is not recommended in general; the reasons are [below](#why-it-is-not-recommended-in-general).

**Equations.** With the implicit step $S$ of section 1, $J v = DS(x)\,v - v$ and $C v = \Delta t\,(M + \Delta t L)^{-1} M v$, the modes satisfy

$$J u = \lambda\, C u ,$$

and each product costs one time step instead of one flow map.

**Example**

```python
solver = ECSSolver(model, {'computeStability': True, 'stability_method': 'stokes',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True,      # as in the Newton solve
                           'coarse_sizes': 1/2, 'arnoldi_nconv': 3})
```

**What the solver does**

1. **Coarse grid.** Arnoldi on `coarse_sizes` gives the `arnoldi_nconv` leading modes. This step decides which $\lambda$ to look for: the steady equations alone favour the $\lambda$ nearest zero, and can miss a growing mode that oscillates fast.
2. **Full grid.** All modes are refined together. Each round adds the residuals $J u - \lambda C u$, preconditioned with the advection–diffusion solve if `advdiff_precond` is on, to one basis that is never discarded, until they are below $2\times10^{-5}$ (at most 500 vectors, two time steps each).
3. **Check.** One flow map per real mode, two per complex pair. `residual.mtx` holds these flow-map residuals.

**Measured** (one process, three leading modes; time of the whole analysis):

| Equilibrium | Full-grid time steps | Time | Growth rates |
|---|---|---|---|
| salt finger 64×64, Rρ = 40, coarse 32×32 | 186 | 21 s (`'two-grid'`: 43 s, `'arnoldi'`: 64 s) | +5.3883, +0.8163 ± 9.8663i |
| thermohaline shear 64×32, Ri = 10, coarse 48×24 | 520 | 34 s | +0.026335, −0.006946, −0.007833 |

### Why it is not recommended in general

- A mode that the coarse grid misses is not found. The log only reminds you, after every run, that this can happen.
- It has been tested on few cases, all in 2-D with salinity.
- In 3-D the advection–diffusion solve is not a good enough preconditioner: buoyancy couples salinity, temperature and the vertical velocity too strongly. 3-D models are refused; use `'two-grid'`.
- Traveling waves, periodic orbits and runs on several processes are refused too.
