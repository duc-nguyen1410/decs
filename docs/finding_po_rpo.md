# Finding periodic orbits from turbulence

This guide goes from a turbulent simulation to converged periodic orbits (PO) and relative periodic orbits (RPO, which come back shifted sideways). It is for you if you have a running flow and no first guess. It shows how to use the tools together and which choices matter; [Tools](tools.md) and [ECS solver](ecs_solver.md) list their arguments.

```
turbulent run ──► Poincaré section ──► recurrence search ──► guess (Tp, shift, segments) ──► Newton ──► check
 (attractor)       crossings x_n        best (i, j, Tp, a)     single / multiple shooting
```

| Step | What you do | What you get |
|---|---|---|
| [0](#step-0-set-up-the-model) | set up the model | |
| [1](#step-1-get-onto-the-turbulent-attractor) | run until the flow is fully turbulent | a starting state |
| [2](#step-2-choose-the-section) | choose a quantity to watch, and its level | the section |
| [3](#step-3-run-the-section) | run the flow, record the crossings | a few hundred states |
| [4](#step-4-search-for-near-recurrences) | compare them in pairs | the best near-repeats: state, period, shift |
| [5](#step-5-choose-the-number-of-segments) | estimate how unstable the flow is | the number of segments |
| [6](#step-6-build-the-initial-guess) | build the initial guess | |
| [7](#step-7-converge-with-newton) | run Newton | an orbit |
| [8](#step-8-check-and-catalogue) | check it, compare it with known ones | |

**Status.** Steps 1–5 and 7–8 work with the current code (single and multiple shooting from one crossing state). The improved guesses of step 6, which use several snapshots (spreading the closing defect, averaging several passes), need `solve` to accept user-supplied segments, which it does not yet. Their recipes are given so you know what they do, marked *not yet supported*. Multiple shooting has been verified on converged orbits (PO3, RPO2) but not yet from a rough guess.

**Examples** (run from `examples/`):

| Script | Covers | Run time (one core, 128²) |
|---|---|---|
| [poincare_recurrence.py](../examples/poincare_recurrence.py) | steps 2–4 and 7 on RPO2: section, recurrence search, Newton from the best recurrence | ~20 min |
| [find_po_multishoot.py](../examples/find_po_multishoot.py) | step 7 with multiple shooting (PO3, 3 segments) and Floquet stability | ~25 min |
| [plot_poincare_figure.py](../examples/plot_poincare_figure.py) | the RPO2 figure in step 4 | a few min |

A worked example on a real turbulent run is at the [end of this page](#worked-example-lx--06-salt-finger-dns).

---

| Periodic orbit PO3, $L_x=0.8$ | Relative periodic orbit RPO2, $L_x=0.8$ |
|---|---|
| ![Periodic orbit PO3](media/PO3_Lx0.8.webp) | ![Relative periodic orbit RPO2](media/RPO2_Lx0.8.webp) |

*Two orbits found in this way in salt-finger convection. PO3 repeats itself after one period. RPO2 repeats itself shifted by half the box length.*

## Why this works

Turbulence wanders among unstable solutions. Again and again it passes close to an unstable periodic orbit and follows it for a while. During such a pass the flow almost comes back to an earlier state (up to a shift) after a time $T$. This is a **near-recurrence**. It tells us that an orbit with a period of about $T$ is nearby.

Comparing the states of all time steps would be far too much work. A **Poincaré section** picks out a few of them: the states $x_1, x_2, \dots$ at which a chosen quantity passes a fixed value. Then we compare a few hundred states only, and all of them sit at the same phase of the oscillation.

---

## Step 0. Set up the model

```python
import numpy as np
from decs.physics import SaltFinger
from decs import ECSSolver, MultiShootECSSolver
from decs.tools import PoincareSection, recurrence_search, shifted_distance

params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 1e-4, 'ext': '.nc'}
model = SaltFinger(params=params, sizes=(128, 128), bounds=(0.8, 1.0))
```

- **Resolution.** Use the resolution at which you will converge. Recurrences found at a coarser resolution are fine as rough guesses, but then interpolate and reconverge.
- **Time stepping.** Time steps that adapt to the flow (CFL, `model.use_CFL = True`) are fastest for the long turbulent run. For Newton on PO / RPO the examples use fixed time steps (`use_CFL = False`).

---

## Step 1. Get onto the turbulent attractor

Start from a perturbation (or an earlier turbulent state). The first part of the run, the *transient*, still remembers the start: discard it.

```python
model.set_initial_conditions(mode='random', scale=1e-2)
x = model.get_state()
x = model.flow_map(x, T_transient)        # e.g. a few hundred eddy turnover times
model.save_state('turb/start', x)
```

Watch a quantity such as Ecf or Nu. Continue until its statistics stop drifting.

---

## Step 2. Choose the section

The section is $g(x) = c$, crossed in one direction. You choose the quantity $g$ (the *observable*) and the level $c$. The usual choice for $g$ is the cross-flow energy $E_{cf} = \tfrac12\langle w^2\rangle$, the volume average of the squared vertical velocity (`model.cross_flow_energy()`). Measure $g$ in a short run first, and take its mean as the level:

```python
ecf = lambda m: m.cross_flow_energy()
E = []
model.flow_map(x, T_probe, callback=lambda s: (s.iteration % 10 == 0 and E.append(ecf(model))) and False)
E = np.array(E)
level = E.mean()
```

| Choice | Recommendation | Why |
|---|---|---|
| Observable $g$ | `cross_flow_energy()`, or another volume average | shifts do not change it, so drifting RPOs cross at a well-defined phase |
| `level` | near the mean of $g$ | the flow crosses it often and steeply; near the minimum or maximum it only grazes the section, and the crossings are badly conditioned |
| `direction` | `+1` | one crossing per oscillation; `0` doubles the number |
| `check_every` | `1` | crossings between checks can be missed |

You can use any number computed from the current state, as long as it is evaluated on field copies, because it runs between time steps (see [Tools](tools.md#poincaré-sections-and-recurrence-search)). A hyperplane through a known state, `lambda m: np.dot(m.current_state() - x_ref, n)`, gives a classical linear section.

---

## Step 3. Run the section

Do long runs in chunks. Each chunk saves its crossings, and the next chunk starts where the last one ended.

```python
section = PoincareSection(model, ecf, level=level, direction=+1)
times, states = [], []
t0 = 0.0
for chunk in range(n_chunks):
    crossings = section.run(x, T_chunk, odir=f'turb/section_{chunk}/')
    times += [t0 + c['t'] for c in crossings]
    states += [c['x'] for c in crossings]
    x = section.final_state               # end of the chunk (not model.get_state(): refinement moves it)
    t0 += T_chunk
```

- **How long?** Long enough to see each orbit you care about several times. A useful estimate is a few hundred crossings.
- **Times** are measured from the start of each `run` call. Add the start time `t0` of the chunk, as in the loop above.
- **Precision.** `run` returns the crossings refined to $|g - c| \le 10^{-10}$ (relative).
- **Memory.** `run` keeps every crossing state in memory: about 0.5 MB each for SaltFinger at 128², so a few hundred crossings per chunk are fine.
- **Files.** With `odir` each chunk writes `crossings.csv` and the states `crossing_<i>`, so you can repeat the search of step 4 later without running the flow again.

### Output files

`odir/crossings.csv` has one row per crossing:

| Column | Meaning |
|---|---|
| `i` | index of the crossing; its state is saved as `odir/crossing_<i>` (`.nc` or `.h5`, the model's `ext`) |
| `t` | time of the crossing, from the start of this `run` call |
| `g` | the observable at the crossing; it equals `level` to the refinement tolerance |

For example, the run of [poincare_recurrence.py](../examples/poincare_recurrence.py) on RPO2 writes:

```
i, t, g
0, 7.109716762594008e-02, 4.043179933469560e+01
1, 1.448998198076817e-01, 4.043179933518091e+01
2, 2.187024737543101e-01, 4.043179933487810e+01
```

How to read it:

- **Column `g`** is the section level in every row, the mean Ecf $= 40.4317993\ldots$ of the probe run, to $5 \times 10^{-10}$ ($10^{-11}$ relative). The refinement places each crossing on the section instead of at the nearest time step.
- **The time between crossings** is the period. $0.1448998 - 0.0710972 = 0.0738027$ and $0.2187025 - 0.1448998 = 0.0738027$ agree with the period of RPO2 ($T_p = 0.0738026534$) to $10^{-9}$: one upward crossing per period.
- **The first crossing** is at $t = 0.071$, not 0. The run starts from the stored state, which is not on the section, and Ecf first rises through the level at about $0.96\,T_p$.

On a turbulent run the file has hundreds of rows with irregular intervals. Step 4 finds the near-recurrences among the saved states. To redo that search later, load the states back:

```python
import numpy as np
chunk = 0
t0 = chunk*T_chunk                          # start time of this chunk
rows = np.loadtxt(f'turb/section_{chunk}/crossings.csv', delimiter=',', skiprows=1, ndmin=2)
states = []
for i in rows[:, 0].astype(int):
    model.load_state(f'turb/section_{chunk}/crossing_{i}')
    states.append(model.get_state())
times = t0 + rows[:, 1]
```

---

## Step 4. Search for near-recurrences

Compare all pairs of crossings and keep the closest ones. If the orbit may drift, each pair is compared after the best shift.

```python
best = recurrence_search(model, states, times, shift_axes=('x',), T_min=0.0, T_max=T_max, n_best=20)
for r in best:
    print(r)          # {'i', 'j', 'Tp', 'distance', 'ax'}
```

| Target | `shift_axes` | Notes |
|---|---|---|
| PO | `()` | no shift |
| RPO drifting in x | `('x',)` | returns `ax` |
| RPO drifting in z (periodic z) | `('z',)` | returns `az` |
| drift in both | `('x', 'z')` | returns both |

The distance is $d_{ij} = \min_a \lVert S(a)x_j - x_i\rVert / \lVert x_i\rVert$ with $S(a)f(x) = f(x + aL)$. `ECSSolver` shifts in the same way, so `Tp`, `ax` and `az` are its starting values directly.

**Always set `T_max`.** Every multiple of a period is a recurrence too. Set it to about 1.5 times the longest period of interest. For orbits of different lengths, search several windows (`T_min`, `T_max`).

**What distance is good enough?** Rules of thumb, not guarantees:

| Distance $d$ | Meaning |
|---|---|
| $\sim 10^{-8}$ | a converged orbit |
| $\lesssim 0.05$ | an excellent guess |
| $0.05$–$0.2$ | worth trying (multiple shooting helps most here) |
| $\gtrsim 0.3$ | rarely converges |

**The same orbit appears many times.** Pairs with nearly equal `Tp` and small mutual distance $d(x_i, x_{i'})$ are passes near one orbit. Keep the smallest distance of each group. The other passes are useful for averaging (step 6c).

**Symmetric orbits.** An orbit symmetric over half a period crosses the section twice per period (PO3 does). The search still finds the full period, because the two half-period states differ by the symmetry. To find the half-period relation itself, apply the symmetry before comparing:

```python
from decs.physics import Symmetry
sigma = Symmetry(sx=-1, sz=-1)                        # the suspected symmetry
d, a = shifted_distance(model, states[i], model.apply_symmetry(states[j], sigma), ('x',))
```

If a symmetry is confirmed, impose it in Newton (`solver.sigma`, step 7). It removes neutral directions and usually speeds up convergence.

### Example: RPO2

![Poincaré section and recurrence plot of RPO2](media/poincare_rpo2.png)

This is the converged relative periodic orbit RPO2 (Lx = 0.8, [poincare_recurrence.py](../examples/poincare_recurrence.py)).

- **Left:** the section at the mean of Ecf is crossed upwards once per period (crossings 0.0738027 apart).
- **Right:** the recurrence plot shows the distance between every pair of states along the orbit, with the x-shift removed. The main diagonal is trivial. The dark diagonals at $t_j - t_i = T_p, 2T_p$ are the returns. On a turbulent run, look for short dark streaks instead.
- **The search** on the crossings returns $T_p = 0.073803$ and $a_x = +0.5000$ at distance $10^{-8}$–$10^{-12}$ (round-off, as the orbit is converged).
- **Newton** from that crossing converges to $T_p = 0.0738026534$ in two iterations (residual $1.2 \times 10^{-5} \to 3.4 \times 10^{-9} \to 1.7 \times 10^{-10}$).

**If the flow leaves before it comes back**, there is no near-recurrence to find. [`dmd_periods`](tools.md#periods-from-a-short-window) guesses the period from a part of it, from closely spaced snapshots.

---

## Step 5. Choose the number of segments

Newton changes the initial state and looks at what happens one period later. On an unstable orbit a small change grows by about $e^{\lambda T_p}$ in that time, where $\lambda$ is the largest Lyapunov or Floquet exponent (the growth rate of small disturbances). If this factor is large, the problem becomes hard to solve.

- **$\lambda T_p \lesssim 2$–$3$:** *single shooting* works well. The orbit is computed in one piece.
- **Otherwise:** use *multiple shooting*. Split the period into $m$ segments with

$$m \approx \lceil \lambda T_p / 1.5 \rceil,$$

so that each segment amplifies perturbations by a factor of a few at most. Estimate $\lambda$ from two turbulent trajectories that start close together:

```python
xa = states[i]
v = np.random.default_rng(0).standard_normal(xa.size)
xb = xa + 1e-6*np.linalg.norm(xa)/np.linalg.norm(v)*v
d0, t, dt = np.linalg.norm(xb - xa), 0.0, Tp/20
while np.linalg.norm(xb - xa) < 1e-3*np.linalg.norm(xa):
    xa, xb, t = model.flow_map(xa, dt), model.flow_map(xb, dt), t + dt
lam = np.log(np.linalg.norm(xb - xa)/d0)/t
m = max(1, int(np.ceil(lam*Tp/1.5)))
```

**What more segments cost.** No extra integration per Jacobian-vector product, since the segments cover one period in total. But the unknowns and the Krylov basis grow $m$-fold: `krylov_dim` vectors of $m N$ numbers, about 0.4 GB for $m = 4$ and `krylov_dim = 50` at 128².

---

## Step 6. Build the initial guess

With the current code there is nothing to do here: go on to step 7 with the crossing state (6a). Sections 6b and 6c describe better guesses for the future.

### 6a. Segments from the crossing state (supported)

Pass the crossing state $x_i$, `Tp` and the shift. The solver integrates it to build the segments,

$$x_{k+1} = F^{\tau}(x_k),\qquad \tau = T_p/m,\qquad k = 1, \dots, m-1.$$

These follow the turbulent run itself from $t_i$ to $t_i + (m-1)\tau$ (up to time-stepping differences, as the crossing state is refined). The joins between the segments start at zero. The whole mismatch, about the recurrence distance, is in the closing join $x_1 - \sigma S(a)F^{\tau}(x_m)$.

Multiple shooting helps even with the same guess as single shooting. The segments can move independently, and corrections are amplified over $\tau$, not $T_p$, so Newton gets a better-conditioned problem.

### 6b. Spread the closing defect (*not yet supported*)

With a rough recurrence the closing join carries all the error, $D = x_1 - S(a)\,x(t_j)$. Distribute it over the segments, and every join starts with an error of about $|D|/m$ instead of $|D|$:

$$x_k \leftarrow x(t_i + (k-1)\tau) + \frac{k-1}{m}\, S\!\left(-\tfrac{k-1}{m}a\right) D,\qquad k = 1, \dots, m.$$

The shift $S(-(k-1)a/m)$ moves the correction into the frame of segment $k$, which has drifted by that fraction of $a$. This is a heuristic: it bends the trajectory towards closing but does not follow the flow exactly.

### 6c. Average several passes (*not yet supported*)

The search may find several passes near the same orbit (step 4). Align them at the section, remove the drift with `shifted_distance`, and average the snapshots at each phase $t_i + k\tau$. The random deviations of the individual passes partly cancel, so the average is closer to the orbit than any single pass.

### 6d. Other sources of segments

- Converged segments of a neighbouring parameter value (continuation).
- Converged segments of a coarser grid (interpolated).
- A related orbit. For period doubling: perturb along the critical Floquet vector and use $2m$ segments over two periods.

`Continuation` currently re-splits each predicted point by integrating $x_1$.

---

## Step 7. Converge with Newton

```python
model.use_CFL = False
r = best[0]
solver = MultiShootECSSolver(model, {'n_segments': m, 'tol': 1e-9, 'max_iter': 30,
                                     'trust_radius': 20.0*np.sqrt(m), 'krylov_dim': 50,
                                     'krylov_dim_min': 5, 'computeStability': True,
                                     'odir': f"rpo_T{r['Tp']:.4f}/"})
# solver.sigma = sigma                    # if a symmetry was confirmed in step 4
xi, success, residual, norm, props = solver.solve(x0=states[r['i']], Tsearch=True,
                                                  Rxsearch=True, Tp=r['Tp'], ax=r['ax'])
```

For a PO drop `Rxsearch` and `ax`. With `m = 1` (or `ECSSolver`) this is single shooting.

| Option | Recommendation |
|---|---|
| `n_segments` | from step 5; 1 for short, mildly unstable orbits |
| `trust_radius` | the trust region bounds the whole step over all $m$ segments: scale the single-shooting value by about $\sqrt{m}$ |
| `tol` | `1e-9` as in the examples; the residual adds the mismatches of all segments |
| `krylov_dim` | 50; raise it if the GMRES error stays large |
| `max_iter` | 20–30; from a rough guess the first steps are slow, the last ones fast |

**Signs of trouble:**

| What you see | Likely reason | What to try |
|---|---|---|
| the trust radius shrinks to `trust_radius_min` without progress | the guess is too far away | the next recurrence, more segments, or 6b once available |
| `Tp` drifts to a multiple or a fraction of the guess | another orbit, or the half-period symmetry | check which orbit it is (step 8) |
| the residual stalls around $10^{-4}$–$10^{-6}$ | resolution or time step too coarse | check the spectra, reduce `init_dt` |

---

## Step 8. Check and catalogue

1. **Converged?** Look at `success` and `residual < tol`. `output.log` in `odir` lists every iteration.
2. **Single-shooting check.** Rerun the converged $x_1$ with `ECSSolver`: the initial residual should be at the same level.
3. **Stability.** With `computeStability` the Floquet multipliers are computed on the full period. Count the unstable ones. One unstable direction marks an edge-state candidate.
4. **New or known?** Compare with the solutions you already have, with the shift removed: `shifted_distance(model, x_new, x_known, ('x',))[0] < 1e-6` means the same orbit. Different crossing states of one orbit match only after integrating to the same phase.
5. **Time history.** On convergence the solver saves the solution: one state of the orbit. To also save the flow along the orbit, for videos and averages, see [Export an orbit](#export-an-orbit).

## Export an orbit

DECS can run a converged orbit once more and write what happens along it to files. Choose what to write, before the search:

| Switch | Written to `odir` |
|---|---|
| `model.save_snapshots = True` | `snapshots/`: all fields |
| `model.save_flowproperties = True` | `flowproperties/`: numbers such as `Nu` and the energies |
| `model.save_meanprofiles = True` | `meanprofiles/`: horizontal averages, as functions of $z$ |

The model must have the function that belongs to the switch: `set_snapshots`, `set_flowproperties` or `set_meanprofiles`. The double-diffusive models and magnetoconvection have all three. For your own model, see [Optional parts](new_problem.md#optional-parts).

**An orbit that you found earlier** does not need a new search. Load it and call the same function yourself, with its period and shift from `flow_properties.csv`:

```python
from decs.physics import SaltFinger

params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 1e-4, 'odir': 'RPO2/',
          'save_snapshots': True, 'save_flowproperties': True}
model = SaltFinger(params, sizes=(128, 128), bounds=(0.8, 1.0))
model.load_state('examples/Lx0.8_RPO2/solution')
model.save_time_dependent_solution(model.get_state(), Tp=0.073802653435, ax=0.5)
```

Use the time step with which the orbit converged. With a step three times larger, this example blew up.

**How long it runs.** Without a shift (all shifts below 0.05): two periods, written 100 times. With a shift: until the pattern has moved once through the box, written 200 times. For $a_x = 0.5$ these are also two periods.

**Read the files.** They are HDF5 files of Dedalus, whatever `params['ext']` says (see [the two file formats](ecs_solver.md#the-two-file-formats)). `load_snapshots` reads the states of one period:

```python
from decs.tools import load_snapshots
T, X = load_snapshots(model, 'RPO2/snapshots', (0, 0.0738))   # X[i].ravel() is a state vector
```

**View them in ParaView.** Write each snapshot as a `.nc` file, the default type of `save_state`. ParaView opens the numbered files as one series that you can play:

```python
for i, x in enumerate(X):
    model.save_state(f'frames/orbit_{i:04d}', x.ravel())
```

---

## Cost overview

| Step | Cost |
|---|---|
| Turbulent run with section | the run itself, plus one observable and one state copy per time step, plus a few steps per crossing to refine it |
| Recurrence search | $n^2/2$ comparisons of $n$ crossings, one FFT each with shifts: seconds to minutes for a few hundred crossings |
| Newton | per iteration about `krylov_dim` integrations over one period (any $m$), plus the trust-region trials |

At 128², one period of PO3 ($T_p = 0.215$, $\Delta t = 3 \times 10^{-4}$) takes about 30 s on one core. A Newton iteration with 20–50 Krylov vectors therefore takes 10–25 minutes. Run Newton with MPI on a cluster.

---

## Worked example: Lx = 0.6 salt-finger DNS

This example shows what such a search finds in practice, including what goes wrong. The run is a chaotic DNS of `SaltFinger` (Ra = 1e5, Pr = 7, τ = 0.01, Rρ = 40, Lx = 0.6, 128²) with snapshots written every 0.1 for t = 0–335. Newton has not yet been run on any of the candidates below, so none is a confirmed solution.

The distances, recurrences, slow points and visits come from the snapshot-series tools `lag_distances`, `recurrences`, `slow_points`, `reference_distances` and `nearest_solution` (see [Snapshot series](tools.md#snapshot-series-recurrences-slow-points-and-visits)).

### Check the run first

Ecf grows by a factor 1.3 per snapshot from t ≈ 300.5 and is NaN from t = 303.5: a numerical blow-up. The analysis uses t = 20–298.

### Snapshots alone are too coarse for periodic orbits

Consecutive snapshots differ by 25–90 % in norm, so a stored-snapshot recurrence cannot get much closer than that. The search does find long leave-and-return recurrences (Tp = 2–5), but they all start and end in the same region with random shifts: excursions, not orbits. Periodic orbits need the section at every time step (step 3), on re-runs of chosen windows.

### Slow points give equilibrium and traveling-wave candidates

Near an equilibrium or a traveling wave the flow lingers. There the shift-removed change per snapshot, $\min_a \lVert S(a)x(t+\Delta t) - x(t)\rVert/\lVert x(t)\rVert$, is small, and the drift over $\Delta t$ gives the speed of the wave. The slowest snapshots, grouped when they are within 0.15 of each other up to shifts and reflections, form a few clusters. Comparing them with the known solutions at Lx = 0.6 separates known from new:

![Candidate states from the DNS next to the known WF](media/dns_lx0.6_candidate_states.webp)

- **Cluster 0** is the known equilibrium WF (0.065 away), which validates the method.
- **Clusters 1–3** have the chevron shape of WF but higher Ecf and sharper salinity fronts, 0.19–0.33 from every known solution. They are candidates for a WF-family branch: an equilibrium (cluster 1) and traveling waves in z (clusters 2, 3, with drifts $c_z \approx \pm 0.06$–$0.09$).
- **The quiet episode** (right, own colour scale) is a weak state of different shape.

![Ecf of the DNS and its visits near each candidate](media/dns_lx0.6_candidate_timeline.webp)

![Distance of the DNS to each candidate](media/dns_lx0.6_candidate_distance.webp)

The distance to clusters 0–3 dips at the same times, once per burst of Ecf. They are one region of state space that the flow crosses repeatedly, and which cluster a pass falls into depends on how close it gets. The quiet episodes (t ≈ 92–100, 283–296, Ecf ≈ 0.2–0.4) are each followed by a visit near WF.

### Rank the candidates before running Newton

The relative residual $\lVert x - G(x)\rVert/\lVert x\rVert$ of a candidate over $T_p = 0.2$ costs seconds and compares directly with a known solution:

| Candidate | Relative residual |
|---|---|
| the pass 0.065 from WF | 0.054 |
| cluster 1 (t = 283.1) | 0.071 |
| the best traveling-wave candidate | 0.181 |
| the quiet episodes | 0.45–0.86: too far from an equilibrium or traveling wave |

### The Ecf peak-to-peak map points to periodic orbits

Plot each maximum of Ecf against the next one (reliable at the 0.1 sampling, since Ecf varies slowly):

![Ecf peak-to-peak return map of the DNS](media/dns_lx0.6_ecf_peak_map.webp)

The bursts (Ecf ≈ 1–20) form a structureless cloud. The quiet episodes (Ecf < 1) lie along the diagonal with peak spacing 0.2–0.6 and slowly growing peaks, as a trajectory spiralling away from a weakly unstable oscillation does. These are the windows to re-run with a section at every step, as candidates for a weak periodic orbit.

### Next steps for this run

1. Newton on cluster 1 (equilibrium, from t = 283.1) and on the traveling-wave candidates, with the pass near WF as a control.
2. A fine Poincaré section (steps 2–4) on re-runs of the quiet episodes, then multiple shooting (steps 5–7) on the best recurrences.
