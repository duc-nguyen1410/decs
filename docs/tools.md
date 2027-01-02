# Tools

These functions help you around the solver: they find first guesses, read saved simulations and compare states. Import them from `decs.tools`. They need only a model.

| I want to... | Section |
|---|---|
| find the boundary between laminar and turbulent flow | [Edge tracking](#edge-tracking) |
| find a periodic orbit in a running simulation | [Poincaré sections and recurrence search](#poincaré-sections-and-recurrence-search) |
| find guesses in saved snapshots | [Snapshot series](#snapshot-series-recurrences-slow-points-and-visits) |
| find a periodic orbit before the flow has come back | [Periods from a short window](#periods-from-a-short-window) |
| see how a flow approaches a solution and leaves it | [Approach to and escape from an equilibrium](#approach-to-and-escape-from-an-equilibrium) |

## Edge tracking

**Idea.** At some parameters a flow can be laminar or turbulent, depending on how it starts. The boundary between the two sets of starting states (the *basins of attraction*) is the **edge of chaos**. A flow that starts exactly on it goes neither way. `EdgeTracker(model, params)` ([edge.py](../decs/tools/edge.py)) follows this boundary by repeated bisection (Skufca, Yorke & Eckhardt 2006).

**Laminar or turbulent?** The cross-flow energy $E_{cf} = \tfrac12\langle w^2\rangle$ (`model.cross_flow_energy(x)`) decides. A state is integrated until $E_{cf} < E_{lo}$ (laminar) or $E_{cf} > E_{hi}$ (turbulent).

```python
from decs.tools import EdgeTracker
tracker = EdgeTracker(model, {'E_lo': 1e-8, 'E_hi': 1e-3, 'T_max': 50.0, 'dt_check': 1.0,
                              'delta_max': 1e-2, 'bisect_tol': 1e-6, 'odir': 'edge/'})
x_edge = tracker.track(x_lam, x_turb, T_track=200.0)
```

**Steps.** Take the line $x_a + \lambda(x_b - x_a)$ from a laminar state $x_a$ to a turbulent state $x_b$. The edge crosses it somewhere.

1. **Bisect**: halve the part of the line that holds the edge, until its two end states are closer than `bisect_tol` (L2 norm `model.l2norm`).
2. **Follow** both states, checking every `dt_check`, until they are further apart than `delta_max` or one leaves $E_{lo} < E_{cf} < E_{hi}$.
3. **Refine**: bisect again between the pair from the last check before that. Repeat until time `T_track`.

| Key | Default | Meaning |
|---|---|---|
| `E_lo`, `E_hi` | required | $E_{cf}$ thresholds of the laminar / turbulent classification; the edge must lie between them |
| `T_max` | required | longest integration to classify one state; still undecided states are classified by $E_{cf}$ against $\sqrt{E_{lo}E_{hi}}$, with a warning |
| `dt_check` | required | time between two checks of the distance while following the edge |
| `delta_max` | required | distance of the two states (L2 norm) that triggers a new bisection |
| `bisect_tol` | required | distance of the two states (L2 norm) at which a bisection stops, below `delta_max` |
| `bisect_in` | `'l2'` | what "halve" means: the middle in the L2 norm of the perturbation $x - x_a$ (`'l2'`) or in its cross-flow energy (`'ecf'`) |
| `check_every` | `10` | classify every this many time steps |
| `odir` | `'./edge/'` | output directory |

**Output** in `odir`: `edge_history.csv` (`t, Ecf, L2norm` of the edge trajectory) and `edge_state` (latest edge state).

**What next.** Once the edge trajectory has settled, its state is a good first guess for `ECSSolver`: an equilibrium, traveling wave or periodic orbit with one unstable direction. Example: [edge_tracking.py](../examples/edge_tracking.py).

## Poincaré sections and recurrence search

**Idea.** A flow that almost comes back to an earlier state may be close to a periodic orbit. To find such moments, we do not compare every state with every other. We compare only the states at which a chosen quantity $g$ passes a fixed value. This is a **Poincaré section** ([poincare.py](../decs/tools/poincare.py)).

1. `PoincareSection` runs the flow and records the *crossings* of $g(x) =$ `level`.
2. `recurrence_search` compares the crossings in pairs. The best pairs are first guesses for `ECSSolver`.

```python
from decs.tools import PoincareSection, recurrence_search
section = PoincareSection(model, lambda m: m.cross_flow_energy(), level=E_mean, direction=1)
crossings = section.run(x0, T=50.0, odir='section/')      # [{'t', 'x', 'g'}, ...]
best = recurrence_search(model, [c['x'] for c in crossings], [c['t'] for c in crossings],
                         shift_axes=('x',), T_max=5.0)       # RPO drifting in x
r = best[0]
solver.solve(x0=crossings[r['i']]['x'], Tsearch=True, Rxsearch=True, Tp=r['Tp'], ax=r['ax'])
```

[Finding periodic orbits from turbulence](finding_po_rpo.md) goes through the whole workflow, from a turbulent run to converged orbits.

### `PoincareSection(model, observable, level, direction)`

| Argument | Default | Meaning |
|---|---|---|
| `observable` | required | the quantity $g$: `function(model) -> float` of the **current** state. It runs between time steps, so it must not change the layout of `model.fields`: evaluate on field copies, as `cross_flow_energy()` and `current_state()` do (`get_state()` is not safe there) |
| `level` | `0.0` | the section is $g =$ `level` |
| `direction` | `+1` | count a crossing when $g$ increases (`+1`), decreases (`-1`) or both (`0`) |
| `check_every` | `1` | test for a crossing every this many time steps |
| `refine`, `tol`, `max_refine` | `True`, `1e-10`, `20` | refine crossings to $\lvert g - \text{level}\rvert \le$ `tol` $\cdot\max(\lvert\text{level}\rvert, \lvert\Delta g\rvert)$; `refine=False` interpolates linearly between the two steps |

A crossing lies between two time steps. To refine it, DECS integrates again from the last state before the crossing and adjusts the time until $g$ equals `level` (*regula falsi*).

`run(x0, T, max_crossings=None, odir=None)` integrates up to `T`, or until `max_crossings`. It returns the crossings as dicts `{'t', 'x', 'g'}`. With `odir` it also writes:

- `crossings.csv` with the columns `i` (crossing index), `t` (time from the start of this `run`) and `g` (the observable at the crossing, equal to `level` to the tolerance). An example file is explained in [Finding periodic orbits from turbulence](finding_po_rpo.md#output-files).
- the state of crossing `i` as `crossing_<i>` (format `ext`).

The state at the end of the run is `section.final_state`. Do not use the state of the model itself: it has moved to the last crossing refinement.

### `recurrence_search(model, states, times, shift_axes=(), T_min=0, T_max=inf, n_best=5)`

It returns the `n_best` pairs $j > i$ with the smallest distance

$$d_{ij} = \min_{a} \frac{\lVert S(a)\,x_j - x_i\rVert}{\lVert x_i\rVert},\qquad S(a) f(x) = f(x + a L),$$

as dicts with `i`, `j`, `Tp` $= t_j - t_i$, `distance` and the shifts (`ax`, `az`, ...). $S(a)$ shifts as in `ECSSolver`, so `Tp` and the shifts are its starting values directly.

- **Shifts.** `shift_axes` lists the periodic directions in which the flow may have drifted; `()` compares without shifts (periodic orbits). The best shift by whole grid points is found with an FFT and then refined between grid points; `distance` is the distance at the refined shift.
- **Bound the search with `T_max`.** Every multiple of a period is a recurrence too.
- **Symmetric orbits** can cross the section several times per period (e.g. twice for PO3, whose Ecf has period $T_p/2$). The search still finds the true period.
- **One pair only:** `shifted_distance(model, x, y, shift_axes)`.

## Snapshot series: recurrences, slow points and visits

**Idea.** A simulation that has saved snapshots (`model.set_snapshots`, as in [simulate.py](../examples/simulate.py)) gives guesses without running it again ([timeseries.py](../decs/tools/timeseries.py)). Three questions help:

- When does the flow **come back** close to an earlier snapshot? Guess for a periodic orbit.
- When does it **hardly change**? Guess for an equilibrium or a traveling wave.
- When does it **visit** a solution that we already know?

```python
from decs.tools import load_snapshots, lag_distances, recurrences, slow_points, reference_distances, reflections
T, X = load_snapshots(model, 'run/snapshots', (20, 300))       # X[i].ravel() is a state vector
dist, shifts = lag_distances(model, X, max_lag=50, shift_axes=('x', 'z'))
returns = recurrences(T, dist, shifts, leave=0.5)              # [{'t', 'Tp', 'ax', 'az', 'distance', ...}]
slow = slow_points(T, dist, shifts)                            # [{'t', 'speed', 'ax', 'az', ...}]
d = reference_distances(model, X, [model.apply_symmetry(x_sol, s) for s in reflections(model)], ('x', 'z'))
```

[snapshot_analysis.py](../examples/snapshot_analysis.py) is a complete example: it finds the period and shift of RPO2 from its own snapshots.

| Function | Returns |
|---|---|
| `load_snapshots(model, folder, t_range, dtype=float32)` | times and states of the files `<name>_s<k>.h5` in `folder` (numeric order), the tasks named after `model.fields`; `load_snapshot(model, folder, t, tol)` gives the state vector nearest to `t` |
| `lag_distances(model, X, max_lag, shift_axes)` | `dist[i, L]` $= \min_a \lVert S(a)\,x_{i+L} - x_i\rVert / \lVert x_i\rVert$ and the shifts, in the `ECSSolver` convention |
| `recurrences(T, dist, shifts, leave, n_best, exclude)` | returns: lags where `dist` has a local minimum after it first rose above `leave` (so neighbouring snapshots and slow passages do not count), best first, at least `exclude = (di, dL)` apart; `Tp` and the shifts are starting values for `solve` |
| `slow_points(T, dist, shifts, n, min_separation)` | the snapshots that change least per snapshot interval (drift removed): equilibrium guesses, or travelling waves with speed shift $\cdot L/\Delta t$ |
| `reference_distances(model, X, refs, shift_axes)` | distance of every snapshot to the nearest of the states `refs` (e.g. a solution and its reflections): when the flow visits it |

**Speed.** All snapshots are compared at once with batched FFTs, so thousands of snapshots take minutes. The pairwise `recurrence_search` is meant for tens of section crossings.

**Accuracy.**

- The best shift is refined between grid points (Newton on the Fourier series of the correlation). A grid shift alone would leave a floor of order (grid spacing) × gradient, about $3\times10^{-2}$ for WF at 128².
- Distances are accurate to the square root of round-off, since $\lVert x - y\rVert^2$ is computed as $\lVert x\rVert^2 + \lVert y\rVert^2 - 2C$: about $10^{-4}$ (relative) with the default float32 states, $10^{-8}$ with `dtype=np.float64`.
- The period is known only to within a snapshot interval; Newton refines it.
- Every multiple of a period recurs too, so bound `max_lag`.

**One state only.** To compare one state with known solutions, up to reflections and shifts, use `symmetry_distance(model, x, y)` or `nearest_solution(model, x, catalogue)` ([symmetry_search.py](../decs/tools/symmetry_search.py)).

### Periods from a short window

**Idea.** `recurrences` needs a flow that comes back close to an earlier state. Near an unstable orbit the flow may leave before that. `dmd_periods` ([dmd.py](../decs/tools/dmd.py)) needs only a part of the period. In a short window of snapshots it finds the modes that oscillate, grow or decay (*dynamic mode decomposition*, DMD). Close to a periodic orbit, their frequencies are multiples of $2\pi/T_p$. The method for finding orbits is from [Page & Kerswell, J. Fluid Mech. 886, A28 (2020)](https://doi.org/10.1017/jfm.2019.1074).

```python
from decs.tools import load_snapshots, dmd_periods
T, X = load_snapshots(model, 'run/snapshots', (20, 300))
for g in dmd_periods(model, T, X, window=0.2, shift_axes=('x',)):      # best guess first
    solver.solve(X[g['i']].ravel(), Tsearch=True, Tp=g['Tp'], Rxsearch=True, ax=g['ax'])
```

Each guess is a dict: `'i'` and `'t'` (the snapshot in the middle of the window, from which Newton starts), `'Tp'`, the shifts over one period (`'ax'`, ...) and `'misfit'`. The misfit says how far the rates of the modes are from multiples of the frequency: 0 for an exact orbit.

- **Window:** 0.7 to 1 times the period that you expect, with at least 15 snapshots. Try a few lengths if you do not know the period.
- **Drift:** give the directions in which the flow may drift in `shift_axes`. Each window is then shifted to the best match with its middle snapshot.
- **A jump of half a box:** some orbits, such as RPO2, do not drift but come back shifted by half the box. For them leave `shift_axes` empty; the guess is then the doubled period, without a shift.

**Measured** on the two stored salt-finger orbits. The flow started 5 or 15 % away from the orbit, and Newton started from the best guess (`trust_radius` 5 % of the size of the state, $128^2$ points):

| Orbit | Start | Window | Guess of $T_p$ | Newton converged to |
|---|---|---|---|---|
| PO3, $T_p = 0.2152$ | 5 % away | 0.7 $T_p$ | 0.2081 | PO3 |
| PO3 | 15 % away | 0.7 $T_p$ | 0.2041 | PO3 |
| RPO2, doubled period 0.1476 | 5 % away | 0.7 of the doubled period | 0.1395 | RPO2 |
| RPO2 | 5 % away | 0.9 of the doubled period | 0.1539 | RPO2 |

For RPO2, a window of 0.45 of the doubled period did not work. Set `trust_radius` for the size of your states: with the default of 1, the searches that we let finish had not converged after 15 steps.

## Approach to and escape from an equilibrium

**Idea.** Near an equilibrium the dynamics are linear. The distance of a passing trajectory, plotted on a log scale, therefore follows straight lines $e^{\lambda t}$: in along the weakest stable eigenvalue, out along the leading unstable one (as in Zheng, Tuckerman & Schneider, Fig. 7b, for a periodic orbit near a homoclinic bifurcation).

| Script | What it does |
|---|---|
| [approach_escape.py](../examples/approach_escape.py) | integrates a state with fine sampling |
| [approach_escape_snapshots.py](../examples/approach_escape_snapshots.py) | does the same on stored snapshots |

Both work in three steps:

1. Take the distance to the equilibrium up to shifts and reflections (`reference_distances` with `reflections(model)`). With plain distances, a pass near a shifted copy shows no straight lines.
2. Fit the slopes with `exponential_rate(T, D, (t0, t1))`.
3. Plot them against the eigenvalues from `stability/growthrate.mtx`.

**Example.** The Lx = 0.6 DNS passes within 0.054 of WF (`Lx0.6_WF/dns_t100.5`). The escape follows WF's leading eigenvalue 5.39 only roughly (fit 6.7): at distances 0.1–0.3 the dynamics are already nonlinear. The approach (from distance 1) is nonlinear throughout. With the deviation from WF shrunk 1000 times (`scale = 1e-3`), the escape fits 5.33 over three decades.

**Take care.** Slopes test the eigen-directions only where the distance is small. Check by shrinking the deviation, or by fitting the lowest part of the curve. Complex eigenvalues add oscillations around the line (compare with the real part).
