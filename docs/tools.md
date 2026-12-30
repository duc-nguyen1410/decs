# Tools

Functions around the solver, imported from `tools`. They need only a model.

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
