# Parameter continuation

Continuation follows a solution while a parameter of the problem changes, such as the Rayleigh number or the width of the box. Use it when you have one converged solution and want the whole branch. The code is [`decs/ecs_core/continuation.py`](../decs/ecs_core/continuation.py).

A solution at one value of the parameter $\mu$ is a good first guess for a value nearby. So the code changes $\mu$ in small steps and solves again after each one. The solutions found in this way form a curve, the **branch**.

```python
from decs import Continuation

# model and solver as for a single solution, see "ECS solver"
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
model.load_state('solution')     # converged starting solution
cont.run_continuation(mu_start=0.6, dmu=-0.005, n_steps=500, mu_target=0.3)
```

This follows the solution from the width 0.6 down to 0.3. The sign of `dmu` gives the direction.

## What happens in a run

`run_continuation(mu_start, dmu, n_steps=50, mu_target=None)` first solves at `mu_start`, `mu_start + dmu` and `mu_start + 2*dmu`. Then it repeats four steps:

1. **Predict.** Guess the next point of the branch from the last ones.
2. **Adjust the step.** Compute the residual of the guess. If it is above `guess_error_max`, Newton would probably fail: make the step shorter. If it is below `guess_error_min`, the step is needlessly short: make it longer.
3. **Correct.** Solve with `solver.solve` at the predicted $\mu$, starting from the guess. With `'pseudo-arclength'`, $\mu$ is corrected too.
4. **Record.** If Newton converged, save the point. If not, halve the step and try again. If this happens at the smallest step `ds_min`, the run stops with an error.

It stops after `n_steps` points (the first three included), or once $\mu$ reaches or crosses `mu_target`. The files are listed in [Output files](ecs_solver.md#output-files).

## Options

Main options:

| Key | Default | Meaning |
|---|---|---|
| `mu_name` | `'Lx'` | continued parameter: a model parameter (e.g. `'Ra'`) or `'Lx'`, `'Ly'`, `'Lz'`, `'Aspect'` |
| `odir` | `'./'` | output directory |
| `Tsearch`, `Rxsearch`, `Rysearch`, `Rzsearch` | `False` | solution type, as in `solve` |
| `Tp`, `ax`, `ay`, `az` | `1.0`, `0`, `0`, `0` | initial period / shifts |
| `ds_min`, `ds_max` | `1e-4`, `0.01` | step-size bounds (dimensionless arclength) |
| `guess_error_min`, `guess_error_max` | `0.1`, `10` | accepted residual range of a predicted point |

Expert options:

| Key | Default | Meaning |
|---|---|---|
| `continuation_type` | `'arclength'` | how the step is taken: `'arclength'`, `'natural'` ([below](#natural-and-arclength-continuation)) or `'pseudo-arclength'` ([through a fold](#through-a-fold-pseudo-arclength)) |
| `predictor` | `'tangent'` | with `'arclength'` and `'pseudo-arclength'`: `'tangent'` (line through the last 2 points, a secant) or `'quadratic'` (parabola through the last 3 points) |
| `mu_ref` | `1` | smallest scale of $\mu$ in the arclength: changes of $\mu$ are divided by $\max(\lvert\mu\rvert, \lvert\mu_{ref}\rvert)$ |
| `Ndsadjust` | `5` | maximum number of step adjustments per point |

A physical parameter can only be continued if the model stores it as a Dedalus field named `<name>_param` (e.g. `Ra_param`). Geometry parameters rebuild the domain.

## Natural and arclength continuation

These two types differ in how they measure the step $ds$.

- **Natural**: the step is a relative change of $\mu$. The change of $\mu$ is $ds \cdot \max(|\mu|, |\mu_{ref}|)$. This is simple, but near a **fold**, a point where the branch turns back in $\mu$, the solution changes very much for a small change of $\mu$.
- **Arclength**: the step is a distance along the branch, which counts the change of the solution and of $\mu$ together:

$$ds^2 = \left(\frac{\lVert\Delta x\rVert}{\lVert x\rVert}\right)^2 + \left(\frac{\Delta\mu}{\max(|\mu|, |\mu_{ref}|)}\right)^2 .$$

Where the solution changes fast, $\mu$ then changes slowly.

In both types the prediction fixes $\mu$, and Newton corrects only the state and the searched period and shifts.

## Through a fold: pseudo-arclength

Just beyond a fold there is no solution at the predicted $\mu$. Newton then fails, the step is halved, and the run slows down or stops just before the fold. Use `'pseudo-arclength'` there:

```python
cont = Continuation(solver, {'mu_name': 'Ra', 'odir': 'ContRa/', 'Tp': 0.2,
                             'continuation_type': 'pseudo-arclength', 'predictor': 'quadratic'})
```

Now Newton finds $\mu$ too. One more unknown needs one more equation: the new point must lie as far along the predicted direction as the prediction $(x_2, \mu_2)$,

$$t_x \cdot (x - x_2) + t_\mu (\mu - \mu_2) = 0 ,$$

where $t$ is the direction from the last point to the prediction. Newton can therefore move the point only at a right angle to this direction. It can follow the branch where $\mu$ turns back, and it does not slip back to the points that are already known.

The test problem $s_t = \nabla^2 s + \lambda e^s$ has a fold at $\lambda = 3.5138$. In [`tests/test_folds.py`](../tests/test_folds.py) this method follows it to the other part of the branch. With the same settings, `'arclength'` stays just below $\lambda = 3.5$.

In a 3-D flow, EQ7 of stratified plane Couette flow (Re 400, Pr 1, grid 32 x 32 x 35), the first two points beyond the fold at Ri = 0.0577 took 5 and 7 minutes on 8 processes. They differ from an independent computation with Channelflow by less than 6e-6 in Ri, at the same wall shear. From the same start, `'arclength'` had found no point after 17 minutes.

- **Cost.** Each Newton step builds the equations at least twice more, because $\mu$ changes. Far from folds `'arclength'` is enough.
- **Box size.** `'Lx'` and the other sizes work too, but they rebuild the whole domain each time.
- **Target.** With `mu_target`, the run stops at the first crossing. Behind a fold, $\mu$ comes back: choose a target that is not passed on the way to the fold.
- **Not available** with multiple shooting (`MultiShootECSSolver`).
- **Switching.** To use it only near a fold, stop the run and [restart](#restarting-a-continuation) it in the same folder with the other `continuation_type`.

## Restarting a continuation

A continuation that stopped or crashed can be resumed from its output directory. Create the model, solver and `Continuation` exactly as in the original run (same `odir`, `mu_name` and searched parameters), then call `restart_continuation` instead of `run_continuation`:

```python
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
cont.restart_continuation(n_steps=200, mu_target=0.3)   # up to 200 more points
```

`restart_continuation(n_steps=50, mu_target=None)` reloads the converged states of the last three points from their `search-<i>/solution` files and continues numbering at the next `search-<i>`. Here `n_steps` counts new points only.

After every accepted point the continuation writes `odir/continuation_state.json` (step size, branch history and folders). With this file the restart uses the same branch data and step size as an uninterrupted run. Only the trust radius and the start modes of the stability solve begin again from the options. Runs made before this file existed are restarted from `odir/flow_properties.csv` instead, with the step size estimated from the last step, so they continue along the same branch with slightly different step sizes. At least three converged points are needed.
