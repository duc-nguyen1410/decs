# Parameter continuation

Continuation follows a solution while a parameter of the problem changes, such as the Rayleigh number or the width of the box. Use it when you have one converged solution and want the whole branch. The code is [`ecs_core/continuation.py`](../ecs_core/continuation.py).

A solution at one value of the parameter $\mu$ is a good first guess for a value nearby. So the code changes $\mu$ in small steps and solves again after each one. The solutions found in this way form a curve, the **branch**.

```python
from ecs_core import Continuation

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
3. **Correct.** Solve with `solver.solve` at the predicted $\mu$, starting from the guess.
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
| `continuation_type` | `'arclength'` | how the step is measured: `'arclength'` or `'natural'`, see [below](#natural-and-arclength-continuation) |
| `predictor` | `'tangent'` | with `'arclength'`: `'tangent'` (line through the last 2 points, a secant) or `'quadratic'` (parabola through the last 3 points) |
| `mu_ref` | `1` | smallest scale of $\mu$ in the arclength: changes of $\mu$ are divided by $\max(\lvert\mu\rvert, \lvert\mu_{ref}\rvert)$ |
| `Ndsadjust` | `5` | maximum number of step adjustments per point |

A physical parameter can only be continued if the model stores it as a Dedalus field named `<name>_param` (e.g. `Ra_param`). Geometry parameters rebuild the domain.

## Natural and arclength continuation

The two types differ in how they measure the step $ds$.

- **Natural**: the step is a relative change of $\mu$. The change of $\mu$ is $ds \cdot \max(|\mu|, |\mu_{ref}|)$. This is simple, but near a **fold**, a point where the branch turns back in $\mu$, the solution changes very much for a small change of $\mu$.
- **Arclength**: the step is a distance along the branch, which counts the change of the solution and of $\mu$ together:

$$ds^2 = \left(\frac{\lVert\Delta x\rVert}{\lVert x\rVert}\right)^2 + \left(\frac{\Delta\mu}{\max(|\mu|, |\mu_{ref}|)}\right)^2 .$$

Where the solution changes fast, $\mu$ then changes slowly.

**Folds.** In both types the prediction fixes $\mu$, and Newton corrects only the state and the searched period and shifts. (In the classical pseudo-arclength method, $\mu$ is one more unknown of Newton.) The natural and the `'tangent'` predictions always go on in the same direction of $\mu$, so they cannot turn around at a fold. Only `'quadratic'` can predict that $\mu$ turns back. Near a fold, check that the new points are on the other part of the branch and not on the part you came from.

## Restarting a continuation

A continuation that stopped or crashed can be resumed from its output directory. Create the model, solver and `Continuation` exactly as in the original run (same `odir`, `mu_name` and searched parameters), then call `restart_continuation` instead of `run_continuation`:

```python
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
cont.restart_continuation(n_steps=200, mu_target=0.3)   # up to 200 more points
```

`restart_continuation(n_steps=50, mu_target=None)` reloads the converged states of the last three points from their `search-<i>/solution` files and continues numbering at the next `search-<i>`. Here `n_steps` counts new points only.

After every accepted point the continuation writes `odir/continuation_state.json` (step size, branch history and folders). With this file the restart uses the same branch data and step size as an uninterrupted run. Only the trust radius and the start modes of the stability solve begin again from the options. Runs made before this file existed are restarted from `odir/flow_properties.csv` instead, with the step size estimated from the last step, so they continue along the same branch with slightly different step sizes. At least three converged points are needed.
