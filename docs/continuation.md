# Parameter continuation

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

## Restarting a continuation

A stopped or crashed continuation can be resumed from its output directory. Create the model, solver and `Continuation` exactly as in the original run (same `odir`, `mu_name` and searched parameters), then call `restart_continuation` instead of `run_continuation`:

```python
cont = Continuation(solver, {'mu_name': 'Lx', 'odir': 'ContLx/', 'Tp': 0.2})
cont.restart_continuation(n_steps=200, mu_target=0.3)   # up to 200 more points
```

`restart_continuation(n_steps=50, mu_target=None)` reloads the converged states of the last three points from their `search-<i>/solution` files and continues numbering at the next `search-<i>`. Here `n_steps` counts new points only.

After every accepted point the continuation writes `odir/continuation_state.json` (step size, branch history and folders). With this file the restart continues exactly as an uninterrupted run would. Runs made before this file existed are restarted from `odir/flow_properties.csv` instead, with the step size estimated from the last step, so they continue along the same branch with slightly different step sizes. At least three converged points are needed.
