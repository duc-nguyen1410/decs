# How DECS finds a solution

This page explains the main solver, [`decs/ecs_core/newton.py`](../decs/ecs_core/newton.py), in plain words and in the order in which it runs. You need basic Python and some fluid mechanics. You do not need to know Newton–Krylov methods. All options are listed in [ECS solver](ecs_solver.md).

## What we look for

Take a flow in a box: velocity, temperature, salinity. Put all its grid values into one long list of numbers, $x$. This list is the **state**. On a 128×128 grid with four fields it has 65,536 numbers.

Most states change with time. A few come back to themselves:

| Solution | After the time $T$, the flow is |
|---|---|
| Equilibrium | the same, for any $T$ |
| Traveling wave | the same, but shifted sideways |
| Periodic orbit | the same, when $T$ is its period |
| Relative periodic orbit | the same but shifted, when $T$ is its period |

DECS finds these states, including the unstable ones that a simulation never settles on.

## The equation

Run the flow from $x$ for the time $T$, then shift the result by the amount the solution should move and apply the symmetry you impose. Call the result $G(x)$. We want $G(x) = x$, so we solve

$$x - G(x) = 0 .$$

The left side is the **residual**. Its size tells how far $x$ is from a solution. In the code:

```python
def _evaluate(self, xi):
    x0, Tp, ax, ay, az = self.unpack_xi(xi)
    Gx = self.return_map(x0, Tp, ax, ay, az)
    residual = np.zeros_like(xi)
    residual[:self.model.size()] = -Gx + x0
    return residual, Gx
```

1. `unpack_xi` splits the unknowns into the state `x0`, the time `Tp` and the three shifts.
2. `return_map` is $G$: it runs the flow, shifts the result and applies the symmetry.
3. The first entries of the residual are $x - G(x)$. One entry more follows for each period or shift that is searched. They stay zero here; [below](#searching-for-a-period-or-a-shift) is what they are for.

## A complete example

```python
from decs.physics import SaltFinger
from decs import ECSSolver

# 1. the flow: salt fingers on a 128 x 128 grid
model = SaltFinger(params={'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4},
                   sizes=(128, 128), bounds=(0.6, 1.0))

# 2. a first guess: here a stored solution, made 5 % too strong on purpose
model.load_state('examples/Lx0.6_WF/solution')
x0 = 1.05*model.get_state()

# 3. the solver and its options
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 100.0, 'odir': 'my_run/',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True})
solver.sigma.load_from_file('examples/symmetry_pixz.sym')

# 4. solve
xi, success, residual, norm, properties = solver.solve(x0, Tp=0.2)
```

Run it from the main folder of [your copy of DECS](../ReadMe.md#installation), which holds the stored solution. `my_run/output.log` then shows (shortened):

```
Initialization, Residual norm: 7.03016e+01
Iteration 0, Residual norm: 3.05029e+00
Iteration 1, Residual norm: 6.88601e-03
Iteration 2, Residual norm: 3.69121e-08
Iteration 3, Residual norm: 2.14298e-12
```

This is what a healthy solve looks like: close to the solution, each step roughly doubles the number of correct digits. If the residual falls slowly or stops, see the [Guide](guide.md).

## The Newton loop: `solve`

Newton's method repeats one idea: pretend that the problem is linear near the current state, solve the linear problem, and correct the state. The loop in `solve` does this, step by step:

| In the code | What happens |
|---|---|
| `_set_unknowns` | note what to search for: only the state, or also the period or shifts |
| `_prepare_preconditioners` | set up the techniques that you switched on |
| `_check_input` | stop with a clear message if the options do not fit together |
| `_open_log` | start `output.log` |
| `_evaluate` | residual of the first guess |
| **repeat, at most `max_iter` times** | |
| `_save_iterate` | save the current state, so that nothing is lost if the run stops |
| `norm < self.tol` | small enough? Then stop: solution found |
| `newton_step` | find the correction |
| `xi += correction` | apply it |
| `_report_iteration` | write one line to the log |
| **end** | |
| `_on_converged` | save the solution and, if asked, compute its stability |

`solve` returns five things: the solution `xi`, whether it converged, the size of the residual, the size of the state, and flow properties such as the Nusselt number.

## One Newton step: `newton_step`

**The linear problem.** Let $J$ be the matrix that tells how $G(x) - x$ changes when $x$ changes a little. The correction $\delta$ solves

$$J\,\delta = x - G(x) .$$

**Why we never build $J$.** In the example, $J$ would have 65,536 × 65,536 entries, or 34 GB. But we can find what $J$ does to one direction $v$ without storing it. Change $x$ a little along $v$, run the flow again, and compare:

$$\frac{\partial G}{\partial x}\,v \approx \frac{G(x + \epsilon v) - G(x)}{\epsilon} .$$

This is `return_map_derivative`:

```python
epsilon = self._fd_step(x_base)/norm_v
return (self.return_map(x_base + epsilon*x_perturb, Tp, ax, ay, az) - phi_base)/epsilon
```

The first line chooses how small the change is. The second line runs the flow from the changed state, subtracts the known result `phi_base` $= G(x)$, and divides. **One direction costs one simulation**, and this is where nearly all the computing time goes.

**GMRES** solves the linear problem with such products only. It tries one direction after another and builds the correction from them. These directions are the *Krylov vectors* or *GMRES vectors*. Their number, times the cost of one simulation, is the cost of the step. The option `krylov_dim` limits it.

**The trust radius.** The linear problem is only right near the current state, so a very long correction can make things worse. The correction must therefore stay shorter than the *trust radius*. After each step the solver compares the residual with what it expected. If the prediction was poor it makes the radius smaller, and if it was good it may make it larger.

## Searching for a period or a shift

For an orbit we do not know the period; for a wave we do not know the speed. Then the period or the shift becomes one more unknown, and `xi` holds the state followed by these numbers:

```python
xi = [x, Tp, ax, ay, az]        # only those that are searched
```

One more unknown needs one more equation. There is a natural one. If $x$ lies on a periodic orbit, so does the state a moment later, and both are the same solution. To choose one of them, we ask that the correction does not move the state along the orbit. For a wave, the correction must not slide it sideways. This is the **phase condition**. In `_jacobian` it is one line:

```python
result[N+i] = np.matmul(dx_dp, dx)
```

`dx` is the correction and `dx_dp` is the direction along the orbit (or sideways). Their product must be zero.

## Making it faster: Stokes preconditioning

The method so far costs one full simulation per direction. For an equilibrium there is a shortcut. An equilibrium does not change in time, so it does not change in *one* time step either, even a huge one. We can use one large time step as $G$, which costs far less than a simulation. For a traveling wave, the same works in the frame that moves with the wave.

This is `stokes_precond_dt`. One large step is not accurate in time, but that does not matter: the states that do not change are the same. DECS still checks the result with a real simulation before it accepts it (`_flow_check`), and goes back to simulations if the shortcut fails.

`advdiff_precond` helps further when something such as salt diffuses very slowly. Both are explained with equations and measurements in [Preconditioning](preconditioning.md).

## Which file does what

| File | Job |
|---|---|
| [`decs/physics/`](../decs/physics) | the flow: equations, time steps, saving and loading states |
| [`decs/ecs_core/newton.py`](../decs/ecs_core/newton.py) | the Newton loop of this page |
| [`decs/ecs_core/krylov.py`](../decs/ecs_core/krylov.py) | GMRES and the trust radius |
| [`decs/ecs_core/stability.py`](../decs/ecs_core/stability.py) | is the solution stable? |
| [`decs/ecs_core/continuation.py`](../decs/ecs_core/continuation.py) | follow a solution while a parameter changes |

## Words used in the code

| Word | Meaning |
|---|---|
| state, `x` | all grid values of the flow in one list |
| `xi` | the state plus the searched period and shifts |
| flow map | a simulation over the time `Tp` |
| `Gx`, `phi_base` | the state after the simulation, the shift and the symmetry |
| residual | $x - G(x)$; zero for a solution |
| `Tp` | the time of the simulation; for an orbit, its period |
| `ax`, `ay`, `az` | shifts, as fractions of the box |
| `sigma` | the symmetry imposed on the solution |
| preconditioner | something that makes GMRES need fewer or cheaper directions |
