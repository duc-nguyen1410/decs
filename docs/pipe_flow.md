# Example in a pipe: Hagen-Poiseuille flow

Pipe flow is where the study of turbulence began (Reynolds 1883). The laminar flow is stable at every Reynolds number that has been checked, and yet the flow becomes turbulent if the disturbance is large enough. So the turbulent solutions do not branch off from the laminar flow, and you cannot find them by following a growth rate. The first unstable traveling waves in a pipe were found in 2003; today, long-lived unstable solutions are seen as the skeleton of the turbulence (Budanur et al. 2017; review by Avila, Barkley & Hof 2023).

![Traveling wave in a pipe](media/pipe_wave.png)

*The traveling wave that we find on this page. Color: speed along the pipe compared with the laminar flow; red is faster, blue is slower. (a, b) Two cross-sections, with arrows for the flow within them. (c) At a fixed radius, along the pipe. Fast and slow streaks run along the pipe, as in many exact solutions of shear flows.*

![The traveling wave moving along the pipe](media/pipe_wave.gif)

*The same wave in time, in one cross-section and unrolled. It moves along the pipe with the speed 0.761 and keeps its shape. One loop is the time in which it moves by one length.*

| Step | What you do | How you know that it is right |
|---|---|---|
| [1](#1-the-equations) | write down the equations and units | they are those of the paper you compare with |
| [2](#2-the-model) | create the model | the laminar flow stays, the flow rate is constant |
| [3](#3-decay-rates) | compute decay rates | −0.146820, published −0.14681971 |
| [4](#4-the-edge-of-turbulence) | find a traveling wave between laminar and turbulent flow | speed 1.522, published 1.522; one unstable rate, 0.1094, published 0.1090 |

A **disk** is one slice of the pipe. For a two-dimensional flow in a disk, see the bases in [Domains](domains.md#a-model-in-another-domain).

## 1. The equations

Units: the radius $a$ of the pipe and the speed $U$ of the laminar flow on the axis. The laminar flow is $W(r)=1-r^2$ along the pipe, and the state $\boldsymbol{u}$ is the deviation from it, with $\boldsymbol{W}=W\mathbf{e}_z$:

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\qquad \langle u_z\rangle=0,\\
    \partial_t \boldsymbol{u} + \boldsymbol{W}\cdot\nabla\boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{W} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + f(t)\,\mathbf{e}_z + \frac{1}{Re}\nabla^2\boldsymbol{u},\qquad \boldsymbol{u}=0 \text{ at } r=1.
\end{aligned}
```

$\langle\cdot\rangle$ is the average over the pipe. $f(t)$ is the extra pressure gradient that keeps the **flow rate** constant, as a pump does in most experiments. With a constant pressure gradient the same waves exist, but at another Reynolds number.

Two sets of units are in use. $Re=Ua/\nu$ is the same number as $U_mD/\nu$ with the mean speed $U_m=U/2$ and the diameter $D=2a$, but the other quantities differ:

| | Here | With $U_m$ and $D$ |
|---|---|---|
| speed | $c$ | $2c$ |
| time | $t$ | $t/4$ |
| growth rate | $\lambda$ | $4\lambda$ |

## 2. The model

```python
import numpy as np
import scipy.io
from decs.physics import PipeFlow
from decs import ECSSolver

model = PipeFlow({'Re': 100.0, 'init_dt': 0.02}, sizes=(4, 4, 24), bounds=(2*np.pi, 2*np.pi, 1))
```

The grid has the directions **z, phi, r**: along the pipe, around it, and the radius. The solver calls them x, y and z:

| You want | Option |
|---|---|
| a wave that moves along the pipe | `Rzsearch=True`, start value `az` |
| a wave that turns | start value `turn`, which also turns on the search |
| two equal parts around the pipe | `Symmetry(turn=1/2)` |
| shift by half a length, and mirror in the angle | `Symmetry(sy=-1, az=1/2)` |

`get_flow_properties()` returns the energy `E` and the dissipation `D`, both divided by those of the laminar flow. The laminar flow has $E=D=1$.

## 3. Decay rates

The laminar flow is stable, so all growth rates are negative. They still test the linear terms, the wall and the centre of the pipe, where the coordinates are singular. We take one wave around the pipe:

```python
def closest_rate(Re, Nr, published, vectors=40):
    """The computed growth rate that is closest to the published one"""
    model = PipeFlow({'Re': Re, 'init_dt': 0.02}, sizes=(4, 4, Nr), bounds=(2*np.pi, 2*np.pi, 1))
    solver = ECSSolver(model, {'Tp': 3.0, 'Neigen': vectors, 'odir': 'pipe_rates/'})
    solver.stability(solver.pack_xi(np.zeros(model.size()), 3.0))
    rates = scipy.io.mmread('pipe_rates/stability/growthrate.mtx').ravel()
    return rates[np.argmin(np.abs(rates - published))]

print(closest_rate(100.0, 24, -0.1468197064))
print(closest_rate(100.0, 24, -0.1471366653 + 0.5725629712j))
```

| $Re$ | Waves along the pipe (length $2\pi$) | DECS | Meseguer & Trefethen (2003), table 1 |
|---|---|---|---|
| 100 | none | −0.1468198 | −0.1468197 |
| 100 | one | −0.147134 ± 0.572561 i | −0.147137 ± 0.572563 i |
| 1000 | none | −0.0146820 | −0.0146820 |
| 1000 | one, in the centre of the pipe | −0.070859 ± 0.846741 i | −0.070864 ± 0.846750 i |
| 1000 | one, near the wall | −0.091142 ± 0.469141 i | −0.091143 ± 0.469143 i |

At $Re=1000$ we used 32 radii. Two things decide whether such numbers can be trusted:

- **The length of the runs**, the option `Tp`. Without it the solver uses 0.2, which is far too short here: with 80 vectors, the slowest rate at $Re=1000$ then came out between −0.0144 and −0.0151, and the solver reported no error.
- **It must not be too long either.** A frequency $\omega$ is found correctly only if $|\omega|T_p<\pi$. With $T_p=5$, the mode in the centre with $\omega=0.847$ appears with a wrong frequency. With $T_p=3$ all frequencies up to 1.05 are correct.

## 4. The edge of turbulence

Give the laminar flow a small push and it dies out; a large push, and it becomes turbulent. In between there is a push for which neither happens. This flow stays on the **edge** between the two. The edge attracts simple solutions with few unstable directions, so the flow there often comes close to a traveling wave without any guess from our side.

**a) Choose the case.** Willis, Cvitanović & Avila (2013) list several waves at $Re=2400$ in a pipe of length $2\pi/1.25$, with two equal parts around the pipe and the shift-and-mirror symmetry of step 2. We use the same length and impose the same symmetries. This makes the search much easier, because it removes most unstable directions.

**b) Track the edge.** [`decs/tools/edge.py`](tools.md) needs one start that dies out and one that becomes turbulent. We took streamwise rolls with a small wave on them, in two sizes. After $t=390$ the size of the flow changed only slowly. This took about 40 minutes with 16×24×16 points on 8 processes. The state is stored as `examples/pipe_flow_edge.nc`.

**c) Newton's method.** [`examples/pipe_flow.py`](../examples/pipe_flow.py) starts from this state. From two states of the simulation we saw that the pattern moves with a speed of about 0.745; moved back by this speed, the flow changed by only 3 % during $T_p=10$. Newton's method converged in six steps, in 20 minutes on 8 processes:

| Step | start | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| residual | 1.6e-1 | 2.2e-2 | 9.7e-3 | 2.9e-3 | 8.1e-5 | 8.4e-7 | 7.2e-9 |

**d) Compare.** The energy and the dissipation tell which wave it is. It is the one that the paper calls S2L:

| Wave S2L, $Re=2400$ | 16×24×16 | 24×32×24 | 32×48×32 | Willis et al. (2013), table 1 |
|---|---|---|---|---|
| energy $E$ | 0.96167 | 0.96151 | 0.96146 | 0.96159 |
| dissipation $D$ | 1.1189 | 1.1186 | 1.1188 | 1.1191 |
| speed, in units of $U_m$ | 1.509 | 1.5226 | 1.5223 | 1.522 |
| unstable rates within the symmetries | one real, four pairs | one real | | one real |
| the real one, in units of $U_m/D$ | 0.1144 | 0.1094 | | 0.1090 |

The small grid is good enough to find the wave, but not to judge it: the speed is 1 % off, and four pairs of unstable rates exist only on this grid. Move the state to a finer grid with [`change_grid`](tools.md) and solve again to see which digits you can trust. The growth rates were computed with `Tp` 10 and 80 vectors.

**What did not work: large implicit steps.** `stokes_precond_dt` made the search fast in plane Couette flow at $Re=400$. Here, at $Re=2400$, GMRES did not converge within 500 vectors with steps of 0.5, 1, 2, 10 and 40, and the solver went back to the flow map by itself. So the example uses the flow map from the start. The implicit step knows the viscosity but not the strong mean flow, and at large $Re$ the mean flow dominates.

## Files

| File | Content |
|---|---|
| [`decs/physics/pipe_flow.py`](../decs/physics/pipe_flow.py) | the model |
| [`tests/test_pipe_flow.py`](../tests/test_pipe_flow.py) | laminar flow, flow rate, energy balance, decay rates |
| [`examples/pipe_flow.py`](../examples/pipe_flow.py) | the traveling wave, from the edge state to the comparison |

## References

Recent work and reviews:

- Avila, M., Barkley, D. & Hof, B. (2023). Transition to turbulence in pipe flow. *Annu. Rev. Fluid Mech.* **55**, 575–602. [doi:10.1146/annurev-fluid-120720-025957](https://doi.org/10.1146/annurev-fluid-120720-025957)
- Budanur, N. B., Short, K. Y., Farazmand, M., Willis, A. P. & Cvitanović, P. (2017). Relative periodic orbits form the backbone of turbulent pipe flow. *J. Fluid Mech.* **833**, 274–301. [doi:10.1017/jfm.2017.699](https://doi.org/10.1017/jfm.2017.699)

Sources of the numbers:

- Willis, A. P., Cvitanović, P. & Avila, M. (2013). Revealing the state space of turbulent pipe flow by symmetry reduction. *J. Fluid Mech.* **721**, 514–540. [doi:10.1017/jfm.2013.75](https://doi.org/10.1017/jfm.2013.75)
- Meseguer, Á. & Trefethen, L. N. (2003). Linearized pipe flow to Reynolds number 10⁷. *J. Comput. Phys.* **186**, 178–197. [doi:10.1016/S0021-9991(03)00029-9](https://doi.org/10.1016/S0021-9991(03)00029-9)
