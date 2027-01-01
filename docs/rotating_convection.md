# Example in a shell and in a ball: rotating convection

The liquid core of a planet is heated and rotates. Warm fluid rises in columns along the axis of rotation, and the whole pattern turns slowly about this axis. Seen from a frame that turns with it, the pattern stands still: it is a **rotating wave**, the same kind of solution as a traveling wave in a box. Groups that write codes for planetary cores compare them with such waves, so there are very exact numbers:

- in a **shell** between two spheres: case 0 of Christensen et al. (2001). Skene, Marcotte & Tobias (2025) used the same case recently, with a Newton method for rotating waves;
- in a full **ball**: benchmark 1 of Marti et al. (2014).

![Rotating convection in a shell and in a ball](media/rotating_convection.png)

*The plane of the equator, seen from the north. (a, b) The shell with four columns, (c, d) the ball with three. In (b, d), red fluid rises and blue fluid sinks.*

![The columns drifting around the axis](media/rotating_convection.gif)

*The same flows in time, seen by an observer who rotates with the shell or the ball. Both patterns drift to the east: with the angular velocity 0.182 in the shell and 25.9 in the ball, each in the units of its benchmark. One loop is a quarter turn in the shell and a third of a turn in the ball.*

| Step | What you do | How you know that it is right |
|---|---|---|
| [1](#1-the-equations) | write down the equations and units | they are those of the benchmark |
| [2](#2-the-models) | create the models | small exact solutions for diffusion, rotation and the walls |
| [3](#3-the-ball) | find the wave in the ball | energy 29.105, published 29.121 |
| [4](#4-the-shell) | find the wave in the shell | energy 58.345, published 58.348 ± 0.050 |
| [5](#5-what-is-different-with-fast-rotation) | choose the solver options | |

## 1. The equations

The temperature is $T=T_0(r)+\theta$ with $T_0$ the state of rest; the state vector holds the velocity $\boldsymbol{u}$ and $\theta$. $\mathbf{e}_z$ is the axis of rotation, $\mathbf{e}_r$ points away from the centre, and $\nabla\cdot\boldsymbol{u}=0$. The two benchmarks use different units, and the models keep them, so that you can compare the numbers directly.

**Shell.** Units: the thickness $d$, the time $d^2/\nu$, the temperature difference between the spheres.

```math
\begin{aligned}
    E\left(\partial_t \boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} - \nabla^2\boldsymbol{u}\right) + 2\,\mathbf{e}_z\times\boldsymbol{u} &= -\nabla p + Ra\,\frac{r}{r_o}\,T\,\mathbf{e}_r,\\
    \partial_t T + \boldsymbol{u}\cdot\nabla T &= \frac{1}{Pr}\nabla^2 T,\qquad T_0=\frac{r_i r_o}{r}-r_i .
\end{aligned}
```

Both walls are at rest, the inner one is warm ($T=1$), the outer one cold ($T=0$).

**Ball.** Units: the radius $r_o$, the time $r_o^2/\nu$. The fluid is heated everywhere inside.

```math
\begin{aligned}
    E\left(\partial_t \boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} - \nabla^2\boldsymbol{u}\right) + \mathbf{e}_z\times\boldsymbol{u} &= -\nabla p + Ra\,T\,r\,\mathbf{e}_r,\\
    Pr\left(\partial_t T + \boldsymbol{u}\cdot\nabla T\right) &= \nabla^2 T + 3,\qquad T_0=\frac{1-r^2}{2}.
\end{aligned}
```

The wall is cold ($T=0$) and has no friction. Note the factor 2 in front of the rotation: it is in the equations of the shell and not in those of the ball. $E$ and $Ra$ have different definitions, too. This is the most common mistake in such a comparison.

## 2. The models

```python
from decs.physics import ShellConvection, BallConvection

shell = ShellConvection({'E': 1e-3, 'Ra': 100.0, 'Pr': 1.0, 'eta': 0.35, 'init_dt': 2e-4}, sizes=(32, 16, 16))
ball = BallConvection({'E': 3e-4, 'Ra': 95.0, 'Pr': 1.0, 'init_dt': 2e-4}, sizes=(32, 16, 16))
```

The grid has the directions **phi, theta, r**: longitude, angle from the north pole, radius. A rotating wave is found with the start value `turn`, the part of a full turn that it makes in the time `Tp`. In the output this number is called `ax`, and `cx` is the angular velocity. `Symmetry(turn=1/3)` means three equal parts around the axis.

Before the benchmark, [`tests/test_rotating_convection.py`](../tests/test_rotating_convection.py) checks each part of the equations alone, against exact solutions:

| Part | Exact solution |
|---|---|
| diffusion of heat | without gravity, $\theta=\sin(k(r-r_i))/r$ decays with the rate $k^2/Pr$ |
| wall without friction | a slow rotation of the fluid about the axis goes on for ever |
| rotation, with its sign | a slow rotation of the fluid about a *horizontal* axis turns clockwise with the angular velocity of the frame |

The last test found a wrong sign during our work. A wrong sign in the rotation still gives waves that look right.

## 3. The ball

[`examples/rotating_convection.py`](../examples/rotating_convection.py) starts from three warm and three cold spots, lets the columns grow and gives the result to Newton's method. It took 7.5 minutes on 8 processes:

```
simulation: angular velocity 25.941
Newton: found True, residual 7.5e-09
kinetic energy    29.064   (benchmark: 29.121)
angular velocity  25.942   (benchmark: 25.942)
```

The energy depends a little on the time step. With 1e-4 instead of 2e-4, on the same grid of 32×16×16 points:

| Ball, $E=3\times10^{-4}$, $Ra=95$, $Pr=1$ | DECS | Marti et al. (2014) |
|---|---|---|
| kinetic energy of the ball | 29.105 | 29.121 |
| angular velocity of the pattern | 25.944 | 25.942 |

The paper gives the frequency $f=12.3862$ at a fixed point. Three columns pass in one turn, so the angular velocity is $2\pi f/3$.

## 4. The shell

The start is the one of the benchmark, with four warm and four cold spots. The flow settles after about $t=0.7$, and Newton's method then removes the rest of the time dependence.

| Shell, $E=10^{-3}$, $Ra=100$, $Pr=1$, $\eta=0.35$ | 48×24×20 | 64×32×24 | Christensen et al. (2001) |
|---|---|---|---|
| kinetic energy per volume | 58.422 | 58.345 | 58.348 ± 0.050 |
| angular velocity of the pattern | 0.1778 | 0.1823 | 0.1824 ± 0.0050 |
| temperature $T$ at the point below | 0.42786 | 0.42813 | 0.42812 ± 0.00012 |
| speed $u_\phi$ at this point | −10.269 | −10.154 | −10.157 ± 0.002 |

$T$ and $u_\phi$ are taken at one point: in the plane of the equator, in the middle of the shell, where $u_r=0$ and $u_r$ grows with the longitude.

A grid of 32×16×16 points is too small here: the simulation did not settle on a wave.

## 5. What is different with fast rotation

**Leave `stokes_precond_dt` out.** The Coriolis force stands on the right-hand side of the equations. It is large (its factor is $2/E=2000$ in the shell), and a large implicit step does not know about it. In our tests GMRES then no longer converged. Newton's method with the flow map works:

```python
# x: the settled state, speed: its angular velocity, both from the simulation (see the example script)
solver = ECSSolver(ball, {'tol': 1e-6, 'gmres_rel_tol': 1e-2, 'odir': 'ball/'})
solver.sigma = Symmetry(turn=1/3)
solver.solve(x, Tp=0.02, turn=speed*0.02/(2*np.pi))
```

Gonzalez Sembla et al. (2025) show how to do better: they put the Coriolis force into the implicit step. DECS does not do this yet.

**The first turn.** `Symmetry(turn=a)` replaces $\phi$ by $\phi+2\pi a$, so a pattern with the angular velocity $\omega>0$ (to the east) needs the start value `turn` $=+\omega T_p/2\pi$. Measure $\omega$ from two states of the simulation, as in the example script.

**Processes.** These are three-dimensional runs. Use `mpiexec`.

**Check that the flow has settled.** With 24×12×16 points and a time step of 2e-4, the kinetic energy of the ball jumped from 28 to 1039 and never became steady. Print the energy and the speed at several times, and use a finer grid or a smaller time step if they do not settle.

## Files

| File | Content |
|---|---|
| [`decs/physics/rotating_convection.py`](../decs/physics/rotating_convection.py) | both models |
| [`tests/test_rotating_convection.py`](../tests/test_rotating_convection.py) | the exact solutions of step 2 |
| [`examples/rotating_convection.py`](../examples/rotating_convection.py) | the ball, from the start to the comparison |

## References

Recent work:

- Skene, C. S., Marcotte, F. & Tobias, S. M. (2025). On nonlinear transitions, minimal seeds and exact solutions for the geodynamo. *J. Fluid Mech.* **1021**, A37. [doi:10.1017/jfm.2025.10639](https://doi.org/10.1017/jfm.2025.10639)
- Gonzalez Sembla, J., Rambert, C., Feudel, F. & Tuckerman, L. S. (2025). Convection in a rapidly rotating spherical shell: Newton's method using implicit Coriolis integration. *Mathematics* **13**, 2113. [doi:10.3390/math13132113](https://doi.org/10.3390/math13132113)
- Ecke, R. E. & Shishkina, O. (2023). Turbulent rotating Rayleigh–Bénard convection. *Annu. Rev. Fluid Mech.* **55**, 603–638. [doi:10.1146/annurev-fluid-120720-020446](https://doi.org/10.1146/annurev-fluid-120720-020446)

Sources of the numbers:

- Marti, P. et al. (2014). Full sphere hydrodynamic and dynamo benchmarks. *Geophys. J. Int.* **197**, 119–134. [doi:10.1093/gji/ggt518](https://doi.org/10.1093/gji/ggt518)
- Christensen, U. R. et al. (2001). A numerical dynamo benchmark. *Phys. Earth Planet. Inter.* **128**, 25–34. [doi:10.1016/S0031-9201(01)00275-8](https://doi.org/10.1016/S0031-9201(01)00275-8)
