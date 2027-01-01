# Example on a sphere: jets that become unstable

A steady force drives jets along the circles of latitude on the surface of a sphere, like the bands of wind on a planet. If the force is weak, the jets are steady. If it is strong, they become unstable, and waves appear that turn about the axis. Sasaki, Takehiro & Yamada (2015) followed these waves, so there are numbers to compare with. The flow is two-dimensional, which makes this the cheapest curved example: [the script](../examples/sphere_flow.py) takes about two minutes on one core.

![Vorticity of the jets and of the wave](media/sphere_wave.png)

*Vorticity seen from latitude 30° north. (a) The three jets. (b) The wave at* $Re=40$. *(c) The same at* $Re=60$. *Without rotation of the sphere.*

![The wave on the sphere turning](media/sphere_wave.gif)

*The wave at* $Re=40$ *in time. It turns to the east with the angular velocity 0.0773. One loop is half a turn, because the wave has two equal parts.*

| Step | What you do | How you know that it is right |
|---|---|---|
| [1](#1-the-equations) | write down the equations and units | they are those of the paper you compare with |
| [2](#2-the-model) | create the model | the jets stay; a Rossby–Haurwitz wave moves as in the exact formula |
| [3](#3-when-do-the-jets-become-unstable) | find the critical Reynolds number | 26.12, published 26.13 |
| [4](#4-the-wave) | find the wave with Newton's method | simulation and Newton's method give the same speed |
| [5](#5-when-does-the-wave-become-unstable) | follow the wave and its growth rates | 70.6, published 70.66 |

## 1. The equations

The radius of the sphere is 1. $\mu$ is the sine of the latitude, $\Omega$ the speed of rotation of the sphere, $\mathbf{e}_r$ the direction away from the centre, and $\boldsymbol{U}$ the steady flow with $l$ jets. The state $\boldsymbol{u}$ is the deviation from it:

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u} + \boldsymbol{U}\cdot\nabla\boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{U} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} + 2\Omega\mu\,\mathbf{e}_r\times\boldsymbol{u} &= -\nabla p + \frac{1}{Re}\left(\nabla^2\boldsymbol{u}+\boldsymbol{u}\right).
\end{aligned}
```

The paper writes the same flow with the vorticity $\zeta$ and the stream function $\psi$:

```math
\partial_t\zeta + J(\psi,\zeta) + 2\Omega\,\partial_\phi\psi = \frac{1}{Re}\left[(\nabla^2+2)\zeta + (l(l+1)-2)\,Y_l^0(\mu)\right].
```

The jets are $\zeta=Y_l^0(\mu)$. This is a solution for every $Re$. $Y_l^0$ is scaled so that the average of its square is 1. **The scaling matters**: with another one, all Reynolds numbers change.

## 2. The model

```python
import numpy as np
import scipy.io
from decs.physics import SphereFlow
from decs import ECSSolver

model = SphereFlow({'Re': 26.0, 'Omega': 0.0, 'jets': 3, 'init_dt': 0.04}, sizes=(32, 16))
jets = np.zeros(model.size())       # the state is the deviation from the three jets
```

The grid has the directions **phi, theta**: the longitude, and the angle from the north pole. Use twice as many points in phi as in theta. A wave that turns is found with the start value `turn`, the part of a full turn that it makes in the time `Tp`. In the output this number is called `ax`, and `cx` is the angular velocity. `Symmetry(turn=1/2)` means two equal parts around the axis, `Symmetry(sz=-1)` is the mirror at the equator.

A sphere gives a very good test for free: a single spherical harmonic is an exact solution of the *full* equations. It turns with the angular velocity $-2\Omega/(l(l+1))$, to the west, and decays with the rate $(l(l+1)-2)/Re$. This checks the sign of the rotation, the viscosity and the units at once (`tests/test_sphere_flow.py`).

## 3. When do the jets become unstable?

Compute the growth rates just below and just above the critical Reynolds number, and draw a straight line between them:

```python
growth = []
for Re in (26.0, 26.3):
    model.set_param('Re', Re)
    solver = ECSSolver(model, {'Tp': 5.0, 'Neigen': 24, 'odir': 'jets/'})
    solver.stability(solver.pack_xi(jets, 5.0))
    rates = scipy.io.mmread('jets/stability/growthrate.mtx').ravel()
    growth.append(max(rate.real for rate in rates if abs(rate.imag) > 0.1))
print(26.0 - 0.3*growth[0]/(growth[1] - growth[0]))
```

The result is **26.12; the published value is 26.13**. The rates come in pairs $\pm i\omega$: the jets lose their stability to a wave.

There are also rates of exactly zero. On a sphere without rotation, any rigid rotation can be added to a flow and does not decay. These rates belong to the problem and are not errors; the condition `abs(rate.imag) > 0.1` leaves them out.

**Make the runs long enough.** The option `Tp` is the length of the runs that Arnoldi uses. With 5.0 the critical value is the same with 24, 40 and 80 vectors. We first forgot the option, so that the default 0.2 was used. With 24 vectors the critical values then came out anywhere between −12 and 26, although the solver reported no error.

## 4. The wave

At $Re=40$ the simulation settles on a wave with two equal parts around the axis. [`examples/sphere_flow.py`](../examples/sphere_flow.py) gives this state to Newton's method:

```
critical Reynolds number: 26.12   (published: 26.13)
simulation: angular velocity 0.0773
Newton: found True, residual 1.2e-11, angular velocity 0.07729
kinetic energy 0.036869   (three jets: 0.041667)
```

The option that makes this fast is `stokes_precond_dt`. On this small grid, Newton's method took 18 s with it and 43 s without it, and both gave the same wave.

## 5. When does the wave become unstable?

Follow the wave to larger $Re$, about 15 % at a time, and compute its growth rates at some of the points. Between two points, a rate that changes its sign shows where the stability changes:

| What happens | DECS | Published |
|---|---|---|
| the jets become unstable, the wave appears | 26.12 | 26.13 |
| the wave becomes unstable, a real rate passes zero | 70.6 | 70.66 |
| the wave becomes stable again, a real rate | 203.3 | 203.8 |
| the wave becomes unstable, a pair of complex rates | 247.0 | 249.4 |

These values are for the wave with two equal parts, on 32×16 points for 70.6 and 48×24 points for the last two rows. The last value differs from the published one by 1 %. It stayed at 247.0 to 247.1 with half the time step, with 140 instead of 80 Arnoldi vectors and on 64×32 points, so we do not know the reason.

**Rates that are always zero.** A wave has a zero rate because it can be turned by any angle. On the sphere without rotation there are more, from the rigid rotations of step 3. Among them is a pair $\pm i\omega$ with real part zero: a rigid rotation about a horizontal axis. It is no instability. Seen from the wave, it turns with the speed $c$ of the wave; because the half turn is imposed as a symmetry, its frequency in the output is $\pi/T_p-c$ (0.551 at $Re=40$ with $T_p=5$).

## Files

| File | Content |
|---|---|
| [`decs/physics/sphere_flow.py`](../decs/physics/sphere_flow.py) | the model |
| [`tests/test_sphere_flow.py`](../tests/test_sphere_flow.py) | exact waves, the critical Reynolds number |
| [`examples/sphere_flow.py`](../examples/sphere_flow.py) | from the jets to the wave |

## References

- Sasaki, E., Takehiro, S. & Yamada, M. (2015). Bifurcation structure of two-dimensional viscous zonal flows on a rotating sphere. *J. Fluid Mech.* **774**, 224–244. [doi:10.1017/jfm.2015.262](https://doi.org/10.1017/jfm.2015.262)
- The numbers above are also in an open report of the same authors (2011, in Japanese): *RIMS Kôkyûroku* **1724**, 212–220, [Kyoto University](https://repository.kulib.kyoto-u.ac.jp/server/api/core/bitstreams/6af9a878-8a9d-4813-82a7-797686f0eca6/content).
