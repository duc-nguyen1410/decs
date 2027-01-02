# Example in cylinders: Taylor-Couette flow

A fluid fills the gap between two cylinders. The inner one turns. If it turns slowly, the fluid goes around in circles. Above a critical speed, rolls appear that are stacked along the axis: **Taylor vortices**. Above a second one, the rolls become wavy, and the waves travel around the cylinders: **wavy vortices**. This flow has been a test case for ideas about instability and turbulence for a century, and exact solutions have been found inside its turbulence too (Krygier et al. 2021; review by Grossmann et al. 2016).

This page follows the steps of [the plane Couette example](plane_couette.md) in a domain with an angle.

| Step | What you do | How you know that it is right |
|---|---|---|
| [1](#1-the-equations) | write down the equations and units | they are those of the paper you compare with |
| [2](#2-the-model) | create the model | the laminar flow stays |
| [3](#3-growth-rate-of-the-first-rolls) | compute a growth rate | 0.4301087, published 0.430108693 |
| [4](#4-taylor-vortices-an-equilibrium) | find an equilibrium | speed of the jet 4.23364, published 4.23363 |
| [5](#5-wavy-vortices-a-wave-that-turns) | find a wave that turns | speed of the wave 0.3444, published 0.3443 |

## 1. The equations

The laminar flow is $V(r)=Ar+B/r$ along the angle $\phi$. The state $\boldsymbol{u}$ is the deviation from it. Units: the gap width $d$, the time $d^2/\nu$, the speed $\nu/d$.

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u} + \boldsymbol{V}\cdot\nabla\boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{V} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + \nabla^2\boldsymbol{u},
    \qquad \boldsymbol{u}=0 \text{ at both cylinders.}
\end{aligned}
```

There are three numbers: the speeds of the two cylinders, $Re_i$ and $Re_o$, and the ratio of the radii $\eta=r_i/r_o$.

## 2. The model

```python
import numpy as np
from decs.physics import TaylorCouette

wavenumber = 3.1631
model = TaylorCouette({'Re_i': 72.4569, 'Re_o': 0.0, 'eta': 0.5, 'init_dt': 2e-3},
                      sizes=(24, 4, 16), bounds=(2*np.pi/wavenumber, 2*np.pi, 1))
```

The grid has the directions **z, phi, r**: first the axis, then the angle, then the radius. Waves and symmetries are given with `turn` and `az` ([Domains](domains.md#the-names-of-the-directions)):

| You want | Option |
|---|---|
| a wave that moves along the axis | `Rzsearch=True`, start value `az` |
| a wave that turns about the axis | start value `turn`, which also turns on the search |
| a mirror along the axis | `Symmetry(sz=-1)` |
| six equal parts around the axis | `Symmetry(turn=1/6)` |

Taylor vortices do not depend on the angle, so 4 points in $\phi$ are enough for them.

## 3. Growth rate of the first rolls

A growth rate tests the linear terms, the walls and the units, before any search. The state zero is the laminar flow:

```python
import scipy.io
from decs import ECSSolver

model = TaylorCouette({'Re_i': 80.0, 'Re_o': 0.0, 'eta': 1/1.444, 'init_dt': 1e-3},
                      sizes=(4, 4, 16), bounds=(2*np.pi/3.13, 2*np.pi, 1))
solver = ECSSolver(model, {'Tp': 0.1, 'Neigen': 30, 'odir': 'taylor_growth/'})
solver.stability(solver.pack_xi(np.zeros(model.size()), 0.1))      # 0.1: length of the runs, as above
print(scipy.io.mmread('taylor_growth/stability/growthrate.mtx').ravel()[0])
```

This gives 0.4301087. The published value is 0.430108693 (table 1 of Willis & Barenghi 2002).

## 4. Taylor vortices, an equilibrium

[`examples/taylor_couette.py`](../examples/taylor_couette.py) lets a small pair of rolls grow and gives the result to Newton's method. It runs for about one minute on one core:

```
found: True, residual 6.7e-12
speed of the jet between two rolls: 4.23364   (published: 4.23363)
```

![Taylor vortices](media/taylor_vortices.png)

*Two wavelengths of the vortices at* $Re_i=150$, $\eta=0.5$. *(a) Speed around the axis, with the rolls as white lines. (b) Speed outwards.*

The same at larger speeds. The number is the speed outwards in the middle of the gap, where it is largest; the published values are in table 3 of Willis & Barenghi (2002).

| $Re_i$ | Grid | DECS | Published |
|---|---|---|---|
| 72.4569 | 24×4×16 | 4.23364 | 4.23363 |
| 106.066 | 24×4×16 | 17.9705 | 17.9705 |
| 150 | 32×4×24 | 33.6809 | 33.6805 |

## 5. Wavy vortices, a wave that turns

Now the flow depends on the angle, and the pattern turns about the axis. King et al. (1984) measured the speed of the waves, and Marcus computed it in the same paper. We take their radius ratio $\eta=0.868$, $Re_i=3.98\times115.1$, a pair of rolls of height 2.40 and six waves around the cylinder. The start is a pair of rolls with a small wave on it; the flow then settles on the wave by itself.

![Wavy vortices between the cylinders](media/wavy_vortices.png)

*Speed outwards in the middle of the gap, three pairs of rolls. The pattern turns about the axis without changing its shape.*

![Wavy vortices turning about the axis](media/wavy_vortices.gif)

*The same wave in time. It turns in the direction of the inner cylinder, with 0.344 of its angular velocity. One loop is a sixth of a turn, because there are six waves around the cylinder.*

| Grid | Angular velocity of the wave / that of the inner cylinder |
|---|---|
| 16×48×12 | 0.3432 |
| 24×72×16 | 0.3444 |
| 32×96×20 | 0.3444 |
| computed by Marcus (King et al. 1984) | 0.3443 ± 0.0001 |
| measured (King et al. 1984) | 0.3440 ± 0.0008 |

**Two things to watch if you give such a wave to Newton's method.**

- **The sign of the first turn.** `Symmetry(turn=a)` replaces $\phi$ by $\phi+2\pi a$. A wave with the angular velocity $\omega>0$ needs the start value `turn` $=+\omega T_p/2\pi$. With the wrong sign the first residual is large.
- **The length of the first step.** The Taylor vortices without waves are a solution at the same parameters. In our test on the coarse grid, with a large `trust_radius`, Newton's method left the wave and found the plain vortices. Look at the result: a speed near zero means that this happened. Start with a `trust_radius` of about a tenth of `np.linalg.norm(x)`.

## Files

| File | Content |
|---|---|
| [`decs/physics/taylor_couette.py`](../decs/physics/taylor_couette.py) | the model, in 2-D and 3-D |
| [`tests/test_taylor_couette.py`](../tests/test_taylor_couette.py) | exact solutions, the growth rate and the vortices of this page |
| [`examples/taylor_couette.py`](../examples/taylor_couette.py) | Taylor vortices, from the start to the comparison |

## References

Recent work and reviews:

- Krygier, M. C., Pughe-Sanford, J. L. & Grigoriev, R. O. (2021). Exact coherent structures and shadowing in turbulent Taylor–Couette flow. *J. Fluid Mech.* **923**, A7. [doi:10.1017/jfm.2021.522](https://doi.org/10.1017/jfm.2021.522)
- Grossmann, S., Lohse, D. & Sun, C. (2016). High–Reynolds number Taylor–Couette turbulence. *Annu. Rev. Fluid Mech.* **48**, 53–80. [doi:10.1146/annurev-fluid-122414-034353](https://doi.org/10.1146/annurev-fluid-122414-034353)

Sources of the numbers:

- Willis, A. P. & Barenghi, C. F. (2002). Hydromagnetic Taylor–Couette flow: numerical formulation and comparison with experiment. *J. Fluid Mech.* **463**, 361–375. [doi:10.1017/S0022112002001040](https://doi.org/10.1017/S0022112002001040), [arXiv](https://arxiv.org/abs/astro-ph/0207560). Its tables collect the values of older papers: the growth rate is from Barenghi (1991), the vortices are from Jones (1985).
- King, G. P., Li, Y., Lee, W., Swinney, H. L. & Marcus, P. S. (1984). Wave speeds in wavy Taylor-vortex flow. *J. Fluid Mech.* **141**, 365–390. [doi:10.1017/S0022112084000896](https://doi.org/10.1017/S0022112084000896)
