# Physical models

This page lists the flows that DECS can compute, with their equations, parameters and boundary conditions. Read it to choose a model and to set its parameters. To add your own flow, see [Adding a new problem](new_problem.md).

| Model | Flow | File | Status |
|---|---|---|---|
| [`SaltFinger`](#salt-fingers-saltfinger) | salt fingers, periodic box | `physics/salt_finger.py` | validated |
| [`SaltFingerFraser`](#salt-fingers-in-units-of-the-finger-width-saltfingerfraser) | the same in other units, with reduced models | `physics/salt_finger_fraser.py` | validated |
| [`ThermohalineShear`](#thermohaline-shear-instability-thermohalineshear) | diffusive layering with a background shear, periodic box | `physics/thermohaline_shear.py` | validated |
| [`BoundedQuasiStaticMagnetoConvection`](#magnetoconvection-boundedquasistaticmagnetoconvection) | convection in a magnetic field, between walls | `physics/magneto.py` | validated |
| [`BoundedSaltFinger`, `DiffusiveConvection`, `ShearedDiffusiveConvection`, `WallShearedDiffusiveConvection`](#models-not-yet-validated) | other double-diffusive flows | `physics/double_diffusion.py` | not validated |
| [`BoundedQuasiStaticMagnetoConvection_SingleMode`](#single-mode-magnetoconvection) | magnetoconvection with one horizontal wave | `physics/magneto.py` | not validated |

## Creating a model

All models are imported from the `physics` package and take the same arguments:

```python
from physics import SaltFinger
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4}
model = SaltFinger(params, sizes=(128, 128), bounds=(0.6, 1.0), bounded=False, dealias=3/2, build=True)
```

| Argument | Meaning |
|---|---|
| `params` | dictionary with the physical parameters of the model and the run options (both below) |
| `sizes` | number of grid points `(Nx, Nz)` or `(Nx, Ny, Nz)` |
| `bounds` | size of the box `(Lx, Lz)` or `(Lx, Ly, Lz)` |
| `bounded` | `False` (default): periodic in $z$ (Fourier). `True`: walls at $z=0$ and $z=L_z$ (Chebyshev) |
| `dealias` | factor by which the grid is refined to compute products of fields (default 3/2) |
| `build` | `True` (default): set up the equations. `False`: skip that, for a model that only loads, regrids or compares states |

The directions $x$ and $y$ are always periodic. The fields are real (real Fourier bases). Only `solve_evp` needs complex fields, and it makes a complex copy of the model itself.

**Run options** also go into `params`. All models share them:

| Option | Default | Meaning |
|---|---|---|
| `init_dt` | `2e-4` | time step |
| `odir` | `'sim_output/'` | output folder |
| `ext` | `'.nc'` | format of saved states. `'.nc'` is preferred: it opens directly in ParaView and is fast to post-process. The other choice is `'.h5'` |
| `use_CFL` | `False` | choose the time step during the run, from the speed of the flow |
| `cadence`, `safety`, `threshold`, `min_change`, `max_change`, `max_dt` | `10`, `0.5`, `0.05`, `0.5`, `1.5`, `0.1` | settings of `use_CFL` |
| `save_snapshots`, `save_flowproperties`, `save_meanprofiles` | `False` | write a time history after a traveling wave or a periodic orbit has converged |

**State vector.** The solvers see the flow as one list of numbers: the grid values of the fields, one field after the other. The sections below give the order. The pressure is not part of it.

**Changing a parameter.** `model.set_param('Ra', 2e5)` changes a parameter of an existing model, and continuation uses it. It does not repeat what was computed from the parameters when the model was built. For the following changes make a new model instead:

| Model | Parameter | What would keep its old value |
|---|---|---|
| both magnetoconvection models with `scale_Ra_c` | `Q` | the critical Rayleigh number in the equations |
| `BoundedQuasiStaticMagnetoConvection_SingleMode` | `kx`, `ky` | the wavenumbers in the equations |
| `ThermohalineShear` with `infinite-Pr` | `Ri`, `Pr`, `Pe`, `Lambda` | $Ra$ in the momentum equation |
| `ShearedDiffusiveConvection` | `Ri`, `Lambda` | the background flow |
| `WallShearedDiffusiveConvection` | `Ri` | the background flow |

# Double-diffusive convection

Two things change the density of the fluid, temperature and salinity, and they diffuse at different speeds. This alone can drive a flow.

Each model splits the flow into a fixed **base state** ($\boldsymbol{U}_b, T_b, S_b$) and the **deviations** from it: velocity $\boldsymbol{u}$, temperature $\theta$, salinity $s$ and pressure $p$. The deviations are what DECS computes, saves and plots. The vertical velocity is $w$, and $\mathbf{e}_z$ points upwards.

All double-diffusive models share the class `DoubleDiffusion` (`physics/double_diffusion_base.py`), which creates the box and the fields. The state vector is `u`, `te` ($\theta$), `sa` ($s$), in this order.

Four parameters occur in several models:

```math
Ra=\frac{g\beta_T \Delta T^{*} H^{3}}{\kappa_T\nu}, \quad Pr=\frac{\nu}{\kappa_T}, \quad \tau=\frac{\kappa_S}{\kappa_T}, \quad R_\rho=\frac{\beta_T\Delta T^{*}}{\beta_S\Delta S^{*}}
```

$Ra$ (Rayleigh number) measures the thermal buoyancy, $Pr$ (Prandtl number) compares viscosity with the diffusion of heat, $\tau$ compares the diffusion of salt with that of heat, and $R_\rho$ (density ratio) compares the effects of temperature and salinity on the density. Some models use $\Lambda = 1/R_\rho$ instead.

## Salt fingers `SaltFinger`

Warm salty water lies above cold fresh water. A parcel that sinks loses its heat quickly but keeps its salt, so it sinks further. The box is periodic in all directions (`bounded=False`). The base state is

```math
\boldsymbol{U}_b=\boldsymbol{0},\quad T_b=S_b=z .
```

The equations, in units of the height $H$ and the diffusion of heat (velocity $\kappa_T/H$):

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u}+\boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + Pr\nabla^{2}\boldsymbol{u} + PrRa\left(\theta-R_\rho^{-1} s\right)\mathbf{e}_z,\\
    \partial_t \theta +\boldsymbol{u}\cdot\nabla \theta +w &= \nabla^{2} \theta,\\
    \partial_t s +\boldsymbol{u}\cdot\nabla s +w &= \tau\nabla^{2} s .
\end{aligned}
```

In a periodic box nothing fixes the averages, so they are set to zero:

```math
\iiint \boldsymbol{u} = \iiint \theta = \iiint s = 0 .
```

**Parameters:** `Ra`, `Pr`, `tau`, `Rrho`. Two options (default `False`) simplify the equations:

- `'stokes'`: no inertia. The terms $\partial_t \boldsymbol{u}$ and $\boldsymbol{u}\cdot\nabla\boldsymbol{u}$ are dropped (limit of infinite Prandtl number).
- `'temperature_feedback'`: the temperature equation becomes the steady balance $w = \nabla^2\theta$.

**Flow properties** (`model.get_flow_properties()`): the fluxes `Ft` $=\langle w\theta\rangle$ and `Fs` $=\langle ws\rangle$, the Nusselt and Sherwood numbers `Nu` and `Sh`, the viscous dissipation `D`, and the kinetic energy input by buoyancy `I`, with its parts from temperature `I_t` and salinity `I_s`.

```python
from physics import SaltFinger
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4, 'ext': '.nc'}
model = SaltFinger(params=params, sizes=(128, 128), bounds=(0.6, 1.0))
```

## Salt fingers in units of the finger width `SaltFingerFraser`

The same flow as `SaltFinger`, in the units of Fraser, van Kan, Knobloch, Julien & Liu (2025, JFM 1020 R1). Lengths are measured in finger widths and times in units of the diffusion of salt. Use it to compare with that paper, or for its reduced models. The full equations are

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u}+\boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + Sc\nabla^{2}\boldsymbol{u} + Sc\left(\theta-s\right)\mathbf{e}_z,\\
    \partial_t \theta +\boldsymbol{u}\cdot\nabla \theta +\frac{w}{\tau} &= \frac{1}{\tau}\nabla^{2} \theta,\\
    \partial_t s +\boldsymbol{u}\cdot\nabla s +(1+\epsilon)\,w &= \nabla^{2} s ,
\end{aligned}
```

with zero averages as above.

**Parameters:** the Schmidt number `Sc` $=\nu/\kappa_S = Pr/\tau$ (or `Pr` in its place), `tau`, and the supercriticality `eps` $=1/(R_\rho\tau)-1$, which is zero at the onset of convection in an unbounded domain. The parameter `model` chooses the equations:

| `model` | Equations |
|---|---|
| `'full'` (default) | the equations above |
| `'LPN'` | low Péclet number: $w=\nabla^2\theta$ in place of the temperature equation |
| `'IFSC'` | inertia-free salt convection: as `'LPN'`, and without $\partial_t \boldsymbol{u}$ and $\boldsymbol{u}\cdot\nabla\boldsymbol{u}$ |
| `'MIFSC'` | modified `'IFSC'`: only the horizontal mean flow keeps its inertia |

The flow properties have the same names as in `SaltFinger`. The top of `physics/salt_finger_fraser.py` gives the units, the equation numbers in the paper and the conversion to `SaltFinger`.

```python
from physics import SaltFingerFraser
params = {'Sc': 700.0, 'tau': 0.01, 'eps': 1.5, 'model': 'IFSC', 'init_dt': 1e-3}
model = SaltFingerFraser(params=params, sizes=(64, 64), bounds=(10.0, 20.0))
```

## Thermohaline-shear instability `ThermohalineShear`

Cold fresh water lies above warm salty water, and a horizontal flow with shear moves through it (Radko 2019, JFM). The box is periodic in all directions (`bounded=False`). The background flow is

$$\bar{U}(z) = \sin(2\pi z)\,\mathbf{e}_x .$$

Its period in $z$ is 1, so the height $L_z$ must be a whole number. Temperature and salinity of the base state decrease upwards with the slopes $-1$ and $-\Lambda$. The equations, in units of the wavelength and the amplitude of the background flow (in the equations $\bar U$ is its $x$ component):

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u} + \bar{U}\partial_x\boldsymbol{u} + w\,\bar{U}'\,\mathbf{e}_x + \boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + \frac{Pr}{Pe}\nabla^{2}\boldsymbol{u} + \frac{4\pi^2 Ri}{\Lambda-1}\left(\theta - s\right)\mathbf{e}_z,\\
    \partial_t \theta + \bar{U}\partial_x\theta + \boldsymbol{u}\cdot\nabla \theta - w &= \frac{1}{Pe}\nabla^{2} \theta,\\
    \partial_t s + \bar{U}\partial_x s + \boldsymbol{u}\cdot\nabla s - \Lambda w &= \frac{\tau}{Pe}\nabla^{2} s ,
\end{aligned}
```

with zero averages of $\boldsymbol{u}$, $\theta$ and $s$ as in `SaltFinger`.

**Parameters:** the Péclet number `Pe`, the Richardson number `Ri`, `Pr`, the density ratio `Lambda` and `tau`. Options (default `False`):

| Option | Equation it changes |
|---|---|
| `'stokes'` | momentum without inertia: no $\partial_t\boldsymbol{u}$, no background-shear terms, no $\boldsymbol{u}\cdot\nabla\boldsymbol{u}$ |
| `'infinite-Pr'` | the same balance divided by $Pr$: $0 = -\nabla p + \frac{1}{Pe}\nabla^2\boldsymbol{u} + \frac{Ra}{Pe^2}(\theta-s)\mathbf{e}_z$ with $Ra = 4\pi^2 Ri Pe^2/(Pr(\Lambda-1))$ |
| `'zero-temp-feedback'` | temperature without transport by the flow or the shear: $\partial_t\theta - w = \nabla^2\theta/Pe$ |
| `'fully-zero-temp-feedback'` | steady temperature balance $w = -\nabla^2\theta/Pe$ |

**Flow properties:** as in `SaltFinger`, and `I_shear`, the kinetic energy input by the background shear. `D` is the dissipation of the deviation $\boldsymbol{u}$ only.

```python
from physics import ThermohalineShear
params = {'Pe': 100.0, 'Ri': 1.0, 'Pr': 7.0, 'Lambda': 2.0, 'tau': 0.01, 'init_dt': 1e-4}
model = ThermohalineShear(params=params, sizes=(128, 128), bounds=(1.0, 1.0))
```

# Magnetoconvection

## Magnetoconvection `BoundedQuasiStaticMagnetoConvection`

A fluid that conducts electricity is heated from below in a strong vertical magnetic field. The motion drives a current $\boldsymbol{J}$, and the current together with the field gives a Lorentz force that brakes the flow. "Quasi-static" means that the magnetic field of the currents themselves is neglected. Then an electric potential $\Phi$ is enough to find the current.

The fluid lies between two walls (`bounded=True`). The base state is a fluid at rest whose temperature decreases upwards with the slope $-1$. The equations, in units of the height $H$ and the free-fall velocity $\sqrt{g\beta_T\Delta T^{*}H}$:

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u} + \boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\nabla^2\boldsymbol{u} + \theta\mathbf{e}_z + Q\sqrt{\frac{Pr}{Ra}}\boldsymbol{J}\times\mathbf{e}_z,\\
    \partial_t \theta + \boldsymbol{u}\cdot\nabla \theta - w &= \frac{1}{\sqrt{PrRa}} \nabla^2 \theta,\\
    \boldsymbol{J} &= -\nabla\Phi + \boldsymbol{u}\times\mathbf{e}_z, \qquad \nabla\cdot \boldsymbol{J} = 0 .
\end{aligned}
```

In 2-D the potential drops out and the Lorentz force is $\boldsymbol{J}\times\mathbf{e}_z = -u_x\mathbf{e}_x$. The state vector is therefore `u`, `te` in 2-D, but `u`, `Phi`, `te` in 3-D.

**Parameters:** `Ra`, `Pr` and the Chandrasekhar number `Q` (strength of the field),

```math
Ra=\frac{g\beta_T \Delta T^{*} H^{3}}{\kappa_T\nu}, \quad Pr=\frac{\nu}{\kappa_T}, \quad Q=\frac{B_0^{2} H^{2}}{\rho\nu\mu\eta} .
```

Options (default `False`):

- `'scale_Ra_c'`: `Ra` is given in units of the critical Rayleigh number $Ra_c(Q)$ at which convection starts (`critical_rayleigh` in `physics/magneto.py`). In the equations, $Ra$ is then `Ra` $\times Ra_c$.
- `'stress-free'`: type of the walls, as follows.

**Boundary conditions** at both walls:

| Condition | Equation |
|---|---|
| fixed temperature | $\theta=0$ |
| insulating (3-D) | $\partial_z\Phi=0$ |
| no-slip (default) | $\boldsymbol{u}=0$ |
| stress-free (`'stress-free': True`) | $w=0$, $\partial_z(u_x,u_y)=0$ |

**Flow properties:** the Nusselt number at the bottom wall `Nu_p`, the size of the temperature deviation `L2_temp` $=\langle\theta^2\rangle^{1/2}$, the viscous dissipation `D`, the kinetic energy input by buoyancy `I`, and the work of the Lorentz force `I_j`.

In 2-D simulations `Nu` and `Re` agree with Bader & Zhu (2023) within 0.4 % and 0.8 %.

```python
from physics import BoundedQuasiStaticMagnetoConvection
params = {'Ra': 2.0, 'Pr': 1.0, 'Q': 100.0, 'scale_Ra_c': True, 'stress-free': True, 'init_dt': 5e-3}
model = BoundedQuasiStaticMagnetoConvection(params=params, sizes=(64, 32), bounds=(1.0, 1.0), bounded=True)
```

# Models not yet validated

These models have not been checked against published results. Use them with care.

| Model | `params` | Known issues |
|---|---|---|
| `BoundedSaltFinger` (`bounded=True`) | `Ra`, `Pr`, `tau`, `Rrho`, `Ri`, optional `stress-free` | see the note on stress-free walls; `Ri` must be given, but no equation uses it |
| `DiffusiveConvection` (periodic) | `Ra`, `Pr`, `tau`, `Lambda` | cannot be built: `self.sigma` is undefined in its eigenvalue problem |
| `ShearedDiffusiveConvection` (periodic) | `Ra`, `Pr`, `tau`, `Lambda`, `Ri`, optional `stokes` | |
| `WallShearedDiffusiveConvection` (`bounded=True`) | `Ra`, `Pr`, `tau`, `Lambda`, `Ri`, `stress-free` (required) | see the note on stress-free walls |
| `BoundedQuasiStaticMagnetoConvection_SingleMode` (1-D, `bounded=True`) | `Ra`, `Pr`, `Q`, `kx`, `ky`, optional `stress-free`, `scale_Ra_c` | no $x$/$y$ symmetries or shifts; see [below](#single-mode-magnetoconvection) for no-slip walls |

**Stress-free walls** (`BoundedSaltFinger`, `WallShearedDiffusiveConvection`): nothing damps a uniform horizontal flow, so it is a neutral direction in addition to the shifts. Impose a symmetry that excludes it, e.g. `solver.sigma = Symmetry(sx=-1)` for rolls of `BoundedSaltFinger`; without one, Newton converges slowly. Arnoldi stability then lists a pair of small growth rates $\pm\epsilon$ (about $3\times10^{-3}$ in a test) that are numerically zero.

## The double-diffusive models

All four use the height $H$ and the free-fall velocity $\sqrt{g\beta_T\Delta T^{*}H}$ as units. Their equations have one common form:

```math
\begin{aligned}
    \nabla\cdot \boldsymbol{u} &= 0,\\
    \partial_t \boldsymbol{u} + \bar{U}\partial_x \boldsymbol{u} + w\,\bar{U}'\,\mathbf{e}_x+\boldsymbol{u}\cdot\nabla\boldsymbol{u} &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\nabla^2\boldsymbol{u} + b\,\mathbf{e}_z,\\
    \partial_t \theta + \bar{U}\partial_x \theta +\boldsymbol{u}\cdot\nabla \theta \pm w &= \frac{1}{\sqrt{PrRa}} \nabla^2 \theta,\\
    \partial_t s + \bar{U}\partial_x s +\boldsymbol{u}\cdot\nabla s \pm w &= \frac{\tau}{\sqrt{PrRa}}\nabla^2 s .
\end{aligned}
```

They differ in the base state, the buoyancy $b$ and the boundary conditions:

| Model | Base state $T_b=S_b$ | Sign of $w$ | Buoyancy $b$ | Background flow $\bar U$ | Vertical direction |
|---|---|---|---|---|---|
| `BoundedSaltFinger` | $z$ | $+$ | $\theta - s/R_\rho$ | 0 | walls |
| `DiffusiveConvection` | $-z$ | $-$ | $\theta - \Lambda s$ | 0 | periodic |
| `ShearedDiffusiveConvection` | $-z$ | $-$ | $\theta - \Lambda s$ | $\sqrt{(\Lambda-1)/Ri} \sin(2\pi z)$ | periodic, $L_z$ a whole number |
| `WallShearedDiffusiveConvection` | $-z$ | $-$ | $\theta - \Lambda s$ | $(z-L_z/2)/\sqrt{Ri}$ | walls |

With walls, $\theta=s=0$ at both of them, and either no-slip, $\boldsymbol{u}=0$ (`'stress-free': False`), or stress-free, $w=0$ and $\partial_z(u_x,u_y)=0$ (`'stress-free': True`). Periodic models have zero averages of $\boldsymbol{u}$, $\theta$ and $s$. The option `'stokes'` of `ShearedDiffusiveConvection` drops all terms on the left of the momentum equation.

```python
import numpy as np
from physics import WallShearedDiffusiveConvection
params = {'Ra': 1e4, 'Pr': 7.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 4.0, 'stress-free': False}
model = WallShearedDiffusiveConvection(params=params, sizes=(128, 128), bounds=(2*np.pi, 1.0), bounded=True)
```

## Single-mode magnetoconvection

`BoundedQuasiStaticMagnetoConvection_SingleMode` keeps only the horizontal average of the flow and one horizontal wave with the wavenumbers `kx` and `ky`. For the temperature, for example,

```math
\theta(x,y,z,t) = T_0(z,t) + \hat\theta(z,t)\,e^{i(k_x x + k_y y)} + \text{c.c.}
```

where c.c. is the complex conjugate. Only $z$ remains as a direction, so `sizes` and `bounds` have one entry each. The state vector is `u`, `v`, `w`, `U0`, `V0`, `te`, `T0`: the names with 0 are averages and real, the others are complex and stored as real part, then imaginary part. The equations are in the docstring of the class in `physics/magneto.py`.

**No-slip walls:** the model sets the average of the pressure amplitude to zero. For a flow without up-down symmetry this breaks mass conservation: in a test at $Ra=10^4$, $Q=0$, $k_x=3$, the error in $\nabla\cdot\boldsymbol{u}$ was a quarter of $k_x u$. Flows with up-down symmetry were not affected.

```python
import numpy as np
from physics import BoundedQuasiStaticMagnetoConvection_SingleMode
params = {'Ra': 2.0, 'Pr': 1.0, 'Q': 1e6, 'kx': 8*np.pi, 'ky': 0.0, 'scale_Ra_c': True,
          'stress-free': True, 'init_dt': 5e-3}
model = BoundedQuasiStaticMagnetoConvection_SingleMode(params=params, sizes=(32,), bounds=(1.0,), bounded=True)
```
