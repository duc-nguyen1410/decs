# Domains

DECS is not tied to a box. A model creates the coordinates and bases of its domain as usual in Dedalus, and the solver, the symmetries, the files and the stability methods then work there. This page shows what each domain allows and how to write a model in it.

![A scalar in six domains](media/domains.png)

*A scalar stirred by a flow, computed with the test model of `tests/test_domains.py`. Red: positive, blue: negative.*

## Which domain, which options

| Domain | Dedalus basis | Grid directions | Shift or turn | Mirror |
|---|---|---|---|---|
| box, periodic | `RealFourier` in each direction | x, (y,) z | x, y, z | x, y, z |
| box between walls | the last one `ChebyshevT` | x, (y,) z | x, y | x, y, z |
| between two circles | `AnnulusBasis` | phi, r | phi | phi |
| disk | `DiskBasis` | phi, r | phi | phi |
| between two cylinders | `RealFourier` and `AnnulusBasis` | z, phi, r | z, phi | z, phi |
| pipe | `RealFourier` and `DiskBasis` | z, phi, r | z, phi | z, phi |
| surface of a sphere | `SphereBasis` | phi, theta | phi | phi, theta |
| shell | `ShellBasis` | phi, theta, r | phi | phi, theta |
| ball | `BallBasis` | phi, theta, r | phi | phi, theta |

Cylinders and pipes need the axis z **first**: Dedalus stops with an error for the order phi, r, z.

What works where:

| | Box | Other domains |
|---|---|---|
| `flow_map`, Newton, continuation in a parameter | yes | yes |
| Arnoldi and two-grid stability | yes | yes |
| Stokes preconditioning (`stokes_precond_dt`), `krylov_recycle` | yes | yes |
| `save_state`, `load_state`, `change_grid` | yes | yes |
| `advdiff_precond`, `solve_evp`, `stability_method='evp'` | yes | no, an error says so |
| quarter turns `Symmetry(rz=1)` | square boxes | no: use a turn, 0.25 of a full one |

## The names of the directions

In a box, the shifts are `ax`, `ay` and `az`, as fractions of the box lengths. The same letters are used for the mirrors (`sx`), the searches (`Rxsearch`) and the wave speeds (`cx`). In 2-D there is no y.

In a round domain, a shift along the angle is a **turn** about the axis, and its name is `turn`: 1 is a full turn. The axis of a pipe is called z, so a shift along the pipe is `az`.

```python
Symmetry(turn=1/6)             # six equal parts around the axis
Symmetry(az=0.5)               # pipe: a shift by half the length
Symmetry(sz=-1, turn=1/12)     # pipe: mirror along the axis, then a turn by half a wave

solver.solve(x, Tp=2.0, turn=0.1)                   # a wave that turns; first guess: 0.1 of a full turn in the time 2
solver.solve(x, Tp=2.0, Rzsearch=True, az=0.1)      # pipe: a wave that moves along the axis
```

Inside the solver, in its output and for mirrors, every direction has one of the three letters:

| | angle | the others |
|---|---|---|
| disk, two circles | x | z = r |
| pipe, two cylinders | y | z = z, x = r |
| sphere | x | z = theta |
| shell, ball | x | y = theta, z = r |

So a turn appears in the output as `ax` (in a pipe `ay`), and `cx` (`cy`) is the angular velocity, $2\pi a/T_p$. `Continuation` also uses these letters.

## How DECS handles the domains

Almost nothing in the solver is written for one domain. It works in three steps:

1. **The model creates its Dedalus bases**, e.g. a `DiskBasis`, in `create_domain`. This is the only code that you write for the domain, apart from the equations.
2. **[`decs/physics/domain.py`](../decs/physics/domain.py) reads the bases** and makes a list with one entry for each direction of the grid. Each entry has a *kind*.
3. **The rest of DECS only looks at the kind:**

| Kind | Example | Shift | Mirror |
|---|---|---|---|
| `periodic` | x in a box, z along a pipe | yes, by a part of the length | yes |
| `angle` | phi | yes: a turn about the axis | yes |
| `interval` | z between two walls | no | yes, about the middle |
| `latitude` | theta | no | yes, north and south |
| `radius` | r | no | no |

The equations are written with Dedalus operators (`grad`, `div`, `lap`), which know the curved coordinates. Newton's method, GMRES and Arnoldi only see the state as one long vector, so they are the same in every domain:

| Part of DECS | What changes with the domain |
|---|---|
| Newton, GMRES, Arnoldi | nothing |
| search for waves (`ax`, `turn`) | only a direction of the kind `periodic` or `angle` can be searched |
| symmetries | how the shift or the mirror is done, by kind |
| averages, e.g. the energy | the integral uses the true volume, so cells near the axis count less |
| `change_grid` | boxes copy coefficients, the other domains copy the values on a common finer grid |

To see the list of your model:

```python
for d in model.directions:
    print(d.name, d.kind, d.length)
```

A pipe prints

```
z periodic 5.026548245743669
phi angle 6.283185307179586
r radius None
```

## A model in another domain

Only `create_domain` differs from a model in a box. For a disk:

```python
def create_domain(self):
    if self.dist is None:                       # only once
        self.coords = de.PolarCoordinates('phi', 'r')
        self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
    self.bases = (de.DiskBasis(self.coords, shape=self.sizes, radius=1.0,
                               dealias=self.dealias, dtype=np.float64),)
```

The rest is as in [Adding a new problem](new_problem.md): fields, equations, flow properties. Three hints:

- **Pass `bounded=True`** if the last direction is r or theta.
- **Vector components** are in the order of the directions, e.g. $(u_\phi, u_r)$ in a disk. They follow the angle, so a turn does not mix them.
- **Between two circles or spheres**, put one tau term inside the gradient, as in [`decs/physics/taylor_couette.py`](../decs/physics/taylor_couette.py). With both tau terms in the momentum equation, the equations of the mean over the angle were singular in our tests, and the simulation ended in `nan`.

[`tests/test_domains.py`](../tests/test_domains.py) has one small model that runs in all nine domains. Copy its bases and tau terms as a start.

## What was tested

In each domain, with a diffusing scalar and vector:

- the decay of one mode, the steady state found by Newton and the growth rate from Arnoldi, against the exact solution;
- shifts, turns and mirrors, which must change the start and the end of a run in the same way;
- files, averages and the change of the grid.

Then a real flow in each kind of domain was compared with published results. Each page goes from the equations to the comparison, and you can copy it for your own flow:

| Domain | Flow | Solution | Page |
|---|---|---|---|
| box between walls | plane Couette flow | equilibria EQ1 to EQ10 | [plane Couette flow](plane_couette.md) |
| two cylinders | Taylor-Couette flow | Taylor vortices, wavy vortices | [Taylor-Couette flow](taylor_couette.md) |
| pipe, disk | Hagen-Poiseuille flow | decay rates, traveling wave | [pipe flow](pipe_flow.md) |
| surface of a sphere | jets driven by a force | critical Reynolds number, rotating wave | [jets on a sphere](sphere_flow.md) |
| shell, ball | rotating convection | rotating waves | [rotating convection](rotating_convection.md) |
