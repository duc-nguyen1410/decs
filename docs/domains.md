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

## The names x, y and z

The solver has three names for directions, as in `ax`, `Rxsearch`, `sx`, `cx`. They stand for the **first, second and last** direction of the grid. In 2-D there is no y.

| | x | y | z |
|---|---|---|---|
| 3-D box | x | y | z |
| disk, two circles | phi | | r |
| pipe, two cylinders | z, the axis | phi | r |
| sphere | phi | | theta |
| shell, ball | phi | theta | r |

Along an angle, a shift is a **turn** about the axis:

```python
Symmetry(ax=0.25)          # box: shift by a quarter of the length. Disk, sphere, ball: a quarter turn
Symmetry(ay=1/6)           # pipe: a sixth of a turn, for a flow with six equal parts
Symmetry(sx=-1, ay=1/12)   # pipe: mirror along the axis, then a turn by half a wave

ECSSolver(model, {'Rxsearch': True, ...})   # disk, sphere, ball: a wave that turns
ECSSolver(model, {'Rysearch': True, ...})   # pipe: a wave that turns; Rxsearch: one that moves along the pipe
```

The wave speed in the output (`cx`, `cy`) is then the angular velocity, $2\pi a/T_p$.

If you are not sure, ask the model:

```python
for d in model.directions:
    print(d.name, d.kind, d.length, d.can_shift)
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
- **Between two circles or spheres**, put one tau term inside the gradient, as in [`physics/taylor_couette.py`](../physics/taylor_couette.py). With both tau terms in the momentum equation, the equations of the mean over the angle were singular in our tests, and the simulation ended in `nan`.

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
