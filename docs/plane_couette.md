# A complete example: from a new model to its validation

This page builds one model from nothing and checks it against published results. Follow the same steps for your own flow.

The flow is **plane Couette flow**: a fluid between two walls that move in opposite directions. It is the standard test in this field, because its equilibria have been published with many digits.

| Step | What you do | How you know it is right |
|---|---|---|
| [1](#1-write-down-the-problem) | write down the equations, units and boundary conditions | they are those of the paper |
| [2](#2-write-the-model) | write the model class | it builds without an error |
| [3](#3-test-the-model-before-you-search) | test it on flows with a known answer | the tests pass |
| [4](#4-give-the-symmetries) | give the symmetries of the solutions | the flow keeps them |
| [5](#5-find-a-solution) | find a solution with Newton's method | Newton converges |
| [6](#6-compare-with-the-literature) | compare numbers with the literature | the digits agree |
| [7](#7-compare-the-stability) | compare growth rates | the digits agree |
| [8](#8-follow-the-solutions-in-re) | follow the solutions while Re changes | the branches start where they should |
| [9](#9-check-the-grid) | repeat on a finer grid | the numbers do not change much |

**Files**

| File | Content |
|---|---|
| [`decs/physics/plane_couette.py`](../decs/physics/plane_couette.py) | the model |
| [`tests/test_plane_couette.py`](../tests/test_plane_couette.py) | the tests of step 3 |
| [`examples/plane_couette.py`](../examples/plane_couette.py) | steps 4 to 6 in one script, without any start file |

**References**

- **GHC 2009**: J. F. Gibson, J. Halcrow and P. Cvitanović, *Equilibrium and travelling-wave solutions of plane Couette flow*, J. Fluid Mech. 638, 243–266 (2009), [doi:10.1017/S0022112009990863](https://doi.org/10.1017/S0022112009990863), [arXiv:0808.3375](https://arxiv.org/abs/0808.3375). The equilibria EQ1 to EQ13.
- **Halcrow 2008**: J. Halcrow, *Charting the state space of plane Couette flow*, PhD thesis, Georgia Institute of Technology (2008). Growth rates, and where the branches start.
- **Channelflow**, [channelflow.ch](https://www.channelflow.ch): the code used in both. Its database of solutions was on channelflow.org.

## 1. Write down the problem

Before any code, write down four things. Most errors in a new model come from units and definitions, not from the program.

**Equations.** The laminar flow is $\bar u(z) = z$ along $x$. The unknown $\mathbf u$ is the *deviation* from it:

$$\nabla\cdot\mathbf u = 0, \qquad
\partial_t \mathbf u + \bar u\,\partial_x \mathbf u + w\,\mathbf e_x + \mathbf u\cdot\nabla\mathbf u = -\nabla p + \frac{1}{Re}\nabla^2\mathbf u .$$

We use the deviation because it is zero at the walls, and because $\mathbf u = 0$ is then the laminar flow.

**Units.** Length: half the distance between the walls. Speed: that of a wall. So the height is 2, and $Re =$ wall speed × half the distance / viscosity.

**Boundary conditions.** $\mathbf u = 0$ at both walls, periodic in $x$ and $y$, no mean pressure gradient.

**Directions.** In DECS, $z$ always points from wall to wall. Papers on this flow use $y$ for that. So:

| | along the flow | between the walls | across the flow |
|---|---|---|---|
| paper | $x$ | $y$ from −1 to 1 | $z$ |
| DECS | $x$ | $z$ from −1 to 1 | $y$ |

## 2. Write the model

A model is a class in `decs/physics/`. [Adding a new problem](new_problem.md) describes two ways. This flow has no temperature or salinity, so we take the second one and build on `FluidModel`. The class needs five functions.

### `__init__`: check the input, then create the domain and the fields

```python
class PlaneCouette(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=True, dealias=3/2, comm=None):
        if not bounded or bounds[-1] != 2:
            raise ValueError("PlaneCouette needs bounded=True and the height Lz = 2.")
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.create_domain()
        self.build_fields()
```

The equations are built by themselves afterwards; do not do it here. The check stops a wrong height at once, instead of giving a wrong result later.

### `create_domain`: coordinates and basis functions

```python
    def create_domain(self):
        names = ('x', 'z') if self.dim == 2 else ('x', 'y', 'z')
        if self.dist is None:      # only once: every new distributor leaks MPI communicators
            self.coords = de.CartesianCoordinates(*names)
            self.dist = de.Distributor(self.coords, dtype=np.float64, comm=self.comm)
        kinds = [de.RealFourier]*(self.dim - 1) + [de.ChebyshevT]
        ends = [(0, L) for L in self.bounds[:-1]] + [(-1, 1)]
        self.bases = tuple(kind(self.coords[name], size=N, bounds=end, dealias=self.dealias)
                           for kind, name, N, end in zip(kinds, names, self.sizes, ends))
```

Fourier waves in the periodic directions, Chebyshev polynomials between the walls. `self.bounds` holds the *lengths* of the box. Where each direction starts is your choice: the other models of DECS start at 0, here $z$ runs from −1 to 1, so that all formulas look like those of the paper. The solver, the symmetries and the stability tools work with both.

`create_domain` runs again when the size of the box changes, but `self.dist` must be created only once.

### `build_fields`: the unknowns, and the state vector

```python
    def build_fields(self):
        self.p = self.dist.Field(name='p', bases=self.bases)
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]
```

`self.fields` is the **state vector**: what you must know to continue the flow. The velocity comes first. The pressure is not part of it, because it follows from the velocity.

### `build_ivp_problem`: the equations

This is the main part. The lines with the equations look almost like the paper:

```python
        self.ivp_problem = de.IVP([self.p, self.u, tau_p, tau_u1, tau_u2], namespace=ns)
        self.ivp_problem.add_equation("trace(grad_u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        self.ivp_problem.add_equation("dt(u) + baru*dx(u) + w*ex + grad(p) - (1/Re)*lap_u + lift(tau_u2) = - u@grad(u)")
        self.ivp_problem.add_equation("u(z='left') = 0")
        self.ivp_problem.add_equation("u(z='right') = 0")
```

Four things to know:

- **Left and right side.** The linear terms are on the left (implicit: stable also for large time steps), the nonlinear term is on the right (explicit).
- **Tau terms** (`tau_u1`, `tau_u2`, `tau_p`). Each boundary condition is one more equation, so it needs one more unknown. Here: two walls, so two vector unknowns; and one number for `integ(p) = 0`, which fixes the free constant of the pressure.
- **`grad(u)` on the right, not `grad_u`.** `grad_u` contains a tau term. The tau terms are not in the state vector. If they enter the explicit terms, a time step depends on what was computed before, and Newton's method stalls.
- **Parameters are fields.** `self.Re_param` is a field with the value of `Re`. `set_param('Re', 350)` then changes it in place, which continuation needs. If your model computes something else from a parameter, such as a background flow, list that parameter in `rebuild_params`. Here $\bar u$ does not depend on `Re`, so there is nothing to list.

Also set `self.shear_velocity = baru*ex`. DECS adds this background flow when it chooses the time step.

### `get_flow_properties`: the numbers to compare

Use the definitions **of the paper you compare with**. GHC 2009 uses the total flow $\mathbf U = \bar u\,\mathbf e_x + \mathbf u$ and scales $D$ and $I$ so that the laminar flow has the value 1:

| Name | Definition | Laminar flow |
|---|---|---|
| `norm` | $\langle\lvert\mathbf u\rvert^2\rangle^{1/2}$, deviation only | 0 |
| `E` | $\tfrac12\langle\lvert\mathbf U\rvert^2\rangle$, energy of the total flow | 1/6 |
| `D` | $\langle\lvert\nabla\times\mathbf U\rvert^2\rangle$, dissipation | 1 |
| `I` | mean of $\partial_z U$ at the two walls, energy input | 1 |

$\langle\cdot\rangle$ is the volume average. These numbers obey $dE/dt = (I - D)/Re$, so **an equilibrium has $I = D$**. This gives a free check in every later step.

### Optional functions

This model needs none of them:

| Function or property | Write it if |
|---|---|
| `set_snapshots`, `set_flowproperties`, `set_meanprofiles` | you want output files from long simulations, or [the history of a periodic orbit or traveling wave](finding_po_rpo.md#export-an-orbit) for your own post-processing |
| `build_evp_problem` | you want growth rates from an eigenvalue problem (small 2-D grids) |
| `slow_scalars` | a scalar diffuses slowly, for `advdiff_precond` |
| `rebuild_params` | the model computes something from a parameter |
| `z_shift_symmetry = False` | the box is periodic in $z$, but the equations depend on $z$ |

### Register the model

In [`decs/physics/__init__.py`](../decs/physics/__init__.py), import the class and add its name to `__all__`:

```python
from .plane_couette import PlaneCouette
```

## 3. Test the model before you search

Do not start with Newton's method. If the model is wrong, Newton can still converge, to a solution of the wrong equations. First test flows with a known answer. Each of these tests takes a few seconds and finds a different kind of error:

| Test | Known answer | Finds errors in |
|---|---|---|
| laminar flow, $\mathbf u = 0$ | norm 0, $E = 1/6$, $D = I = 1$ | the definitions |
| flow along the walls that depends on $z$ only, $\sin \pi z$ | decays like $e^{-\pi^2 t/Re}$ | viscosity, units, walls |
| any smooth 3-D flow | $dE/dt = (I - D)/Re$ | the shear and nonlinear terms |
| the symmetries of step 4 | flow of the mirrored state = mirrored flow | signs, directions |

```bash
python -m pytest tests/test_plane_couette.py
```

**Use a smooth, resolved flow in the energy test.** Our first version started from random noise on a coarse grid. The two sides then differed by 0.25 %. With a smooth flow and 33 points between the walls they agree to 2 parts in $10^9$. So the error was in the test, not in the model. When a test fails by a little, find the reason; do not just accept a larger error.

## 4. Give the symmetries

Most known equilibria of this flow have symmetries. Using them makes the search easier: there are fewer directions in which the flow can escape.

| GHC 2009, in the axes of the paper | In DECS |
|---|---|
| $s_1$: $[u, v, w](x, y, z) \to [u, v, -w](x + L_x/2,\; y,\; -z)$ | `Symmetry(sy=-1, ax=0.5)` |
| $s_2$: $[u, v, w](x, y, z) \to [-u, -v, w](-x + L_x/2,\; -y,\; z + L_z/2)$ | `Symmetry(sx=-1, sz=-1, ax=0.5, ay=0.5)` |
| $s_3 = s_1 s_2$ | `Symmetry(sx=-1, sy=-1, sz=-1, ay=0.5)` |
| $\tau_{xz}$: half a box in $x$ and across | `Symmetry(ax=0.5, ay=0.5)` |

`sx`, `sy`, `sz` are mirrors, `ax`, `ay` are shifts as a fraction of the box. Remember that $y$ and $z$ are exchanged. Combine several symmetries in a group:

```python
from decs.physics import Symmetry, SymmetryGroup
S = SymmetryGroup(Symmetry(sy=-1, ax=0.5), Symmetry(sx=-1, sz=-1, ax=0.5, ay=0.5))
```

| Group | Solutions |
|---|---|
| $s_1, s_2$ | EQ1 to EQ6 |
| $s_1, s_2, \tau_{xz}$ | EQ7, EQ8 |
| $s_3$ | EQ9, EQ10, EQ11 |

See [Symmetries](symmetries.md) if you do not know the symmetries of your solution.

## 5. Find a solution

Newton's method needs a first guess. There are two common sources:

- **A turbulent flow.** Run the flow and give some of its states to Newton. This needs no data from others. GHC 2009 made 28 such searches, from states 25 time units apart.
- **A known solution**, from a coarser grid, another parameter value or another code. Move it to your grid and converge it again. If it comes from another code, check three things: the order of the directions, the points between the walls, and whether the field is the total flow or the deviation.

[`examples/plane_couette.py`](../examples/plane_couette.py) uses the first way:

```bash
cd examples
python plane_couette.py
```

It makes a random flow with the symmetries $s_1, s_2$, runs it for 50 time units and calls the solver:

```python
solver = ECSSolver(model, {'stokes_precond_dt': 2.0, 'stokes_krylov_dim': 500, 'max_iter': 30, 'tol': 1e-8,
                           'trust_radius': 0.2*np.linalg.norm(state), 'odir': 'test_plane_couette/'})
solver.sigma = group
xi, success, residual, norm, properties = solver.solve(state, Tp=5.0)
```

**How we chose the options**

- **`stokes_precond_dt`**: Newton uses one large implicit time step instead of a run of the flow, so it is much cheaper. We tried 2, 10 and 50 from the same turbulent state. The value 2 reduced the residual best. Try a few values for your own flow.
- **`stokes_krylov_dim`**: with the default of 200 vectors, GMRES stopped too early at the third Newton step and the solver went back to the slower flow map. 500 to 600 was enough here.
- **`trust_radius`**: the longest first correction. Far from a solution, use a part of the size of the state (here 20 %).
- **`Tp`**: for an equilibrium any time will do. It is only used for the last check with the normal flow.

**Do not expect every search to work.** Many end in the laminar flow, because the turbulence in such a small box dies out. Use several random starts and many states.

Our own searches, from turbulent flows with the three symmetry groups at different times. "Too slow" means that GMRES did not reach its tolerance with 500 vectors, and the search did not finish in the time we gave it:

<!-- SEARCHES -->
| Result of the search | Searches |
| --- | --- |
| EQ1 | 5 |
| EQ3 | 2 |
| EQ7 | 3 |
| laminar flow | 7 |
| stopped: too slow | 5 |
| **all searches** | 22 |
<!-- /SEARCHES -->

## 6. Compare with the literature

We took the ten fields EQ1 to EQ10 of the Channelflow database, on its grid of 32 × 35 × 32 points, and asked two questions.

**1. Is the solution of the other code also a solution in ours?** Run each field for one time unit, without any solving. An exact equilibrium does not change. This is the strongest test: it checks every term of the equations at once.

**2. What does our Newton solver find from there?** Converge the field with DECS and compare the numbers.

<!-- TABLE -->
|  | Re | change of the field in one time unit | D of the field | D, DECS solution | D, paper | norm, DECS solution | norm, paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EQ1 | 400 | 2e-06 | 1.4293 | 1.4293 | 1.429 | 0.2091 | 0.2091 |
| EQ2 | 400 | 2e-05 | 3.0437 | 3.0437 | 3.044 | 0.3858 | 0.3858 |
| EQ3 | 400 | 1e-04 | 1.3177 | 1.3177 | 1.318 | 0.1259 | 0.1259 |
| EQ4 | 400 | 5e-05 | 1.4537 | 1.4537 | 1.454 | 0.1681 | 0.1681 |
| EQ5 | 400 | 1e-03 | 2.0201 | 2.0193 | 2.020 | 0.2186 | 0.2186 |
| EQ6 | 330 | 1e-03 | 2.8185 | 2.7628 | 2.818 | 0.2717 | 0.2751 |
| EQ7 | 400 | 4e-04 | 1.2523 | 1.2521 | 1.252 | 0.0936 | 0.0935 |
| EQ8 | 270 | 1e-04 | 3.6719 | 3.6719 | – | 0.3466 | – |
| EQ9 | 400 | 1e-04 | 1.4048 | 1.4047 | 1.404 | 0.1565 | 0.1565 |
| EQ10 | 400 | 3e-05 | 2.3721 | 2.3721 | 2.373 | 0.3285 | 0.3285 |
<!-- /TABLE -->

The *change of the field* is relative to its size. "..." means that the run is not finished. The database holds EQ6 at Re = 330 and EQ8 at Re = 270; the paper does not list EQ8 at this Re.

**EQ11 without a field from others.** The paper has an eleventh equilibrium. We did not take it from the database, but followed EQ10 through its start to EQ11 ([step 8](#8-follow-the-solutions-in-re)):

| EQ11, Re = 400 | norm | E | D |
|---|---|---|---|
| DECS | 0.4049 | 0.0803 | 3.4322 |
| paper | 0.4049 | 0.0803 | 3.432 |

![The ten equilibria](media/couette_equilibria.png)

*Deviation of the velocity along x in the plane half-way between the walls. Red: faster than the laminar flow, blue: slower.*

## 7. Compare the stability

A growth rate describes how fast a small disturbance grows. It tests the linearised flow, so it can find errors that the comparison of D misses. We use Arnoldi iteration ([Stability](stability.md)) with runs of 8 time units.

The letters give the symmetry of the disturbance under $s_1$, $s_2$, $s_3$: S for symmetric, A for antisymmetric. (EQ9, EQ10 and EQ11 have only $s_3$.) Compare each mode with the published mode **of the same symmetry**, not only by its place in the list.

<!-- STABILITY -->
|  | symmetry | DECS | Halcrow 2008 |
| --- | --- | --- | --- |
| EQ1 | SSS | 0.05012 | 0.05012 |
|  | ASA | -0.00200 | -0.00201 |
|  | AAS | -0.00660 | -0.00660 |
|  | SAA | -0.00693 | -0.00693 |
| EQ2 | AAS | 0.05558 | 0.05558 |
|  | SSS | 0.03253 ± 0.10704i | 0.03253 ± 0.10704i |
|  | SAA | 0.01606 ± 0.03924i | 0.01606 ± 0.03924i |
|  | SAA | 0.01530 ± 0.34413i | 0.01529 ± 0.28418i (folded) |
| EQ3 | SSS | 0.03398 ± 0.01798i | 0.03398 ± 0.01796i |
|  | SAA | 0.00923 | 0.00918 |
|  | ASA | 0.00886 | 0.00886 |
|  | ASA | -0.00388 | -0.00388 |
| EQ4 | ASA | 0.03065 | 0.03065 |
|  | SSS | 0.02620 ± 0.05638i | 0.02620 ± 0.05638i |
|  | SSS | 0.01837 | 0.01837 |
|  | SAA | 0.01742 | 0.01741 |
| EQ5 | SSS | 0.07196 ± 0.04082i | 0.07212 ± 0.04075i |
|  | SAA | 0.06217 | 0.06210 |
|  | ASA | 0.06155 | 0.06162 |
|  | SSS | 0.02128 ± 0.07324i | 0.02073 ± 0.07355i |
| EQ6 | SSS | 0.12311 | 0.12722 |
|  | SAA | 0.08011 | 0.08462 |
|  | ASA | 0.08320 | 0.08337 |
|  | SAA | 0.06094 ± 0.25360i | 0.06342 ± 0.25525i |
| EQ7 | SSS | 0.07071 | 0.07072 |
|  | ASA | 0.00658 | 0.00661 |
|  | SAA | 0.00267 | 0.00304 |
|  | SSS | -0.00473 ± 0.02665i | -0.00488 ± 0.02635i |
| EQ8 | SSS | 0.08183 ± 0.41757i | 0.08182 ± 0.21076i (folded) |
|  | SAA | 0.07879 ± 0.28978i | 0.07879 ± 0.28977i |
|  | ASA | 0.06782 | 0.06782 |
|  | AAS | 0.06253 ± 0.43502i | 0.06252 ± 0.19330i (folded) |
| EQ9 | S | 0.02630 ± 0.04209i | 0.02630 ± 0.04209i |
|  | A | 0.02529 | 0.02530 |
|  | S | 0.01934 | 0.01934 |
|  | A | 0.01030 | 0.01031 |
| EQ10 | S | 0.12350 ± 0.07685i | 0.12348 ± 0.07687i |
|  | A | 0.11502 ± 0.08569i | 0.11502 ± 0.08568i |
|  | A | 0.07449 | 0.07437 |
|  | S | 0.05572 ± 0.08149i | 0.05571 ± 0.08149i |
| EQ11 | S | 0.14085 ± 0.10426i | 0.14084 ± 0.10428i |
|  | A | 0.13441 ± 0.09646i | 0.13443 ± 0.09651i |
|  | S | 0.09662 ± 0.12339i | 0.09663 ± 0.12339i |
|  | A | 0.03451 ± 0.35318i | 0.03450 ± 0.27511i (folded) |
<!-- /STABILITY -->

![Growth rates and frequencies](media/couette_spectra.png)

Each circle is one mode of DECS, each cross a published one. Modes to the right of the grey line grow. The mode at zero is no real disturbance: it only moves the solution sideways.

**Fast oscillations need a short flow time.** Arnoldi sees a mode only at the start and at the end of a time $T$. A frequency above $\pi/T$ then looks like a smaller one, as a wheel in a film seems to turn slowly. The growth rate stays right. The leading mode of EQ8 shows this:

| EQ8, leading mode | flow time | largest visible frequency $\pi/T$ | frequency found |
|---|---|---|---|
| Halcrow 2008 | 10 (our conclusion) | 0.314 | 0.2108 |
| DECS | 8 | 0.393 | 0.3678 |
| DECS | 4 | 0.785 | **0.4176** |

Only 0.4176 explains all three numbers: $2\pi/8 - 0.4176 = 0.3678$ and $2\pi/10 - 0.4176 = 0.2108$. The table above gives such modes with the corrected frequency, and marks the published value as *folded*. For your own flow, repeat the stability with half the flow time if a frequency comes close to $\pi/T$.

One value does not agree well: the third growth rate of EQ7 is 0.00267, the published one 0.00304. We have not found the reason yet.

## 8. Follow the solutions in Re

A solution exists only above a certain Reynolds number. There, two solutions start together, an upper and a lower branch. [Continuation](continuation.md) follows a solution to this point: it changes Re in small steps and starts each Newton solve from the solutions before.

![Dissipation D of the solutions as Re changes](media/couette_branches.png)

The lines are the solutions of DECS. The two solutions of a pair form one line, which turns back where they start. The circles are the published values, and the dashed lines the published Re where a pair of solutions starts.

The lowest Re that DECS reached, compared with the published start:

<!-- BRANCHES -->
| solution | lowest Re in DECS | published start |
| --- | --- | --- |
| EQ1 | 218.1 | 218.5 |
| EQ2 | 218.3 | 218.5 |
| EQ3 | 364.2 | 364 |
| EQ4 | 363.8 | 364 |
| EQ5 | 327.2 | 326 |
| EQ6 | 327.3 | 326 |
| EQ7 | 234.4 | 235 |
| EQ8 | 234.3 | 235 |
| EQ10, EQ11 | 348.2 | 348 |
<!-- /BRANCHES -->

The last points lie close to the start, not exactly on it: there the two solutions of a pair are almost equal, and Newton's method finds it hard to tell them apart. DECS can end a little below the published value, because both numbers depend on the grid.

**Where our lines end early.** Upwards we followed EQ8 only to Re = 362: at larger Re, Newton's method did not converge on this grid.

**Past the start with `'pseudo-arclength'`.** The first run of EQ10, with the standard method `'arclength'`, stopped at Re = 349.8, a little before its start. We continued it with `'continuation_type': 'pseudo-arclength'`, which is made for such places ([Continuation](continuation.md)). The next point was at Re = 348.2, and from there the branch goes up again as EQ11. Five points and one last solve lead to Re = 400, where D agrees with the published value.

**EQ9 starts in another way.** It does not appear with a partner, but splits off from EQ4 and loses the symmetries $s_1$ and $s_2$. We can see this in the solutions themselves:

| Re | how much EQ9 changes under $s_1$ |
|---|---|
| 378.7 | 30 % |
| 370.6 | 10 % |
| 365.9 | 2 × 10⁻⁷ %: the run has arrived on EQ4 |

Close to such a point, the square of this change falls to zero along a straight line. This gives a start at Re ≈ 369.6. The published value is 370.

## 9. Check the grid

EQ6 is the most demanding case: its D differs from the published value by 2 %. So we converged it again on a finer grid:

| EQ6 at Re = 330 | D | I |
|---|---|---|
| DECS, 32 × 32 × 35 | 2.7628 | 2.7628 |
| DECS, 48 × 48 × 49 | 2.7619 | 2.7619 |
| Channelflow field and paper, about 32³ | 2.818 | |

The value of DECS changes by only 0.03 %. So the coarse grid of DECS is not the reason for the difference. We have not found the reason yet.

EQ7 at Re = 400 does not change either: D = 1.2521 on both grids. On the finer grid $I$ and $D$ agree to 1 part in $10^6$, on the coarse grid only to 1 part in $10^4$.

## Which solver technique is fastest here?

<!-- TECHNIQUES -->
| Newton, EQ1 from Re 400 to 350 (16 × 16 × 25) | time steps | runs of the flow |
| --- | --- | --- |
| flow map | 27,200 | 85 |
| flow map + Krylov recycling | 27,200 | 85 |
| Stokes preconditioning | 1,119 | 2 |
<!-- /TECHNIQUES -->

Time steps are a fair measure, because they do not depend on how busy the computer is. Advection–diffusion preconditioning is not in the table: it needs a slowly diffusing scalar, which this flow does not have. The `'stokes'` eigenvalue solver is for 2-D cases only.

## Checklist for your own model

1. Equations, units, boundary conditions and directions are written in the docstring of the class.
2. The state vector `self.fields` holds everything that is needed to continue the flow, the velocity first.
3. No tau term appears on the right side of an equation.
4. Every parameter that continuation may change is a field `<name>_param`, or is listed in `rebuild_params`.
5. `get_flow_properties` uses the definitions of the reference.
6. The rest state, one decaying flow and one balance (energy, heat, ...) are tested.
7. The symmetries are tested: flow of the turned state = turned flow.
8. At least one published solution is reproduced: its numbers, its growth rates, and how it changes with a parameter.
9. The result is repeated on a finer grid.
10. The tests are in `tests/`, so that later changes cannot break the model unnoticed.
