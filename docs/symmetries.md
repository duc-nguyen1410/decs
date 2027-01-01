# Imposed symmetries

This page explains how to search only for solutions with a given symmetry, and how to find the symmetry of a solution you already have. It is for everyone who uses `ECSSolver`.

A symmetry is a change that leaves the state as it was, for example a mirror or a shift by half the box. If you know that your solution has one, tell the solver. It then looks only among the states with this symmetry. This removes neutral directions (directions in which a solution can slide without changing, such as a shift) and usually speeds up convergence.

Set `solver.sigma` before calling `solve`:

```python
solver.sigma.load_from_file('examples/symmetry_pixz.sym')
# or: from decs.physics import Symmetry; solver.sigma = Symmetry(sx=-1, sz=-1)
```

## What a symmetry is made of

One symmetry is one line of numbers, `s sx sy sz ax ay az [rz]`, in a `.sym` file. It stands for

$$u(x,y,z) \to s\,u(s_x x + a_x,\ s_y y + a_y,\ s_z z + a_z).$$

| Number | Meaning |
|---|---|
| `s` | global parity. It is stored but not currently applied |
| `sx`, `sy`, `sz` | -1: reflection in this direction, 1: none |
| `ax`, `ay`, `az` | shift, as a fraction of the box. In round domains, use `turn` in the code ([Domains](domains.md)) |
| `rz` | optional (default 0): number of $90^\circ$ rotations about $z$, see [below](#rotations-about-z-and-helical-screw-states) |

Examples:

| File | Line | Symmetry |
|---|---|---|
| [symmetry_pix.sym](../examples/symmetry_pix.sym) | `1 -1 1 1 0 0 0` | reflection $x \to -x$ |
| [symmetry_pixz.sym](../examples/symmetry_pixz.sym) | `1 -1 1 -1 0 0 0` | reflections $x \to -x$ and $z \to -z$ |
| [symmetry_screw.sym](../examples/symmetry_screw.sym) | `1 1 1 1 0 0 0.25 1` | screw: rotation by $90^\circ$ about $z$, then shift by $L_z/4$ (3-D) |

A reflection also changes signs:

| Field | $x$- or $y$-reflection | $z$-reflection |
|---|---|---|
| velocity | the component in this direction flips | $w$ flips |
| scalars (temperature, salinity) | no change | flip |
| scalars named in `model.pseudoscalars` | flip | no change |

Pseudoscalars behave like the vertical vorticity. An example is the electric potential `Phi` of 3-D magnetoconvection.

## Several symmetries at once

A solution can have several symmetries $\sigma_1, \dots, \sigma_m$. To impose all of them, put a `SymmetryGroup` in `solver.sigma`:

```python
from decs.physics import Symmetry, SymmetryGroup
solver.sigma = SymmetryGroup().load_from_file('examples/symmetry_pixz_shiftreflect.sym')
# or several one-line files:  SymmetryGroup().load_from_file('symmetry_pixz.sym', 'symmetry_piz_taux0.5_tauz0.5.sym')
# or directly:                solver.sigma = [Symmetry(sx=-1, sz=-1), Symmetry(sz=-1, ax=0.5, az=0.5)]
```

**The file.** A `.sym` file with several symmetries has one per line. As in Channelflow's symmetry lists, an optional first line `% N` gives their number (lines starting with `%` or `#` are skipped). For example [symmetry_pixz_shiftreflect.sym](../examples/symmetry_pixz_shiftreflect.sym)

```
% 2
1 -1 1 -1 0 0 0
1 1 1 -1 0.5 0 0.5
```

imposes $(x, z) \to (-x, -z)$ and the shift-reflect $(x, z) \to (x + L_x/2,\ 1/2 - z)$ together. `Symmetry.load_from_file` refuses a file with several symmetries.

**What the solver does.** After each run of the flow it averages the state over all repetitions of each symmetry. The part that is not symmetric cancels. This average is the projection onto the symmetric states, and the map of the solver becomes

$$G(x) = P\,S(a)\,F^{T_p}(x), \qquad P = P_1 \cdots P_m, \qquad P_i = \frac{1}{n_i}\sum_{k=0}^{n_i-1} \sigma_i^k \quad (\sigma_i^{n_i} = 1).$$

Here $F^{T_p}$ is the flow map, $S(a)$ the shift, and the order $n_i$ is the number of times $\sigma_i$ must be applied to come back to the start. For a mirror $n_i = 2$ and $P_i = (1+\sigma_i)/2$; for two mirrors, $P = (1 + \sigma_1 + \sigma_2 + \sigma_1\sigma_2)/4$.

Details:

- Applying the product $\sigma_1\sigma_2$ alone would not do this: it only imposes the single symmetry $\sigma_1\sigma_2$.
- Directions that break any $\sigma_i$ are mapped to zero by $DG$, the derivative of $G$, so Newton cannot move along them.
- The orders $n_i$ come from the shifts and reflections (exact rational arithmetic). Override one with `group.add(sigma, order=n)`.
- The symmetries must commute: applying them in any order gives the same result. Others are rejected.
- A plain `Symmetry` is applied without averaging: $G = \sigma S F^{T_p}$.
- The run log lists every symmetry (`symmetry group: [...] [...]`). Continuation and `MultiShootECSSolver` use the same map.
- The [stability analysis](stability.md) removes all of them: it also finds modes that break the symmetries.

Impose every symmetry the solution has, not only one. This saves GMRES vectors with `stokes_precond_dt`: see [impose every symmetry](preconditioning.md#first-impose-every-symmetry-of-the-solution).

## Rotations about $z$ and helical (screw) states

**Rotations.** In 3-D, `Symmetry(rz=q)` rotates the state by $q \times 90^\circ$ about the $z$-axis through the origin (counter-clockwise seen from $+z$). The horizontal velocity turns with it:

$$[R\,q](x, y, z) = Q\,q\big(Q^{-1}(x, y),\ z\big), \qquad Q(x, y) = (-y, x), \qquad (u, v) \to (-v, u).$$

The box must be square, $L_x = L_y$ and $N_x = N_y$. The rotation then maps grid points to grid points, so the grid values only change places and the result is exact ([rotation.py](../decs/physics/rotation.py)). A `Symmetry` applies its reflections first, then the rotation, then the shifts. $R^2$ equals `Symmetry(sx=-1, sy=-1)`, and the equations of `SaltFinger` are invariant under $R$ (gravity is along $z$).

Other rotations are not symmetries of the box (continuous rotations need a cylinder) or of the equations (rotations about horizontal axes, other than the half-turns given by two reflections).

**The screw symmetry.** A screw turns while it moves forward. The screw symmetry rotates by $90^\circ$ and shifts by a quarter of the height:

$$\sigma_h = T_z(h L_z/4) \circ R, \qquad h = \pm 1 .$$

In the code it is `Symmetry(rz=1, az=0.25*h)`, or `screw_symmetry(h)` in [helical.py](../decs/tools/helical.py). Its order is 4.

A state with $\sigma_h x = x$ has no net mean flow and no planar shear. Its mean flow is a helix whose direction turns with height, $U(z) \propto (\cos 2\pi z/L_z,\ -h \sin 2\pi z/L_z)$. In detail: with $Z = U + iV$ the horizontally averaged flow, only the vertical modes $m = -h, 3h, -5h, \dots$ of $Z$ are present. $\sigma_h$ and $\sigma_h^{-1}$ (`rz=3, az=-0.25*h`) give the same set of states; $h = \pm 1$ are mirror images of each other.

| Function | Purpose |
|---|---|
| `model.symmetrize(x, sigma, n)` | projection $\frac1n\sum_k \sigma^k x$ onto the $\sigma$-invariant states ($\sigma^n = 1$) |
| `helical_guess(model_2d, model_3d, sigma, scale)` | 2-D state (e.g. TM1) extended uniformly in $y$ (`change_grid`), then projected; the projection halves the shear, `scale` restores it |
| `helical_diagnostics(model, x, sigma)` | mean-flow rms, `planar_fraction` (1 planar, 0 circular), `winding_number` (energy-weighted turns of the mean flow over $L_z$: $-h$ for the screw helix, 0 for planar shear), mean-flow and total helicity $\langle \boldsymbol{u}\cdot\nabla\times\boldsymbol{u}\rangle$, and $\lVert\sigma x - x\rVert/\lVert x\rVert$ |

**Searching for one.** With $\sigma_h$ imposed, $x$- and $y$-shifts are not neutral (they move the rotation axis) but the $z$-shift is, so search it (`Rzsearch=True`). For a screw-symmetric state a drift in $z$ is the same as a rotation of the pattern: a solution with $a_z \neq 0$ is a rotating wave, turning at $2\pi a_z/T_p$.

[find_helical.py](../examples/find_helical.py) builds the guess from TM1 or from a 3-D state, solves, and writes `helical_diagnostics.txt`. `find_symmetries` (next section) does not test rotations yet; check a state with `helical_diagnostics(model, x, screw_symmetry(h))`.

## Finding the symmetry of a solution

If you do not know the symmetry of a state $x$, let `find_symmetries(model, x)` ([symmetry_search.py](../decs/tools/symmetry_search.py)) try them. For every combination of reflections $R$ it finds the shift $a$ that brings the reflected state closest to $x$, that is, the smallest

$$\|S(a) R x - x\| / \|x\| .$$

It uses an FFT cross-correlation on the grid, then Newton refinement. Pure translations are tested for half-domain shifts only.

It returns all candidates, sorted by this distance. Each one has

- `symmetry`: a `Symmetry` that you can give to `solver.sigma`;
- `distance`: close to zero for a true symmetry;
- `center`: a shift that moves the state so that its mirror planes lie at the origin. After `model.apply_symmetry(x, Symmetry(**center))` the reflected directions need no shift, so standard `.sym` files such as `symmetry_pixz.sym` apply.

[find_symmetry.py](../examples/find_symmetry.py) prints the table, writes the best symmetry to `<state>_best.sym` and optionally saves the centered state.

For example, TM1 gives $x \to -x$ and the shift $(L_x/2, L_z/2)$ (distances $\sim 10^{-13}$); WF, PO3 and RPO2 give $(x, z) \to (-x, -z)$ about some point.

Only symmetries of the single state $x$ are found. A periodic orbit whose symmetry maps $x(t)$ to $x(t + T_p/2)$ needs $x$ compared with a later state instead.
