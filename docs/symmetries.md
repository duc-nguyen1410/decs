# Imposed symmetries

Restricting the search to a symmetry subspace removes neutral directions and usually speeds up convergence. Set `solver.sigma` before calling `solve`:

```python
solver.sigma.load_from_file('examples/symmetry_pixz.sym')
# or: from physics import Symmetry; solver.sigma = Symmetry(sx=-1, sz=-1)
```

A `.sym` file holds one line `s sx sy sz ax ay az [rz]` for $u(x,y,z) \to s\,u(s_x x + a_x,\ s_y y + a_y,\ s_z z + a_z)$, with an optional 8th value `rz` (default 0) for rotations about $z$ (below):

| File | Line | Symmetry |
|---|---|---|
| [symmetry_pix.sym](../examples/symmetry_pix.sym) | `1 -1 1 1 0 0 0` | reflection $x \to -x$ |
| [symmetry_pixz.sym](../examples/symmetry_pixz.sym) | `1 -1 1 -1 0 0 0` | reflections $x \to -x$ and $z \to -z$ |
| [symmetry_screw.sym](../examples/symmetry_screw.sym) | `1 1 1 1 0 0 0.25 1` | screw: rotation by $90^\circ$ about $z$, then shift by $L_z/4$ (3-D) |

Reflections flip the sign of the matching velocity component; a $z$-reflection also flips the sign of scalar fields. Scalars named in `model.pseudoscalars` (the electric potential `Phi` of 3-D magnetoconvection) behave like the vertical vorticity instead: they flip under an $x$- or $y$-reflection and not under a $z$-reflection. The global parity `s` is stored but not currently applied.

## Several symmetries at once

To impose several commuting symmetries $\sigma_1, \dots, \sigma_m$ together, put a `SymmetryGroup` in `solver.sigma`. The solver then uses

$$G(x) = P\,S(a)\,F^{T_p}(x), \qquad P = P_1 \cdots P_m, \qquad P_i = \frac{1}{n_i}\sum_{k=0}^{n_i-1} \sigma_i^k \quad (\sigma_i^{n_i} = 1),$$

the projection onto the states invariant under every $\sigma_i$ ($P_i = (1+\sigma_i)/2$ for an involution; for two, $P = (1 + \sigma_1 + \sigma_2 + \sigma_1\sigma_2)/4$). Applying the product $\sigma_1\sigma_2$ alone would not do this: it only imposes the single symmetry $\sigma_1\sigma_2$. Directions that break any $\sigma_i$ are mapped to zero by $DG$, so Newton cannot move along them. The orders $n_i$ come from the shifts and reflections (exact rational arithmetic, override with `group.add(sigma, order=n)`), and generators that do not commute are rejected. A plain `Symmetry` keeps the map $G = \sigma S F^{T_p}$, as before.

Imposing every symmetry the solution has, not only one, saves GMRES vectors with `stokes_precond_dt`: see [impose every symmetry](preconditioning.md#first-impose-every-symmetry-of-the-solution).

```python
from physics import Symmetry, SymmetryGroup
solver.sigma = SymmetryGroup().load_from_file('examples/symmetry_pixz_shiftreflect.sym')
# or several one-line files:  SymmetryGroup().load_from_file('symmetry_pixz.sym', 'symmetry_piz_taux0.5_tauz0.5.sym')
# or directly:                solver.sigma = [Symmetry(sx=-1, sz=-1), Symmetry(sz=-1, ax=0.5, az=0.5)]
```

A multi-symmetry `.sym` file has one symmetry per line; as in Channelflow's symmetry lists, an optional first line `% N` gives their number (lines starting with `%` or `#` are skipped). [symmetry_pixz_shiftreflect.sym](../examples/symmetry_pixz_shiftreflect.sym):

```
% 2
1 -1 1 -1 0 0 0
1 1 1 -1 0.5 0 0.5
```

imposes $(x, z) 	o (-x, -z)$ and the shift-reflect $(x, z) 	o (x + L_x/2,\ 1/2 - z)$ together. `Symmetry.load_from_file` refuses a file with several symmetries. The run log lists every generator (`symmetry group: [...] [...]`). Continuation and `MultiShootECSSolver` use the same map. The stability analysis removes all of them (below).

## Rotations about $z$ and helical (screw) states

In 3-D, `Symmetry(rz=q)` rotates the state by $q \times 90^\circ$ about the $z$-axis through the origin (counter-clockwise seen from $+z$), turning the horizontal velocity with it:

$$[R\,q](x, y, z) = Q\,q\big(Q^{-1}(x, y),\ z\big), \qquad Q(x, y) = (-y, x), \qquad (u, v) \to (-v, u).$$

It needs a square box, $L_x = L_y$ and $N_x = N_y$: the rotation then maps grid points to grid points and is an exact permutation of the grid values ([rotation.py](../physics/rotation.py)). A `Symmetry` is applied as shift $\circ$ rotation $\circ$ reflections. $R^2$ equals `Symmetry(sx=-1, sy=-1)`, and the equations of `SaltFinger` are invariant under $R$ (gravity is along $z$). Other rotations are not symmetries of the box (continuous rotations need a cylinder) or of the equations (rotations about horizontal axes, other than the half-turns given by two reflections).

The **screw symmetry** $\sigma_h = T_z(h L_z/4) \circ R$, $h = \pm 1$, is `Symmetry(rz=1, az=0.25*h)` (`screw_symmetry(h)` in [helical.py](../tools/helical.py)), of order 4. With $Z = U + iV$ the horizontally averaged flow, a state with $\sigma_h x = x$ has only the vertical modes $m = -h, 3h, -5h, \dots$ of $Z$: no net mean flow and no planar shear, but a helix whose direction turns with height, $U(z) \propto (\cos 2\pi z/L_z,\ -h \sin 2\pi z/L_z)$. $\sigma_h$ and $\sigma_h^{-1}$ (`rz=3, az=-0.25*h`) give the same subspace; $h = \pm 1$ are mirror images of each other.

| Function | Purpose |
|---|---|
| `model.symmetrize(x, sigma, n)` | projection $\frac1n\sum_k \sigma^k x$ onto the $\sigma$-invariant states ($\sigma^n = 1$) |
| `helical_guess(model_2d, model_3d, sigma, scale)` | 2-D state (e.g. TM1) extended uniformly in $y$ (`change_grid`), then projected; the projection halves the shear, `scale` restores it |
| `helical_diagnostics(model, x, sigma)` | mean-flow rms, `planar_fraction` (1 planar, 0 circular), `winding_number` (energy-weighted turns of the mean flow over $L_z$: $-h$ for the screw helix, 0 for planar shear), mean-flow and total helicity $\langle \boldsymbol{u}\cdot\nabla\times\boldsymbol{u}\rangle$, and $\lVert\sigma x - x\rVert/\lVert x\rVert$ |

With $\sigma_h$ imposed, $x$- and $y$-shifts are not neutral (they move the rotation axis) but the $z$-shift is, so search it (`Rzsearch=True`). For a screw-symmetric state a drift in $z$ is the same as a rotation of the pattern: a solution with $a_z \neq 0$ is a rotating wave, turning at $2\pi a_z/T_p$. [find_helical.py](../examples/find_helical.py) builds the guess from TM1 or from a 3-D state, solves, and writes `helical_diagnostics.txt`. `find_symmetries` does not test rotations yet; check a state with `helical_diagnostics(model, x, screw_symmetry(h))`.

## Finding the symmetry of a solution

`find_symmetries(model, x)` ([symmetry_search.py](../tools/symmetry_search.py)) tests every combination of reflections and, for each, finds the shift $a$ minimising $\|S(a) R x - x\| / \|x\|$ (FFT cross-correlation on the grid, then Newton refinement). Pure translations are tested for half-domain shifts only. It returns all candidates sorted by distance, each with a `Symmetry` in the convention of `solver.sigma` and a `center` shift: moving the state by `center` (`model.apply_symmetry(x, Symmetry(**center))`) removes the shift along the reflected directions, so standard `.sym` files such as `symmetry_pixz.sym` apply. [find_symmetry.py](../examples/find_symmetry.py) prints the table, writes the best symmetry to `<state>_best.sym` and optionally saves the centered state. For example, TM1 gives $x \to -x$ and the shift $(L_x/2, L_z/2)$ (distances $\sim 10^{-13}$); WF, PO3 and RPO2 give $(x, z) \to (-x, -z)$ about some point. Only symmetries of the single state $x$ are found: a periodic orbit whose symmetry maps $x(t)$ to $x(t + T_p/2)$ needs $x$ compared with a later state instead.
