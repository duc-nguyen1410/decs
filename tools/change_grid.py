"""
Move a state to another grid or another box size.

    model_old.load_state('solution')
    x_new = change_grid(model_old, model_new)
    model_new.save_state('solution_new', x_new)

How it works: every field is a sum of waves (Fourier modes; Chebyshev polynomials between walls).
Their coefficients are copied one by one. A finer grid gets zeros for the waves that the old grid did
not have; a coarser grid drops the waves that it cannot hold.

A new box size stretches the state: a wave that fits m times into the old box fits m times into the
new one. A 2-D state can be extended to 3-D: it then does not vary in y, and its velocity in y is 0.

The result is a good guess, not a solution: converge it again on the new grid.
"""

import numpy as np


def _mode_keys(basis, L):
    """Name every coefficient of a basis, so that the same one can be found on another grid.
    Fourier: (wavenumber index m, occurrence), since RealFourier stores a cos and a sin for each m.
    Chebyshev: (polynomial degree, 0). L is the length of the box in this direction."""
    if not hasattr(basis, 'wavenumbers'):
        return [(i, 0) for i in range(basis.size)]
    keys, seen = [], {}
    for m in np.rint(basis.wavenumbers*L/(2*np.pi)).astype(int):
        keys.append((m, seen.get(m, 0)))
        seen[m] = seen.get(m, 0) + 1
    return keys


def _index_map(keys_old, keys_new, nyquist=None):
    """Where the coefficients present on both grids are stored: (indices in the old array, indices
    in the new array). The modes with |m| = nyquist are left out."""
    pos = {k: i for i, k in enumerate(keys_old)}
    pairs = [(pos[k], i) for i, k in enumerate(keys_new) if k in pos and abs(k[0]) != nyquist]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def change_grid(model_old, model_new):
    """Copy the current state of model_old to the grid and box of model_new.

    Both must be the same physical model with the same field type (real or complex) and the same kind
    of z direction (periodic or between walls). model_new may be 3-D when model_old is 2-D.
    Returns the new state vector; it is also the current state of model_new."""
    if model_old.dist.dtype != model_new.dist.dtype or model_old.bounded != model_new.bounded:
        raise ValueError("models must have the same field type (real or complex) and the same z basis "
                         "(bounded or not)")
    if model_new.dim < model_old.dim:
        raise ValueError("cannot change a 3-D state to 2-D")

    if model_new.is_curved or model_old.is_curved:
        return _change_curved_grid(model_old, model_new)

    # which coefficients to copy, direction by direction
    directions_old = {d.name: (d.basis, d.length) for d in model_old.directions}
    maps = []
    for name, _, L_new, _, b_new in model_new.directions:
        keys_new = _mode_keys(b_new, L_new)
        if name in directions_old:
            b_old, L_old = directions_old[name]
            # the Nyquist mode of the coarser Fourier grid has no counterpart on the finer one
            nyquist = (min(b_old.size, b_new.size)//2
                       if hasattr(b_new, 'wavenumbers') and b_old.size != b_new.size else None)
            maps.append(_index_map(_mode_keys(b_old, L_old), keys_new, nyquist))
        else:                                    # y added to a 2-D state: ky = 0 only
            maps.append(_index_map([(0, 0)], keys_new))
    idx_old = np.ix_(*[m[0] for m in maps])
    idx_new = np.ix_(*[m[1] for m in maps])

    # copy them, field by field. Fields are matched by name: a 3-D model can have fields that the 2-D
    # one lacks (e.g. the electric potential Phi of magnetoconvection), which are set to zero
    old_by_name = {f.name: f for f in model_old.fields}
    for f_new in model_new.fields:
        c_new = np.zeros_like(f_new.allgather_data('c'))
        f_old = old_by_name.get(f_new.name)
        if f_old is None:
            f_new.load_from_global_coeff_data(c_new)
            continue
        c_old = f_old.allgather_data('c')
        vector = len(f_old.tensorsig) > 0
        if model_new.dim > model_old.dim:
            if vector:                           # (u, w) -> (u, 0, w)
                c_old = np.stack([c_old[0], np.zeros_like(c_old[0]), c_old[1]])
            c_old = np.expand_dims(c_old, axis=-2)   # y axis before z
        if vector:
            c_new[(slice(None),) + idx_new] = c_old[(slice(None),) + idx_old]
        else:
            c_new[idx_new] = c_old[idx_old]
        f_new.load_from_global_coeff_data(c_new)
    return model_new.get_state()


def _change_curved_grid(model_old, model_new):
    """change_grid in a disk, sphere, shell, ...: both models must have the same directions.

    Dedalus can give the values of a field on a finer grid. Both fields are put on one common grid, with
    the larger number of points in each direction, and the values are copied there."""
    names = [[(d.name, d.kind) for d in model.directions] for model in (model_old, model_new)]
    if names[0] != names[1]:
        raise ValueError(f"the domains differ: {names[0]} and {names[1]}")
    shapes = [np.array(model.get_grid_shape()) for model in (model_old, model_new)]
    common = np.maximum(*shapes)
    old_by_name = {f.name: f for f in model_old.fields}
    for f_new in model_new.fields:
        f_old = old_by_name[f_new.name]
        f_old.change_scales(tuple(common/shapes[0]))
        f_new.change_scales(tuple(common/shapes[1]))
        f_new.load_from_global_grid_data(f_old.allgather_data('g'))
    return model_new.get_state()
