"""
Read the states that a simulation saved as snapshots.

    t, x = load_snapshot(model, 'run/snapshots', 120.0)      # state vector nearest t = 120
    T, X = load_snapshots(model, 'run/snapshots', (20, 300)) # X[i].ravel() is a state vector

The files are those of Dedalus, e.g. written with model.set_snapshots: a folder with
<name>_s1.h5, <name>_s2.h5, ... in which each field is stored under its name in model.fields.
The grid of the model must be the grid of the snapshots.
"""
from pathlib import Path
import numpy as np
import h5py


def snapshot_files(folder):
    """List the files <name>_s<k>.h5 in folder in the order of writing (s2 before s10)."""
    files = [f for f in Path(folder).glob('*_s*.h5') if f.stem.rsplit('_s', 1)[-1].isdigit()]
    if not files:
        raise FileNotFoundError(f"no snapshot files *_s<k>.h5 in {folder}")
    return sorted(files, key=lambda f: int(f.stem.rsplit('_s', 1)[-1]))


def _read(model, h, index):
    """Read one snapshot (index: a number) or several (index: a slice) from the open file h.
    Returns an array (..., C, *grid), where C counts the components of all fields, in the order of
    the model. So .ravel() of one snapshot is a state vector."""
    parts = []
    for field in model.fields:
        data = h['tasks'][field.name][index]
        if len(field.tensorsig) == 0:                    # scalar: add a component axis
            data = np.expand_dims(data, -model.dim - 1)
        parts.append(data)
    out = np.concatenate(parts, axis=-model.dim - 1)
    if out.shape[-model.dim:] != tuple(model.get_grid_shape()):
        raise ValueError(f"snapshot grid {out.shape[-model.dim:]} differs from the model grid "
                         f"{tuple(model.get_grid_shape())}")
    return out


def load_snapshot(model, folder, t, tol=None):
    """Read the snapshot nearest to the time t. Returns (its time, its state vector).
    With tol, stop with an error if no snapshot lies within tol of t."""
    best = None
    for f in snapshot_files(folder):
        with h5py.File(f, 'r') as h:
            times = h['scales/sim_time'][:]
            if len(times) == 0:
                continue
            k = int(np.argmin(np.abs(times - t)))
            if best is None or abs(times[k] - t) < abs(best[0] - t):
                best = (float(times[k]), f, k)
    if best is None or (tol is not None and abs(best[0] - t) > tol):
        raise ValueError(f"no snapshot near t = {t}" + (f" (nearest {best[0]:.4f})" if best else ""))
    with h5py.File(best[1], 'r') as h:
        return best[0], _read(model, h, best[2]).ravel().astype(np.float64)


def load_snapshots(model, folder, t_range=(-np.inf, np.inf), dtype=np.float32):
    """Read all snapshots with t_range[0] <= t < t_range[1].
    Returns (T, X): the n times, and the states as an array (n, C, *grid), where C counts the
    components of all fields. float32 (default) halves the memory of long series."""
    T, X = [], []
    for f in snapshot_files(folder):
        with h5py.File(f, 'r') as h:
            times = h['scales/sim_time'][:]
            idx = np.flatnonzero((times >= t_range[0]) & (times < t_range[1]))
            if len(idx) == 0:
                continue
            a, b = idx[0], idx[-1] + 1
            X.append(_read(model, h, slice(a, b)).astype(dtype))
            T.append(times[a:b])
    if not T:
        raise ValueError(f"no snapshots with {t_range[0]} <= t < {t_range[1]} in {folder}")
    return np.concatenate(T), np.concatenate(X)
