"""
Guess periodic orbits from a short piece of a simulation, before the flow has come back.

    T, X = load_snapshots(model, 'run/snapshots', (20, 300))
    for g in dmd_periods(model, T, X, window=0.2, shift_axes=('x',)):
        solver.solve(X[g['i']].ravel(), Tsearch=True, Tp=g['Tp'], Rxsearch=True, ax=g['ax'])

The idea
--------
recurrences (timeseries.py) waits until the flow returns to an earlier state. An unstable orbit may
be left before that. Dynamic mode decomposition (DMD) needs only a part of the period: in a short
window of snapshots it finds the matrix A that best moves each snapshot to the next,

    x_{k+1} = A x_k,

and the eigenvalues exp(s dt) of A. Close to a periodic orbit with the frequency w = 2 pi/Tp, the
rates s lie close to 0, i w, 2 i w, ... A window in which they do is a guess for an orbit.

A flow that drifts while it repeats (relative periodic orbit) has no such rates. So each window is
first shifted to the best match with its middle snapshot; the shift over one period is part of the
guess. Method: Page & Kerswell, J. Fluid Mech. 886, A28 (2020), doi 10.1017/jfm.2019.1074.

In this file, X has the shape (n, C, *grid): n snapshots with C components on the grid.
"""
import numpy as np
from scipy.interpolate import CubicSpline

from .timeseries import _shift_axes, _spectra, _correlation, _min_over_shifts

MAX_JUMP = 0.2      # largest shift between two snapshots (fraction of the box); more is a wrong match


def dmd_periods(model, T, X, window, shift_axes=(), n_best=10, max_rank=20, longest=2.0):
    """Guess the periods of nearby periodic orbits from short windows of a simulation.

    T, X         the times and the states of load_snapshots
    window       length of one window in time. Good values: 0.7 to 1 times the expected period, with
                 at least 15 snapshots
    shift_axes   the directions in which the flow may drift, e.g. ('x',)
    n_best       how many guesses to keep
    max_rank     largest number of modes in a window
    longest      longest period that is accepted, in windows

    Returns dicts, best first: 'i' (the snapshot to start from, the middle of the window), 't', 'Tp',
    the shifts over one period ('ax', ...) and 'misfit' (mean distance of the rates from the
    multiples of i w, relative to w; 0 for an exact orbit)."""
    T = np.asarray(T, float)
    shift_axes, _ = _shift_axes(model, shift_axes)
    n = int(round(window/np.median(np.diff(T)))) + 1
    if n < 8 or n > len(T):
        raise ValueError(f"a window of {window} holds {n} snapshots; it needs at least 8, and the "
                         f"series has {len(T)}")
    guesses = []
    for start in range(0, len(T) - n + 1, max(1, n//10)):
        part = slice(start, start + n)
        states, shifts = _remove_drift(model, X[part], shift_axes)
        if states is None:
            continue
        found = _best_frequency(_modes(T[part], states, max_rank), 2*np.pi/(longest*window))
        if found is not None:
            misfit, w = found
            i = start + n//2
            drift = _drift_per_period(T[part], shifts, w)
            guesses.append({'i': i, 't': float(T[i]), 'Tp': float(2*np.pi/w), 'misfit': float(misfit),
                            **{'a' + name: float(a) for name, a in zip(shift_axes, drift)}})
    return _keep_different(guesses, n, n_best)


def _remove_drift(model, X, shift_axes):
    """Shift each snapshot of a window to the best match with the middle one.

    Returns the shifted states as the columns of a matrix, and the shifts (n, number of axes) in
    fractions of the box. Returns (None, None) if a shift jumps: then the match is not reliable."""
    n = len(X)
    if not shift_axes:
        return X.reshape(n, -1).T.astype(float), np.zeros((n, 0))
    spectra, norms = _spectra(model, X, shift_axes)
    middle = np.repeat(spectra[n//2:n//2 + 1], n, axis=0)
    C = _correlation(model, middle, spectra, shift_axes)
    _, shifts = _min_over_shifts(norms[n//2], norms, C, shift_axes)
    shifts = np.stack([shifts['a' + name] for name in shift_axes], axis=1)
    steps = np.diff(shifts, axis=0)
    steps -= np.round(steps)                           # the box is periodic: 0.49 -> -0.49 is a small step
    if np.abs(steps).max() > MAX_JUMP:
        return None, None
    shifts = np.vstack([shifts[:1], shifts[0] + np.cumsum(steps, axis=0)])
    Y = X.astype(float)
    for j, name in enumerate(shift_axes):
        axis = 2 + model.letters.index(name)
        size = X.shape[axis]
        k = np.fft.rfftfreq(size, 1/size)
        phase = np.exp(2j*np.pi*np.outer(shifts[:, j], k))
        phase = phase.reshape([n if a == 0 else len(k) if a == axis else 1 for a in range(X.ndim)])
        Y = np.fft.irfft(np.fft.rfft(Y, axis=axis)*phase, n=size, axis=axis)
    return Y.reshape(n, -1).T, shifts


def _modes(times, states, max_rank):
    """Modes of one window: a list with (rates s = growth + i frequency, energies of the modes), one
    pair for each number of modes tried. How many modes are right depends on the noise."""
    U, size, V = np.linalg.svd(states, full_matrices=False)
    size = size[:max_rank][size[:max_rank] > 1e-6*size[0]]
    motion = size[:, None]*V[:len(size)]                                   # the states in the modes U
    even = np.linspace(times[0], times[-1], len(times))                    # DMD needs equal time steps
    motion = CubicSpline(times, motion, axis=1)(even)
    before, after = motion[:, :-1], motion[:, 1:]
    U, size, V = np.linalg.svd(before, full_matrices=False)
    modes = []
    for r in range(3, min(len(size), len(times) - 2) + 1):
        A = U[:, :r].T @ after @ V[:r].T / size[:r]
        eigenvalues, vectors = np.linalg.eig(A)
        eigenvalues = eigenvalues.astype(complex)
        keep = np.abs(eigenvalues) > 1e-12
        rates = np.log(eigenvalues[keep])/(even[1] - even[0])
        shapes = U[:, :r] @ vectors[:, keep]                               # columns of length 1
        in_time = np.exp(np.outer(rates, even - even.mean()))
        # Fit motion = shapes diag(amplitudes) in_time to all snapshots of the window
        matrix = (shapes.conj().T @ shapes)*(in_time @ in_time.conj().T).conj()
        right = np.sum((shapes.conj().T @ motion)*in_time.conj(), axis=1)
        amplitudes = np.linalg.lstsq(matrix, right, rcond=1e-10)[0]
        modes.append((rates, np.abs(amplitudes)**2*np.sum(np.abs(in_time)**2, axis=1)))
    return modes


def _best_frequency(modes, lowest):
    """The frequency w > lowest for which all rates come closest to the multiples of i w.

    Each mode counts with its energy. So a multiple of the true frequency loses, because it does not
    explain the slow modes. The steady mode (rate nearest 0) is left out: it fits every w.
    Returns (misfit, w), or None if no mode oscillates without growing or decaying fast."""
    best = None
    for rates, energies in modes:
        moving = np.arange(len(rates)) != np.abs(rates).argmin()
        s, energy = rates[moving], energies[moving]
        slow = np.abs(s.real) < 0.1*np.abs(s.imag)
        for w in s.imag[slow & (s.imag > lowest)]:
            distance = np.abs(s - 1j*w*np.round(s.imag/w))/w
            misfit = np.sqrt(np.sum(energy*distance**2)/np.sum(energy))
            if best is None or misfit < best[0]:
                best = (misfit, w)
    return best


def _drift_per_period(times, shifts, w):
    """Shift over one period for each axis. The shift is a steady drift plus a part that repeats with
    the frequency w; both are fitted together."""
    t = times - times.mean()
    terms = np.stack([t, np.ones_like(t), np.cos(w*t), np.sin(w*t)], axis=1)
    drift = np.linalg.lstsq(terms, shifts, rcond=None)[0][0]*2*np.pi/w
    return drift - np.round(drift)


def _keep_different(guesses, n, n_best):
    """Sort the guesses by misfit. Leave out those close to a better one in both time and period."""
    kept = []
    for g in sorted(guesses, key=lambda g: g['misfit']):
        if len(kept) < n_best and all(abs(g['i'] - h['i']) > n//4 or abs(g['Tp']/h['Tp'] - 1) > 0.05
                                      for h in kept):
            kept.append(g)
    return kept
