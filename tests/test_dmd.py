"""dmd_periods must find the period and the drift of an orbit from less than one period of snapshots.

Two kinds of data: made-up waves, where the answer is known exactly, and the stored orbit PO3 of salt
fingers, started from a state that is not on the orbit."""
from pathlib import Path

import numpy as np
import pytest

from decs.physics import SaltFinger
from decs.tools import dmd_periods

ORBIT = Path(__file__).resolve().parent.parent/'examples'/'Lx0.8_PO3'/'solution'
PERIOD = 0.215225299953                                      # of PO3


@pytest.fixture(scope='module')
def model():
    return SaltFinger({'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0}, sizes=(32, 16),
                      bounds=(0.8, 1.0), build=False)


def made_up_orbit(model, times, period, drift):
    """A flow that repeats after `period`, shifted by `drift` (fraction of the box) in x."""
    w = 2*np.pi/period
    x = np.arange(32)[:, None]/32
    z = 2*np.pi*np.arange(16)[None, :]/16
    states = []
    for t in times:
        a = 2*np.pi*(x - 0.1 - drift*t/period)
        states.append([np.cos(a + k)*(2 + 0.3*np.cos(w*t + k)) + 0.2*np.cos(2*a + z)*np.sin(w*t)
                       + 0.1*np.sin(z + a)*np.cos(2*w*t + k) for k in range(4)])
    return np.array(states)


@pytest.mark.parametrize('drift, axes', [(0.0, ()), (0.0, ('x',)), (0.3, ('x',)), (-0.2, ('x',))])
def test_made_up_orbit(model, drift, axes):
    times = 5 + np.linspace(0, 1.2, 49)
    X = made_up_orbit(model, times, 1.5, drift)
    best = dmd_periods(model, times, X, window=1.2, shift_axes=axes)[0]
    assert best['Tp'] == pytest.approx(1.5, rel=0.01)
    assert best['t'] == times[best['i']]
    if axes:
        # As in ECSSolver: the state after one period, shifted by ax, is the first state
        assert best['ax'] == pytest.approx(drift, abs=0.01)


def test_uneven_times(model):
    """Snapshots of a simulation with a changing time step are not exactly evenly spaced."""
    rng = np.random.default_rng(0)
    times = np.linspace(0, 1.2, 49) + 0.1*1.2/48*rng.uniform(-1, 1, 49)
    X = made_up_orbit(model, times, 1.5, 0.0)
    assert dmd_periods(model, times, X, window=1.2)[0]['Tp'] == pytest.approx(1.5, rel=0.01)


def test_window_needs_enough_snapshots(model):
    X = made_up_orbit(model, np.arange(20.), 15, 0.0)
    with pytest.raises(ValueError, match='at least 8'):
        dmd_periods(model, np.arange(20.), X, window=4)
    with pytest.raises(ValueError, match='the series has 20'):
        dmd_periods(model, np.arange(20.), X, window=40)


def test_period_of_po3_from_most_of_one_period():
    """The flow starts 5 % off the orbit, and the series is shorter than the period."""
    model = SaltFinger({'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 6e-4, 'ext': '.nc'},
                       sizes=(128, 128), bounds=(0.8, 1.0))
    model.use_CFL = False
    model.load_state(str(ORBIT))
    x0 = model.get_state()
    times, states = [], []

    def record(solver):
        if solver.iteration % 6 == 0:
            times.append(solver.sim_time)
            states.append(model.current_state().reshape((-1,) + tuple(model.get_grid_shape())).copy())

    far = model.flow_map(x0, 0.08)                            # a state far along the orbit
    change = far - x0*(far @ x0)/(x0 @ x0)
    start = x0 + 0.05*np.linalg.norm(x0)*change/np.linalg.norm(change)
    model.flow_map(start, 0.95*PERIOD, callback=record)
    best = dmd_periods(model, times, np.array(states), window=0.9*PERIOD)[0]
    assert best['Tp'] == pytest.approx(PERIOD, rel=0.05)
