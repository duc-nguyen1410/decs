"""stability_method='stokes' (decs/ecs_core/stokes_stability.py): the growth rates of a 2-D equilibrium from
single implicit steps, started from the coarse grid, are those of the flow map, also for an
oscillating mode. Run: python -m pytest tests"""
from pathlib import Path
import numpy as np
import pytest
import scipy.io

pytest.importorskip("dedalus.public")
from decs.physics import SaltFinger, ThermohalineShear
from decs import ECSSolver
from decs.ecs_core.stability import _stability_arnoldi, stability

DATA = Path(__file__).resolve().parent/'data'/'salt_finger_32.npy'
OPTIONS = dict(projectNeutralDrift=True, save_log=False, stability_method='stokes', stokes_precond_dt=1.0, advdiff_precond=True,
               coarse_sizes=(24, 24), arnoldi_nconv=3, Neigen=150)


def solver_at(model, odir, Tp, **options):
    solver = ECSSolver(model, {**OPTIONS, 'odir': str(odir) + '/', **options})
    solver.Tp, solver.ax, solver.ay, solver.az = Tp, 0.0, 0.0, 0.0
    solver.Tsearch = solver.Rxsearch = solver.Rysearch = solver.Rzsearch = False
    return solver


@pytest.fixture(scope='module')
def finger():
    """Salt-finger equilibrium with one steady and one oscillating unstable mode."""
    model = SaltFinger({'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 4e-4, 'ext': '.nc'},
                       sizes=(32, 32), bounds=(0.6, 1.0))
    return model, np.load(DATA)


def test_same_modes_as_arnoldi(finger, tmp_path):
    model, x = finger
    np.random.seed(0)
    solver = solver_at(model, tmp_path, 0.02, arnoldi_tol=1e-6)
    xi = solver.pack_xi(x, 0.02)
    reference = _stability_arnoldi(solver, xi)[0][:3]
    assert np.abs(reference.imag).max() > 5                # an oscillating pair is among them
    stability(solver, xi)
    out = tmp_path/'stability'
    lam = scipy.io.mmread(out/'growthrate.mtx').ravel()
    np.testing.assert_allclose(np.sort_complex(lam), np.sort_complex(reference), atol=1e-2)
    mu = scipy.io.mmread(out/'eigenvalues.mtx').ravel()
    assert np.all(scipy.io.mmread(out/'residual.mtx').ravel()/np.abs(mu) < 1e-3)     # flow-map residuals
    for name in ('unstable_mode_0', 'unstable_mode_1', 'unstable_mode_1_imag'):
        assert list(out.glob(name + '.*'))


def test_refuses_what_it_cannot_do(finger, tmp_path):
    model, x = finger
    solver = solver_at(model, tmp_path, 0.02, stokes_precond_dt=None)
    with pytest.raises(ValueError, match='stokes_precond_dt'):
        stability(solver, solver.pack_xi(x, 0.02))
    solver = solver_at(model, tmp_path, 0.02)
    solver.Rxsearch = True
    with pytest.raises(ValueError, match='2-D equilibria'):
        stability(solver, solver.pack_xi(x, 0.02))
    shear = ThermohalineShear({'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'ext': '.nc'},
                              sizes=(8, 8, 8), bounds=(2*np.pi, np.pi, 1.0))
    solver = solver_at(shear, tmp_path, 0.02)
    with pytest.raises(ValueError, match='2-D equilibria'):
        stability(solver, solver.pack_xi(np.zeros(shear.size()), 0.02))
