"""Wall-bounded models (tau terms at the walls): a time step depends on the state only. The tau variables are
not in the state vector, so they must not appear in the explicit terms: Newton's finite differences would
compare steps with different leftover values (stalled steady_dt in 3-D magnetoconvection).
Run: python -m pytest tests"""
import numpy as np
import pytest

pytest.importorskip("dedalus.public")
from physics import BoundedQuasiStaticMagnetoConvection
from physics.double_diffusion import BoundedSaltFinger, WallShearedDiffusiveConvection

CASES = {
    'magnetoconvection': (BoundedQuasiStaticMagnetoConvection, {'Ra': 2.0, 'Pr': 1.0, 'Q': 1e6, 'scale_Ra_c': True, 'stress-free': True}),
    'salt finger': (BoundedSaltFinger, {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'Ri': 10.0}),
    'wall-sheared diffusive convection': (WallShearedDiffusiveConvection,
                                          {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Lambda': 2.0, 'Ri': 10.0, 'stress-free': False}),
}


@pytest.fixture(scope='module', params=CASES)
def model(request):
    cls, params = CASES[request.param]
    model = cls({**params, 'init_dt': 1e-3}, sizes=(16, 16), bounds=(1.0, 1.0), bounded=True)
    model.build_problems()
    model.use_CFL = False
    return model


@pytest.mark.parametrize('step', ['step_map', 'flow_map'])
def test_result_does_not_depend_on_the_previous_call(model, step):
    rng = np.random.default_rng(0)
    x, y = (v/np.linalg.norm(v) for v in (model.step_map(1e-3*rng.standard_normal(model.size()), 1.0) for _ in range(2)))
    f = (lambda s: model.step_map(s, 1.0)) if step == 'step_map' else (lambda s: model.flow_map(s, 0.01))
    f(x)
    first = f(x)
    f(y)
    assert 1e-3 < np.linalg.norm(first) < 1e3
    assert np.linalg.norm(f(x) - first) == 0
