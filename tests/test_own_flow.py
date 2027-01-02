"""The class of examples/my_own_flow.py: what comes from FluidModel works, and a missing optional method is named."""
import pathlib
import numpy as np
import pytest
from decs import ECSSolver, Continuation

FOLDER = pathlib.Path(__file__).parent.parent
EXAMPLE = (FOLDER/'examples'/'my_own_flow.py').read_text(encoding='utf8')
exec(EXAMPLE[:EXAMPLE.index('model = SineFlow(')])      # the class without the run


def flow_and_solution():
    model = SineFlow({'Re': 1., 'init_dt': .01}, sizes=(16, 16), bounds=(2*np.pi, 2*np.pi))
    model.u.change_scales(1); model.u['g'][0] = np.sin(model.dist.local_grid(model.bases[1]))
    return model, model.get_state()


@pytest.mark.parametrize('name, start', [('Re', 1.), ('Lx', 2*np.pi)])
def test_continuation(tmp_path, name, start):
    model, _ = flow_and_solution()
    branch = Continuation(ECSSolver(model, {'tol': 1e-8}), {'mu_name': name, 'odir': f'{tmp_path}/', 'Tp': .5})
    branch.run_continuation(mu_start=start, dmu=.1, n_steps=3)
    assert len(branch.mu_history) >= 3
    assert np.allclose(branch.mu_history[:2], [start, start + .1])
    model.u.change_scales(1)
    assert abs(model.u['g'][0] - np.sin(model.dist.local_grid(model.bases[1]))).max() < 1e-6    # exact for every Re, Lx


@pytest.mark.parametrize('option, method', [('save_snapshots', 'set_snapshots'), ('save_meanprofiles', 'set_meanprofiles'),
                                            ('save_flowproperties', 'set_flowproperties')])
def test_message_for_missing_output(option, method):
    model, x = flow_and_solution()
    setattr(model, option, True)
    with pytest.raises(NotImplementedError, match=method): model.save_time_dependent_solution(x, .02)


def test_message_for_missing_evp():
    model, x = flow_and_solution()
    with pytest.raises(NotImplementedError, match='build_evp_problem'): model.solve_evp(x)


def test_readme_shows_the_example():
    code = EXAMPLE[EXAMPLE.index('import numpy'):].rstrip()
    assert code in (FOLDER/'ReadMe.md').read_text(encoding='utf8')
