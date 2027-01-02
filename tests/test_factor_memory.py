"""The memory of a simulation must not grow when its time step changes, and the results must stay the same."""
import subprocess, sys
import numpy as np
import pytest
from decs.physics import factor_memory

RUN = """
import logging, sys
import numpy as np
from decs.physics import PipeFlow, factor_memory
logging.disable(logging.INFO)
if sys.argv[1] == 'without': factor_memory._malloc_trim = None
model = PipeFlow({'Re': 1000., 'init_dt': .01}, sizes=(16, 12, 24), bounds=(10.47, 2*np.pi, 1))
def memory(): return int(open('/proc/self/statm').read().split()[1])*4096/1e6
x = 1e-3*np.random.default_rng(1).standard_normal(model.size())
for n in range(25):
    model.init_dt = .01*(1 + .001*n); x = model.flow_map(x, model.init_dt)
    if n == 0: start = memory()
np.save(sys.argv[2], x); print(memory() - start)
"""


@pytest.mark.skipif(factor_memory._malloc_trim is None, reason='only for the GNU C library')
def test_memory_stays_and_results_are_the_same(tmp_path):
    growth, state = {}, {}
    runs = {k: subprocess.Popen([sys.executable, '-c', RUN, k, str(tmp_path/f'{k}.npy')], stdout=subprocess.PIPE, text=True)
            for k in ('with', 'without')}
    for k, run in runs.items():
        growth[k] = float(run.communicate()[0].split()[-1]); state[k] = np.load(tmp_path/f'{k}.npy')
    print('growth in MB:', growth)
    assert growth['with'] < .3*growth['without']
    # two runs of the same code already differ by round-off, about 1e-14
    assert abs(state['with'] - state['without']).max() < 1e-12*abs(state['without']).max()
