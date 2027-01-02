"""
Find a relative periodic orbit: a flow that repeats itself after a period Tp, but shifted sideways.

Three things are searched at once: a state on the orbit, the period Tp and the shift ax in x (as a
fraction of the box width, ax = dx/Lx).

The start is the stored orbit RPO2 (box width Lx = 0.8), which is already converged. It moves by half
a box per period. For a guess of your own see poincare_recurrence.py and docs/finding_po_rpo.md.

You get, in test_RPO/: solution.nc, output.log and snapshots of the orbit. Set computeStability to
True for the stability too.

Run from the examples folder:  mpiexec -n 4 python3 find_rpo.py
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent # Get decs paths
sys.path.insert(0, str(root_dir)) # Insert into sys.path

import logging
logger = logging.getLogger(__name__)
import numpy as np
from decs.physics import SaltFinger
from decs import ECSSolver

# 1. the flow (with fixed time steps, the default)
sizes = (128, 128)
bounds = (0.8, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 1e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.save_snapshots = True # save snapshots along the orbit for post-processing

# 2. the solver
nsolver_params = {'max_iter': 20,
                  'tol': 1e-9,
                  'trust_radius': 20.0,
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': False,
                  'Neigen': 60,                 # used only with computeStability
                  'projectNeutralDrift': True,  # used only with computeStability
                  'odir': "test_RPO/"}
nsolver = ECSSolver(model, nsolver_params)

# 3. the first guess
model.load_state('Lx0.8_RPO2/solution')
x0 = model.get_state()
logger.info(f"Initial state norm: {np.linalg.norm(x0)}")

# 4. solve: search for the period (from Tp) and for the shift in x (from ax)
solution, success, res, norm, properties = nsolver.solve(x0=x0, Tsearch=True, Rxsearch=True,
                                                         Tp=0.07380265343504276, ax=0.5)
