"""
Find a periodic orbit (a flow that repeats itself after a period Tp) and its stability.

Two things are searched at once: a state on the orbit, and the period Tp.

The start is the stored periodic orbit PO3 (box width Lx = 0.8), which is already converged. For a
guess of your own see docs/finding_po_rpo.md; for long or strongly unstable orbits see
find_po_multishoot.py.

You get, in test_PO/: solution.nc, output.log, snapshots of the orbit and the folder stability/.

Run from the examples folder:  mpiexec -n 4 python3 find_po.py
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

# 1. the flow
sizes = (128, 128)
bounds = (0.8, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 3e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.use_CFL = False       # orbits: fixed time steps
model.save_snapshots = True # save snapshots along the orbit for post-processing
# (set model.save_flowproperties = True to also save Nu, energies, ... along the orbit)

# 2. the solver
nsolver_params = {'max_iter': 20,
                  'tol': 1e-9,
                  'trust_radius': 20.0,
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': True,
                  'Neigen': 60,
                  'projectNeutralDrift': True,
                  'odir': "test_PO/"}
nsolver = ECSSolver(model, nsolver_params)

# 3. the first guess
model.load_state('Lx0.8_PO3/solution')
x0 = model.get_state()
logger.info(f"Initial state norm: {np.linalg.norm(x0)}")

# 4. solve: Tsearch=True searches for the period, starting from Tp
solution, success, res, norm, properties = nsolver.solve(x0=x0, Tsearch=True, Tp=0.21522529995179002)
