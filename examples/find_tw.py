"""
Find a travelling wave (a flow that moves without changing its shape) and its stability.

Two things are searched at once: the state, and the distance az that it moves in z during the time Tp
(as a fraction of the box height). The speed of the wave is az*Lz/Tp.

The start is the stored travelling wave TM1 (box width Lx = 0.6), which is already converged.

You get, in test_TW/: solution.nc, output.log, snapshots of the moving wave and the folder stability/.

Run from the examples folder:  mpiexec -n 4 python3 find_tw.py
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
bounds = (0.6, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 2e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.use_CFL = True        # let the time step adapt to the flow: runs faster
model.save_snapshots = True # save snapshots of the wave, e.g. to make a video

# 2. the solver
nsolver_params = {'max_iter': 20,
                  'tol': 1e-9,
                  'trust_radius': 20.0,
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': True,
                  'Neigen': 60,
                  'projectNeutralDrift': True,
                  'odir': "test_TW/"}
nsolver = ECSSolver(model, nsolver_params)
nsolver.sigma.load_from_file('symmetry_pix.sym')

# 3. the first guess
model.load_state('Lx0.6_TM1/solution')
x0 = model.get_state()
logger.info(f"Initial state norm: {np.linalg.norm(x0)}")

# 4. solve: Rzsearch=True searches for the shift in z, starting from az
solution, success, res, norm, properties = nsolver.solve(x0=x0, Tp=0.2, Rzsearch=True,
                                                         az=-0.24463599362935448)
