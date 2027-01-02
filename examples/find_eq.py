"""
Find an equilibrium (a flow that does not change with time) and its stability.

The start is the stored equilibrium WF (box width Lx = 0.6). It is already converged, so Newton stops
at once and nearly all the time goes into the stability analysis. Start from another state to see
Newton work. first_equilibrium.py is a shorter and faster first example.

You get, in test_EQ/: solution.nc, output.log and the folder stability/ (growth rates, unstable modes).

Run from the examples folder:  mpiexec -n 4 python3 find_eq.py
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

# 1. the flow: salt fingers in a box of width 0.6 and height 1
sizes = (128, 128)
bounds = (0.6, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 2e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.use_CFL = True # let the time step adapt to the flow: runs faster

# 2. the solver
nsolver_params = {'max_iter': 20,
                  'tol': 1e-9,
                  'trust_radius': 20.0,
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': True,
                  'Neigen': 60,                 # stability: number of Arnoldi vectors
                  'projectNeutralDrift': True,  # stability: leave out modes that only shift the solution
                  'odir': "test_EQ/"}
nsolver = ECSSolver(model, nsolver_params)
nsolver.sigma.load_from_file('symmetry_pixz.sym') # impose a specific symmetry

# 3. the first guess
model.load_state('Lx0.6_WF/solution')
x0 = model.get_state()
logger.info(f"Initial state norm: {np.linalg.norm(x0)}")

# 4. solve. Nothing else is searched: an equilibrium stays the same over any time Tp.
solution, success, res, norm, properties = nsolver.solve(x0=x0, Tp=0.2)
