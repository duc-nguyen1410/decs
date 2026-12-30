"""
Follow an equilibrium while the box width Lx changes, with the stability of every point.

Continuation computes the branch point by point: it guesses the next point from the earlier ones, and
Newton's method corrects the guess. first_branch.py is a short example that runs in minutes.

This is a template for a LONG RUN (up to 500 points at 128 x 128). It needs a converged solution at
Lx = 0.6, called solution.nc, in the examples folder: for example a copy of Lx0.6_WF/solution.nc.

You get, in ContLx_up/: flow_properties.csv with one line per point, and a folder search-<i>/ with the
solution and the stability of point i.

Run from the examples folder:  mpiexec -n 4 python3 continuation.py
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent # Get decs paths
sys.path.insert(0, str(root_dir)) # Insert into sys.path

import logging
logger = logging.getLogger(__name__)
from physics import SaltFinger
from ecs_core import ECSSolver, Continuation

# 1. the flow. The width given in bounds is replaced by mu_start below.
sizes = (128, 128)
bounds = (0.5, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 2e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.use_CFL = True # let the time step adapt to the flow: runs faster

# 2. the solver that corrects each point
nsolver_params = {'max_iter': 5,
                  'tol': 1e-9,
                  'eps_t': 1e-5,
                  'eps_x': 1e-6,
                  'trust_radius': 20.0,
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': True,
                  'Neigen': 60,
                  'projectNeutralDrift': True}
nsolver = ECSSolver(model, nsolver_params)
nsolver.sigma.load_from_file('symmetry_pixz.sym')

# 3. the continuation. For a travelling wave or an orbit, also set 'Rzsearch', 'Tsearch', ... here.
cont_params = {'mu_name': 'Lx',           # the parameter that changes
               'odir': "ContLx_up/",
               'Tp': 0.2,
               'guess_error_min': 0.01,   # the step along the branch grows if the residual of the
               'guess_error_max': 50}     # guess is below the first value, shrinks above the second
Cont = Continuation(nsolver, cont_params)

# 4. start from the solution at mu_start; the first step is dmu
model.load_state('solution')
Cont.run_continuation(mu_start=0.6, dmu=0.005, n_steps=500, mu_target=0.3)
