"""
Find a periodic orbit by multiple shooting: for long or strongly unstable orbits.

The period is split into n_segments segments, each with its own initial state. Errors then grow only
over one segment and not over the whole period, which makes the problem easier than single shooting
(find_po.py). The arguments of solve and the output are the same; the first segment is the saved
solution. Choose n_segments ~ lambda*Tp/1.5 (lambda: largest Floquet / Lyapunov exponent), see
docs/finding_po_rpo.md. For a relative periodic orbit add Rxsearch=True and ax, as in find_rpo.py.

You get, in test_PO_multishoot/: solution.nc, output.log and the folder stability/.

Run from the examples folder:  python3 find_po_multishoot.py
(about 25 minutes on one core, mostly the stability analysis; the stored orbit PO3 is already converged,
so Newton stops at once: start from a perturbed state or another Tp to see it iterate)
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent # Get decs paths
sys.path.insert(0, str(root_dir)) # Insert into sys.path
import logging
logger = logging.getLogger(__name__)
import numpy as np
from decs.physics import SaltFinger
from decs import MultiShootECSSolver

# 1. the flow
sizes = (128, 128)
bounds = (0.8, 1.0)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0,
          'init_dt': 3e-4,
          'ext': '.nc'}
model = SaltFinger(params=params, sizes=sizes, bounds=bounds)
model.use_CFL = False # orbits: fixed time steps

# 2. the solver
n_segments = 3
nsolver_params = {'n_segments': n_segments,
                  'max_iter': 20,
                  'tol': 1e-9,
                  'trust_radius': 20.0*np.sqrt(n_segments), # bounds the step over all segments
                  'krylov_dim': 50,
                  'krylov_dim_min': 5,
                  'computeStability': True, # Floquet stability of the full period
                  'Neigen': 60,
                  'projectNeutralDrift': True,
                  'odir': "test_PO_multishoot/"}
nsolver = MultiShootECSSolver(model, nsolver_params)

# 3. the first guess
model.load_state('Lx0.8_PO3/solution')
x0 = model.get_state() # segments 2..m are built by integrating x0 over Tp/m each
logger.info(f"Initial state norm: {np.linalg.norm(x0)}")

# 4. solve: search for the period, starting from Tp
solution, success, res, norm, properties = nsolver.solve(x0=x0,
                                                         Tsearch=True,
                                                         Tp=0.21522529995179002)
