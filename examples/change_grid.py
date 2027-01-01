"""
Move a solution to another grid and/or box size.

Useful to test on a coarse grid (e.g. a 128 x 128 solution on 48 x 48 for the stability EVP), or to get
a first guess for another box width. The result is only a guess: converge it again on the new grid
with ECSSolver before using it (see find_eq.py).

You get: the state WF_Lx0.6_48x48.nc.

Run from the examples folder:  python3 change_grid.py
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent # Get decs paths
sys.path.insert(0, str(root_dir)) # Insert into sys.path

import logging
logger = logging.getLogger(__name__)
from decs.physics import SaltFinger
from decs.tools import change_grid

params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'ext': '.nc'}

# 1. the old state, on the grid and box it was computed on
model_old = SaltFinger(params=params, sizes=(128, 128), bounds=(0.6, 1.0), build=False)
model_old.load_state('Lx0.6_WF/solution')

# 2. the new grid (Nx, Nz) and box (Lx, Lz); for 3-D: (Nx, Ny, Nz) and (Lx, Ly, Lz)
model_new = SaltFinger(params=params, sizes=(48, 48), bounds=(0.6, 1.0), build=False)

# 3. move the state and save it
x_new = change_grid(model_old, model_new)
model_new.save_state('WF_Lx0.6_48x48', x_new)
