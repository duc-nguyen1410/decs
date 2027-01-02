"""
Follow an equilibrium while a parameter changes: here the width Lx of the box.

The solutions for all values of Lx form a curve, called a branch. Continuation computes it point by
point. It guesses the next point from the earlier ones, and Newton's method corrects the guess.

The branch starts at the stored solution Lx0.6_WF, moved to a coarse 32 x 32 grid to be quick.

You get, in test_first_branch/: flow_properties.csv with one line per point (Lx, Nusselt number...),
and a folder search-<i>/ with the solution of point i.

Run from the examples folder:  python first_branch.py   (about 2 minutes on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
from decs.physics import SaltFinger
from decs import ECSSolver, Continuation
from decs.tools import change_grid

# 1. load the stored equilibrium and move it to the coarse grid
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 1e-3}
stored = SaltFinger(params=params, sizes=(128, 128), bounds=(0.6, 1.0), build=False)
stored.load_state('Lx0.6_WF/solution')
model = SaltFinger(params=params, sizes=(32, 32), bounds=(0.6, 1.0))
model.set_state(change_grid(stored, model))   # the branch starts from the current state of the model

# 2. the solver that corrects each point
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 100.0,
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True})
solver.sigma.load_from_file('symmetry_pixz.sym')

# 3. follow the branch: start at Lx = 0.6, first step 0.005, 6 points
branch = Continuation(solver, {'mu_name': 'Lx', 'odir': 'test_first_branch/', 'Tp': 0.2})
branch.run_continuation(mu_start=0.6, dmu=0.005, n_steps=6)

# 4. the points of the branch
for Lx, norm in zip(branch.mu_history, branch.norm_history):
    print(f"Lx = {Lx:.4f}   size of the solution ||x|| = {norm:.3f}")
