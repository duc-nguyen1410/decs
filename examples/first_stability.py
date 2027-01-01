"""
Is an equilibrium stable? Compute how fast small disturbances of it grow or decay.

Every disturbance is a sum of modes, and each mode changes like exp(lambda t). The real part of lambda
is its growth rate: if one of them is positive, the equilibrium is unstable.

The equilibrium is the stored solution Lx0.6_WF. To be quick, the script moves it from its 128 x 128
grid to 32 x 32 and solves again there. (Use a finer grid for real work.)

You get: the growth rates on the screen, and in test_first_stability/ the solution and a folder
stability/ with all growth rates and the unstable modes.

Run from the examples folder:  python first_stability.py   (about 1.5 minutes on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import scipy.io
from decs.physics import SaltFinger
from decs import ECSSolver
from decs.tools import change_grid

# 1. load the stored equilibrium on its own grid (build=False: this model is not used to run the flow)
params = {'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 1e-3}
stored = SaltFinger(params=params, sizes=(128, 128), bounds=(0.6, 1.0), build=False)
stored.load_state('Lx0.6_WF/solution')

# 2. move it to the coarse grid: a very good guess there, but not yet a solution
model = SaltFinger(params=params, sizes=(32, 32), bounds=(0.6, 1.0))
x0 = change_grid(stored, model)

# 3. solve; with computeStability the growth rates follow as soon as the solution is found.
#    projectNeutralDrift leaves out the modes that only move the solution sideways (lambda = 0);
#    arnoldi_tol: stop when the leading growth rates are this accurate.
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 100.0, 'odir': 'test_first_stability/',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True,
                           'computeStability': True, 'projectNeutralDrift': True, 'arnoldi_tol': 1e-4})
solver.sigma.load_from_file('symmetry_pixz.sym')
xi, success, residual, norm, properties = solver.solve(x0, Tp=0.2)

# 4. read the result, most unstable first
growth_rates = scipy.io.mmread('test_first_stability/stability/growthrate.mtx').ravel()
for rate in growth_rates[:5]:
    print(f"lambda = {rate.real:+.3f} {rate.imag:+.3f} i", " unstable" if rate.real > 0 else " stable")
