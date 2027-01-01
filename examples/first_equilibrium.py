"""
Find an equilibrium: a flow that does not change with time.

The flow is salt-finger convection: warm salty water above cold fresh water, in a box of width 0.6
and height 1. The first guess is a stored solution made 5 % too strong; Newton's method corrects it.
docs/how_newton_works.md explains this example step by step.

You get: test_first_equilibrium/solution.nc (the solution) and output.log (the residual of every step).

Run from the examples folder:  python first_equilibrium.py   (about 2 minutes on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/ and decs/ecs_core/
from decs.physics import SaltFinger
from decs import ECSSolver

# 1. the flow: salt fingers on a 128 x 128 grid
model = SaltFinger(params={'Ra': 1e5, 'Pr': 7.0, 'tau': 0.01, 'Rrho': 40.0, 'init_dt': 2e-4},
                   sizes=(128, 128), bounds=(0.6, 1.0))

# 2. a first guess: here a stored solution, made 5 % too strong on purpose
model.load_state('Lx0.6_WF/solution')
x0 = 1.05*model.get_state()

# 3. the solver and its options
solver = ECSSolver(model, {'tol': 1e-9, 'trust_radius': 100.0, 'odir': 'test_first_equilibrium/',
                           'stokes_precond_dt': 1.0, 'advdiff_precond': True})
solver.sigma.load_from_file('symmetry_pixz.sym')   # the solution is symmetric: x -> -x with z -> -z

# 4. solve. For an equilibrium any time Tp will do: the flow must be the same after it.
xi, success, residual, norm, properties = solver.solve(x0, Tp=0.2)
print(f"converged: {success}, residual {residual:.1e}")
print("properties of the flow:", properties)
