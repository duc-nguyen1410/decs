"""
Finds an equilibrium of plane Couette flow from a turbulent flow, and compares it with the literature.

No start file is needed. The script makes a random flow with the symmetries s1 and s2, lets it become
turbulent for a short time, and gives the last state to Newton's method. This is how Gibson, Halcrow &
Cvitanovic, J. Fluid Mech. 638, 243-266 (2009) found their equilibria. With seed = 1 the result is EQ1,
the lower branch of Nagata (1990). Other seeds and times lead to other equilibria, or to the laminar flow.

docs/plane_couette.md explains every step, from the equations to the comparison.

Run from the examples folder:  python plane_couette.py   (about 15 to 20 minutes on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import numpy as np
from decs.physics import PlaneCouette, Symmetry, SymmetryGroup
from decs import ECSSolver

seed = 1            # number of the random start
T_turbulent = 50    # how long the flow runs before Newton starts

# 1. the model: box and grid of the paper
Lx, Ly = 2*np.pi/1.14, 2*np.pi/2.5
model = PlaneCouette({'Re': 400.0, 'init_dt': 0.03125}, sizes=(32, 32, 33), bounds=(Lx, Ly, 2.0))

# 2. the symmetries of the solution (in the paper z is our y, and y is our z)
s1 = Symmetry(sy=-1, ax=0.5)                    # mirror in y, shift by half a box in x
s2 = Symmetry(sx=-1, sz=-1, ax=0.5, ay=0.5)     # half turn in the x-z plane, shift by half a box in x and y
group = SymmetryGroup(s1, s2)

# 3. a random start: a few large waves that vanish at the walls
rng = np.random.default_rng(seed)
grids = [np.ravel(basis.global_grid(model.dist, scale=1)) for basis in model.bases]
x, y, z = np.meshgrid(*grids, indexing='ij')
u = np.zeros((3,) + x.shape)
for component in u:
    for j, k, l in np.ndindex(3, 3, 3):
        amplitude, phase_xy, phase_z = rng.standard_normal(), 2*np.pi*rng.random(), 2*np.pi*rng.random()
        component += amplitude*np.cos(2*np.pi*(j*x/Lx + k*y/Ly) + phase_xy)*np.cos(l*np.pi*(z + 1)/2 + phase_z)
u *= (1 - z**2)**2
state = group.impose(model, model.flow_map(group.impose(model, u.ravel()), 0.125))   # makes div(u) = 0
state *= 0.45/model.l2norm(state)

# 4. the turbulent run. Round-off slowly breaks the symmetry, so impose it again every 5 time units
for t in range(5, T_turbulent + 1, 5):
    state = group.impose(model, model.flow_map(state, 5.0))
    print(f't = {t}: size of the deviation from the laminar flow {model.l2norm(state):.4f}', flush=True)

# 5. Newton's method, with one implicit time step instead of a run of the flow (Stokes preconditioning)
solver = ECSSolver(model, {'stokes_precond_dt': 2.0, 'stokes_krylov_dim': 500, 'max_iter': 30, 'tol': 1e-8,
                           'trust_radius': 0.2*np.linalg.norm(state),
                           'trust_radius_max': np.linalg.norm(state), 'odir': 'test_plane_couette/'})
solver.sigma = group
xi, success, residual, norm, properties = solver.solve(state, Tp=5.0)

# 6. compare with table 1 of the paper
published = {'EQ1': (0.2091, 0.1363, 1.429), 'EQ2': (0.3858, 0.0780, 3.044), 'EQ3': (0.1259, 0.1382, 1.318),
             'EQ4': (0.1681, 0.1243, 1.454), 'EQ5': (0.2186, 0.1073, 2.020), 'EQ7': (0.0935, 0.1469, 1.252),
             'laminar': (0.0, 0.1667, 1.0)}
if success:
    model.set_state(xi)
    found = model.get_flow_properties()
if success and model.comm.rank == 0:      # with mpiexec, only process 0 has these values
    values = [found[name] for name in ('norm', 'E', 'D')]
    distance = lambda name: np.sum(np.abs(np.subtract(published[name], values)))
    nearest = min(published, key=distance)
    print('             norm      E         D')
    print('found       ', '  '.join(f'{v:.4f}' for v in values))
    print(f'{nearest:12s}', '  '.join(f'{v:.4f}' for v in published[nearest]))
elif not success:
    print('Newton did not converge: try another seed or another time.')
