"""
Convection in a rotating ball: finds the wave of the benchmark of Marti et al. (2014), and its speed.

The ball is heated inside and rotates. Warm fluid rises in three columns that turn slowly about the axis. The
script lets the columns grow, and gives the result to Newton's method.

docs/rotating_convection.md explains the example, and shows the spherical shell too.

Run from the examples folder:  mpiexec -n 8 python rotating_convection.py
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import numpy as np
from decs.physics import BallConvection, Symmetry
from decs import ECSSolver

sizes = (32, 16, 16)       # phi, theta, r. With 24 x 12 points the flow did not settle
model = BallConvection({'E': 3e-4, 'Ra': 95.0, 'Pr': 1.0, 'init_dt': 2e-4}, sizes)
root = model.dist.comm.rank == 0

# 1. the temperature of the benchmark's start: three warm and three cold spots. The fluid is at rest
(_, phi), (_, theta), (_, r) = model.grid_axes()
te = 0.1*np.sqrt(35/np.pi)/8*r**3*(1 - r**2)*(np.cos(3*phi) + np.sin(3*phi))*np.sin(theta)**3
x = np.concatenate([np.zeros(3*te.size), te.ravel()])

# 2. let the flow settle, and measure how fast it turns
x = model.flow_map(x, 0.6)
T = 0.02
phase = lambda state: np.angle(np.fft.fft(state.reshape(4, *sizes)[3, :, 6, 6])[3])
speed = -np.angle(np.exp(1j*(phase(model.flow_map(x, T)) - phase(x))))/3/T
if root:
    print(f"simulation: angular velocity {speed:.3f}", flush=True)

# 3. Newton's method for a wave with three equal parts around the axis
solver = ECSSolver(model, {'max_iter': 8, 'tol': 1e-6, 'gmres_rel_tol': 1e-2, 'odir': 'test_rotating_convection/'})
solver.sigma = Symmetry(turn=1/3)
xi, success, residual, norm, properties = solver.solve(x, Tp=T, turn=speed*T/(2*np.pi))
model.set_state(xi)
values = model.get_flow_properties()
if root:
    print(f"Newton: found {success}, residual {residual:.1e}")
    print(f"kinetic energy    {values['Ekin']:.3f}   (benchmark: 29.121)")
    print(f"angular velocity  {2*np.pi*xi[-1]/T:.3f}   (benchmark: 25.942)")
