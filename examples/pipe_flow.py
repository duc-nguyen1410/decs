"""
Finds a traveling wave of pipe flow, starting from a state on the edge between laminar and turbulent flow.

The laminar flow in a pipe is stable, so this wave does not branch off from it. The start,
pipe_flow_edge.nc, was found with decs/tools/edge.py: this tool looks for the flow that becomes neither laminar nor
turbulent. On the edge the flow comes close to the wave, and Newton's method does the rest.

docs/pipe_flow.md explains the example.

Run from the examples folder:  mpiexec -n 8 python pipe_flow.py   (20 to 30 minutes)

On this small grid the speed of the wave is 1 % off. On 24 x 32 x 24 points it is 0.7613.
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import numpy as np
from decs.physics import PipeFlow, Symmetry, SymmetryGroup
from decs import ECSSolver

# 1. the model: Reynolds number and length of Willis, Cvitanovic and Avila (2013)
length = 2*np.pi/1.25
model = PipeFlow({'Re': 2400.0, 'init_dt': 0.04}, sizes=(16, 24, 16), bounds=(length, 2*np.pi, 1))     # z, phi, r
model.load_state('pipe_flow_edge')
x = model.get_state()

# 2. the symmetries: a shift by half a length with a mirror in the angle, and two equal parts around the pipe
symmetries = SymmetryGroup(Symmetry(sy=-1, az=0.5), Symmetry(turn=0.5))

# 3. Newton's method for a wave that moves along the pipe
Tp, speed = 10.0, 0.745                             # speed: a first estimate, from two states of the simulation
size = np.linalg.norm(x)
solver = ECSSolver(model, {'max_iter': 15, 'tol': 1e-8, 'gmres_rel_tol': 1e-2, 'krylov_dim': 150,
                           'trust_radius': 0.1*size, 'trust_radius_max': 0.3*size, 'odir': 'test_pipe_flow/'})
solver.sigma = symmetries
xi, success, residual, norm, properties = solver.solve(x, Tp=Tp, Rzsearch=True, az=speed*Tp/length)

# 4. compare with the published wave
model.set_state(xi)
values = model.get_flow_properties()
if model.dist.comm.rank == 0:
    print(f"found: {success}, residual {residual:.1e}")
    print(f"energy       {values['E']:.5f}   (published: 0.96159)")
    print(f"dissipation  {values['D']:.4f}    (published: 1.1191)")
    print(f"speed        {xi[-1]*length/Tp:.4f}    (published: 0.761)")
