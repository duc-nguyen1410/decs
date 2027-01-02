"""
Finds a wave on the surface of a sphere: three jets become unstable, and a wave appears that turns about the axis.

A steady force drives three jets along the circles of latitude. The script
    1. computes the growth rates of the jets at two Reynolds numbers, and from them the critical one,
    2. lets the flow run above it until it has settled on a wave,
    3. gives this wave to Newton's method.

docs/sphere_flow.md explains the example.

Run from the examples folder:  python sphere_flow.py   (about 2 minutes on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import numpy as np
import scipy.io
from decs.physics import SphereFlow, Symmetry
from decs import ECSSolver

model = SphereFlow({'Re': 26.0, 'Omega': 0.0, 'jets': 3, 'init_dt': 0.04}, sizes=(32, 16))     # phi, theta
jets = np.zeros(model.size())       # the state is the deviation from the three jets

# 1. growth rates of the jets just below and just above the critical Reynolds number
growth = []
for Re in (26.0, 26.3):
    model.set_param('Re', Re)
    solver = ECSSolver(model, {'Tp': 5.0, 'Neigen': 24, 'odir': 'test_sphere_flow/jets/'})
    solver.stability(solver.pack_xi(jets, 5.0))
    rates = scipy.io.mmread('test_sphere_flow/jets/stability/growthrate.mtx').ravel()
    growth.append(max(rate.real for rate in rates if abs(rate.imag) > 0.1))     # the modes that are waves
critical = 26.0 - 0.3*growth[0]/(growth[1] - growth[0])
print(f"critical Reynolds number: {critical:.2f}   (published: 26.13)", flush=True)

# 2. a small disturbance grows into a wave with two equal parts around the axis
model.set_param('Re', 40.0)
two_parts = Symmetry(turn=0.5)
noise = model.flow_map(np.random.default_rng(0).standard_normal(model.size()), 0.2)
x = model.flow_map(two_parts.impose(model, 1e-2*noise), 200.0)

# the angular velocity of the wave, from the phase of the part exp(2 i phi) at two times
T = 5.0
phase = lambda state: np.angle(np.fft.fft(state.reshape(2, 32, 16)[1], axis=0)[2, 8])
speed = -np.angle(np.exp(1j*(phase(model.flow_map(x, 1.0)) - phase(x))))/2
print(f"simulation: angular velocity {speed:.4f}", flush=True)

# 3. Newton's method for the wave
solver = ECSSolver(model, {'max_iter': 15, 'tol': 1e-9, 'stokes_precond_dt': 2.0,
                           'trust_radius': 0.1*np.linalg.norm(x), 'odir': 'test_sphere_flow/wave/'})
solver.sigma = two_parts
xi, success, residual, norm, properties = solver.solve(x, Tp=T, turn=speed*T/(2*np.pi))
model.set_state(xi)
values = model.get_flow_properties()
if model.comm.rank == 0:      # with mpiexec, only process 0 has these values
    print(f"Newton: found {success}, residual {residual:.1e}, angular velocity {2*np.pi*xi[-1]/T:.5f}")
    print(f"kinetic energy {values['E']:.6f}   (three jets: {1/24:.6f})")
