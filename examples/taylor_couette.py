"""
Finds Taylor vortices between two cylinders and compares them with a published value.

The inner cylinder turns, the outer one is at rest. Above a critical speed the flow along the circles becomes
unstable, and rolls appear that are stacked along the axis: Taylor vortices. The script lets a small roll
grow, gives the result to Newton's method, and reads the speed of the jet between two rolls.

docs/taylor_couette.md explains the example.

Run from the examples folder:  python taylor_couette.py   (about 1 minute on one core)
"""
import sys
sys.path.insert(0, '..')   # the folder that holds decs/physics/, decs/ecs_core/ and decs/tools/
import numpy as np
from decs.physics import TaylorCouette, Symmetry
from decs import ECSSolver

# 1. the model: the radius ratio, the wavelength and the speed of Jones (1985)
wavenumber = 3.1631
Re = 72.4569
model = TaylorCouette({'Re_i': Re, 'Re_o': 0.0, 'eta': 0.5, 'init_dt': 2e-3},
                      sizes=(24, 4, 16), bounds=(2*np.pi/wavenumber, 2*np.pi, 1))     # z, phi, r

# 2. a pair of rolls. u_z and u_r come from a stream function, so that div(u) = 0
(_, z), (_, phi), (_, r) = model.grid_axes()
gap, d_gap = (r - model.r_i)*(model.r_o - r), model.r_o + model.r_i - 2*r       # zero at both walls, and its slope
u_z = np.sin(wavenumber*z)*2*gap*d_gap/r + 0*phi
u_phi = np.cos(wavenumber*z)*gap + 0*phi
u_r = -wavenumber*np.cos(wavenumber*z)*gap**2/r + 0*phi
x = 0.1*Re*np.concatenate([u_z.ravel(), u_phi.ravel(), u_r.ravel()])

# 3. let the rolls grow
x = model.flow_map(x, 3.0)

# 4. Newton's method, with the mirror along the axis as symmetry
solver = ECSSolver(model, {'max_iter': 12, 'tol': 1e-9, 'stokes_precond_dt': 0.1, 'trust_radius': 1e4,
                           'odir': 'test_taylor_couette/'})
solver.sigma = Symmetry(sz=-1)
xi, success, residual, norm, properties = solver.solve(x, Tp=0.1)

# 5. the fastest flow away from the inner cylinder, in the middle of the gap
model.set_state(xi)
middle = model.u(r=model.r_i + 0.5).evaluate()
middle.change_scales(1)
print(f"found: {success}, residual {residual:.1e}")
print(f"speed of the jet between two rolls: {middle['g'][2].max():.5f}   (published: 4.23363)")
