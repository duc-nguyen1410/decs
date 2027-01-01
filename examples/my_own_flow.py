"""
Your own equations in your own script, with DECS installed by pip.

The flow is new to DECS: a 2-D periodic flow pushed by the force sin(z). Its exact steady solution is u = sin(z).
The first guess is 30 % too weak; Newton's method must correct it.

You get: my_result/solution.nc and, at the end, the largest error of the velocity (about 1e-12).

Copy this file to any folder and run:  python my_own_flow.py   (less than a minute on one core)
docs/new_problem.md explains the parts of the class.
"""
import numpy as np
import dedalus.public as de
from decs.physics.base import FluidModel
from decs import ECSSolver


class SineFlow(FluidModel):
    def __init__(self, params, sizes, bounds, bounded=False, dealias=3/2, comm=None):
        super().__init__(params, sizes, bounds, bounded, dealias, comm)
        self.coords = de.CartesianCoordinates('x', 'z')
        self.dist = de.Distributor(self.coords, dtype=np.float64, comm=comm)
        self.bases = tuple(de.RealFourier(self.coords[n], size=N, bounds=(0, L), dealias=dealias)
                           for n, N, L in zip('xz', sizes, bounds))
        self.u = self.dist.VectorField(self.coords, name='u', bases=self.bases)
        self.fields = [self.u]                       # the unknowns of the flow, velocity first

    def build_ivp_problem(self):
        p = self.dist.Field(name='p', bases=self.bases)
        tau_p = self.dist.Field(name='tau_p')
        tau_u = self.dist.VectorField(self.coords, name='tau_u')
        ex, ez = self.coords.unit_vector_fields(self.dist)
        self.Re_param = self.dist.Field(name='Re_param'); self.Re_param['g'] = self.params['Re']
        force = np.sin(self.dist.local_grid(self.bases[1]))*np.ones((1, 1))
        self.F = self.dist.VectorField(self.coords, name='F', bases=self.bases); self.F['g'][0] = force
        self.ivp_problem = de.IVP([p, self.u, tau_p, tau_u], namespace={'Re': self.Re_param, 'F': self.F})
        self.ivp_problem.add_equation("div(u) + tau_p = 0")
        self.ivp_problem.add_equation("integ(p) = 0")
        self.ivp_problem.add_equation("Re*dt(u) - lap(u) + grad(p) + tau_u = F - Re*u@grad(u)")
        self.ivp_problem.add_equation("integ(u) = 0")

    def get_flow_properties(self):
        E = de.Average(self.u @ self.u).evaluate()['g']
        return {'E': float(E.item())} if self.dist.comm.rank == 0 else {}


model = SineFlow({'Re': 1.0, 'init_dt': 0.01}, sizes=(16, 16), bounds=(2*np.pi, 2*np.pi))
z = model.dist.local_grid(model.bases[1])
model.u.change_scales(1); model.u['g'][0] = 0.7*np.sin(z)      # a guess, 30 % too weak
solver = ECSSolver(model, {'tol': 1e-10, 'odir': 'my_result/'})
solver.solve(model.get_state(), Tp=0.5)
model.u.change_scales(1)
print('largest error of u:', np.abs(model.u['g'][0] - np.sin(z)).max(), ' E =', model.get_flow_properties()['E'], '(exact 0.5)')
