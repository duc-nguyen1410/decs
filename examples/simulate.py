"""
Run a simulation of salt fingers, starting from small random noise, and save it.

You get, in Lx0.5_..._simulation/: snapshots, flow properties (Nusselt number, energies, ...) and mean
profiles every 0.001 time units, and the full state every 1000 steps. A window shows the flow while it
runs. The snapshots can be searched for first guesses of solutions: see snapshot_analysis.py.

Run from the examples folder:  mpiexec -n 4 python3 simulate.py
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent # Get decs paths
sys.path.insert(0, str(root_dir)) # Insert into sys.path

import logging
logger = logging.getLogger(__name__)
import dedalus.public as de
from decs.physics import SaltFinger # import your physics model here

# 1. the flow
sizes = (128, 128)
bounds = (0.5, 1.0)
Ra = 1e5
Pr = 0.25
Rrho = 40.0
tau = 0.01
params = {'Ra': Ra, 'Pr': Pr, 'tau': tau, 'Rrho': Rrho,
          'odir': f"Lx{bounds[0]}_Ra{Ra}_Pr{Pr}_Rrho{Rrho}_simulation/",
          'init_dt': 1e-4,
          # the option 'stokes': True or 'temperature_feedback': True simplifies the equations
          # (see decs/physics/salt_finger.py)
          # how the time step adapts to the flow (the CFL condition, as in Dedalus)
          'cadence': 10,
          'safety': 0.5,
          'threshold': 0.05,
          'min_change': 0.5,
          'max_change': 1.5,
          'max_dt': 0.1,
          'ext': '.nc'} # set extension of output file: .nc or .h5
SFC = SaltFinger(params=params, sizes=sizes, bounds=bounds)
solver = SFC.ivp_problem.build_solver(de.RK222)

# 2. the start: random noise. To start from a saved state, use SFC.load_state('path/to/state') instead,
#    and SFC.add_perturbation() to disturb it a little.
SFC.set_initial_conditions(mode='random')

# 3. what to save, and how often
SFC.set_cfl(solver)
SFC.set_snapshots(solver=solver, sim_dt=0.001)
SFC.set_flowproperties(solver=solver, sim_dt=0.001)
SFC.set_meanprofiles(solver=solver, sim_dt=0.001)

# 4. run
solver.stop_sim_time = 100.0
while solver.proceed:
    timestep = SFC.CFL.compute_timestep()
    solver.step(timestep)
    if (solver.iteration-1) % 100 == 0:
        logger.info(f"Iteration: {solver.iteration}, Time: {solver.sim_time}, Timestep: {timestep}")
        prop = SFC.get_flow_properties() # properties of the current state, e.g. the Nusselt number
        logger.info(prop)
        SFC.preview() # show the current state in a window

    if (solver.iteration-1) % 1000 == 0:
        SFC.save_state(params['odir']+f"step_{solver.iteration}") # .nc files open in ParaView
