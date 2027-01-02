"""
Helpers around the solver: find first guesses, compare states, change the grid.

They need a flow model of decs/physics/, but (except search_branches) no solver.

    from decs.tools import PoincareSection, recurrence_search, EdgeTracker, find_symmetries

    edge.py             the edge between laminar and turbulent flow
    poincare.py         near-repeats of a running simulation: guesses for periodic orbits
    timeseries.py       the same from saved snapshots, and slow moments: guesses for equilibria
    dmd.py              guesses for periodic orbits from less than one period of snapshots
    snapshots.py        read saved snapshots
    symmetry_search.py  the symmetries of a state; is a solution new or known?
    change_grid.py      move a state to another grid or box
    branches.py         new solutions from the unstable modes of a known one
    helical.py          helical (screw-symmetric) states in 3-D

docs/tools.md and docs/finding_po_rpo.md show how to use them.
"""
from .edge import EdgeTracker
from .poincare import PoincareSection, recurrence_search, shifted_distance
from .symmetry_search import find_symmetries, reflections, symmetry_distance, nearest_solution
from .change_grid import change_grid
from .snapshots import snapshot_files, load_snapshot, load_snapshots
from .timeseries import (lag_distances, recurrences, slow_points, reference_distances,
                         exponential_rate)
from .dmd import dmd_periods
from .branches import (load_unstable_modes, branch_guesses, unstable_manifold_guesses,
                       search_branches)
from .helical import (screw_symmetry, helical_guess, mean_flow, winding_number, helicity,
                      mean_flow_helicity, relative_helicities, helical_diagnostics,
                      screw_image_grid, screw_project_grid, shift_grid, best_screw_center,
                      c2x_image_grid, helical_group_project_grid)

__all__ = ['EdgeTracker', 'PoincareSection', 'recurrence_search', 'shifted_distance',
           'find_symmetries', 'reflections', 'symmetry_distance', 'nearest_solution',
           'change_grid', 'snapshot_files', 'load_snapshot', 'load_snapshots',
           'lag_distances', 'recurrences', 'slow_points', 'reference_distances',
           'exponential_rate', 'dmd_periods', 'load_unstable_modes', 'branch_guesses',
           'unstable_manifold_guesses', 'search_branches',
           'screw_symmetry', 'helical_guess', 'mean_flow', 'winding_number', 'helicity',
           'mean_flow_helicity', 'relative_helicities', 'helical_diagnostics',
           'screw_image_grid', 'screw_project_grid', 'shift_grid', 'best_screw_center',
           'c2x_image_grid', 'helical_group_project_grid']
