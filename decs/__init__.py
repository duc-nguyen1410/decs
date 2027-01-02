"""
DECS: find and follow exact solutions of fluid equations, built on Dedalus.

    from decs import ECSSolver, Continuation        # the solvers
    from decs.physics import PlaneCouette           # the flows
    from decs.tools import PoincareSection          # analysis of results

    decs/physics     the flows (models) and their symmetries
    decs/ecs_core    the solvers
    decs/tools       grids, edge tracking, snapshots, ...

The older names still work: physics, ecs_core and tools, without "decs." in front (see _old_names.py).
"""
from .ecs_core import ECSSolver, MultiShootECSSolver, Continuation

__all__ = ['ECSSolver', 'MultiShootECSSolver', 'Continuation']
