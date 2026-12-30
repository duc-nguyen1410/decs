"""
The solvers of DECS: find solutions, follow them in a parameter and compute their stability.

    ECSSolver             finds equilibria, travelling waves and periodic orbits (newton.py)
    MultiShootECSSolver   the same, for long or strongly unstable orbits (multishoot.py)
    Continuation          follows a solution while a parameter changes (continuation.py)

New here? Read docs/how_newton_works.md first, then newton.py.
"""
from .newton import ECSSolver
from .multishoot import MultiShootECSSolver
from .continuation import Continuation

__all__ = ['ECSSolver', 'MultiShootECSSolver', 'Continuation']
