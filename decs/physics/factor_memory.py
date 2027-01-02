"""Keep the memory of a simulation constant when its time step changes.

Each new time step needs new matrix factors (LU), one pair per Fourier mode. SuperLU, the library that computes them,
asks for more than twice the memory that the factors fill. The unused part costs nothing as long as the program never
writes to it. But the C library likes to hand out old blocks again, and the new factors then land on other parts of them.
After some tens of changes every part has been written to once, and the program needs more than twice the memory.

The remedy: after a change of the time step, when the old factors have been freed, freed memory goes back to the system.
The blocks handed out next are then unused again. Once per change is enough; doing it before every single factorisation
let the memory grow on a cluster with an older C library.

Results change by round-off at most. Only on Linux with the GNU C library; elsewhere nothing happens."""
import ctypes


def _find_malloc_trim():
    """The function of the GNU C library that gives freed memory back to the system, or None on other systems."""
    try:
        return ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError, TypeError):
        return None


_malloc_trim = _find_malloc_trim()


def give_back_memory(solver):
    """Let the Dedalus solver `solver` give freed memory back each time it computes new factors. Returns the solver."""
    if _malloc_trim is None: return solver
    factorise = solver.matsolver
    factors_for = None     # the coefficients of the time step that the present factors belong to

    def give_back_and_factorise(*args, **kwargs):
        nonlocal factors_for
        # Dedalus frees all old factors and sets _LHS_params before it computes the first new one
        if solver.timestepper._LHS_params != factors_for:
            factors_for = solver.timestepper._LHS_params
            _malloc_trim(0)
        return factorise(*args, **kwargs)

    solver.matsolver = give_back_and_factorise
    return solver
