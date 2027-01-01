"""
Writes the text files of a Newton solve and of a continuation. (The flow itself is saved by the model.)

    1. Newton solve     output.log            the options and the residual of every step
                        flow_properties.csv   flow properties, e.g. fluxes, one line per step
                        T.txt, ax.txt, ...    the latest period and shifts
                        tol.txt               the latest residual
    2. Continuation     mu.txt                the parameter value of one point
                        flow_properties.csv   one line per point of the branch
                        continuation_state.json   what is needed to restart

With MPI only process 0 writes. Scripts of users and tests read these files: do not change their
names, columns or number formats. docs/ecs_solver.md lists all output files.
"""
import os
import json
import logging
from decs.physics.symmetry import SymmetryGroup

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# 1. Newton solve
# ----------------------------------------------------------------------
def search_values(solver, Tp, ax, ay, az):
    """The searched parameters as a dictionary {name: value}, e.g. {'Tp': ..} for a periodic orbit or
    {'ax': .., 'cx': ..} for a travelling wave. cx, cy, cz are the wave speeds a*L/Tp, with L the box length.
    Along an angle L = 2 pi, so the speed is an angular velocity."""
    out = {}
    if solver.Tsearch:
        out['Tp'] = Tp
    # the domain length is looked up only for a searched shift (a 1-D model has no x or y bounds)
    for name, a, on in (('x', ax, solver.Rxsearch), ('y', ay, solver.Rysearch), ('z', az, solver.Rzsearch)):
        if on:
            out[f'a{name}'] = a
            if not solver.Tsearch:
                out[f'c{name}'] = a*solver.model.direction(name).length/Tp
    return out


def param_string(solver, Tp, ax, ay, az):
    """The searched parameters as text, ', Tp: ..., ax: ...', for the messages in the log."""
    s = ""
    if solver.Tsearch:  s += f", Tp: {Tp}"
    if solver.Rxsearch: s += f", ax: {ax}"
    if solver.Rysearch: s += f", ay: {ay}"
    if solver.Rzsearch: s += f", az: {az}"
    return s


class RunLog:
    """The log file of a run (output.log). Each line is written at once, so the log can be followed
    while the solver runs. On processes other than 0 all methods do nothing."""

    def __init__(self, solver):
        """Start a new log file in the output folder of the solver."""
        self.file = None
        if solver.model.dist.comm.rank == 0:
            os.makedirs(solver.odir, exist_ok=True)
            self.file = open(os.path.join(solver.odir, solver.log_filename), 'w', buffering=1)

    def write(self, line):
        """Add one line."""
        if self.file is not None:
            self.file.write(line + "\n")

    def close(self):
        """Close the file. Later calls of write() do nothing."""
        if self.file is not None:
            self.file.close()
            self.file = None

    def write_header(self, solver):
        """List the parameters of the model and the options of the solver at the top of the log."""
        model = solver.model
        lines = ['---------------------------------',
                 '--- Parameters ------------------',
                 '---------------------------------']
        lines += [f"{key}: {value}" for key, value in model.params.items()]
        lines += [f"dim: {model.dim}", f"sizes: {model.sizes}", f"bounds: {model.bounds}",
                  f"bounded: {model.bounded}", f"dealias: {model.dealias}",
                  f"CFL: {model.use_CFL}", f"initial dt: {model.init_dt}"]
        if solver.sigma.is_nontrivial():
            # a SymmetryGroup lists all its generators (imposed together by projection)
            label = "symmetry group" if isinstance(solver.sigma, SymmetryGroup) else "symmetry"
            lines.append(f"{label}: {str(solver.sigma)}")
        lines += [f"ecs_odir: {solver.odir}", f"tol: {solver.tol}", f"max_iter: {solver.max_iter}",
                  f"initial Tp: {solver.Tp}", f"trust radius: {solver.trust_radius}",
                  f"krylov_dim: {solver.krylov_dim}", f"krylov_dim_min: {solver.krylov_dim_min}",
                  f"gmres_rel_tol: {solver.gmres_rel_tol}", f"krylov_recycle: {solver.krylov_recycle}",
                  f"cfl_number: {solver.cfl_number}",
                  f"stokes_precond_dt: {solver.stokes_precond_dt}",
                  f"advdiff_precond: {solver.advdiff_precond}",
                  f"stokes_krylov_dim: {solver.stokes_krylov_dim}",
                  f"projectNeutralDrift: {solver.projectNeutralDrift}",
                  f"computeStability: {solver.computeStability}",
                  f"stability_method: {solver.stability_method}",
                  f"Neigen: {solver.Neigen}", f"Nsave_modes: {solver.Nsave_modes}",
                  f"arnoldi_tol: {solver.arnoldi_tol}", f"arnoldi_nconv: {solver.arnoldi_nconv}",
                  f"arnoldi_warm_start: {solver.arnoldi_warm_start}",
                  f"coarse_sizes: {solver.coarse_sizes}", f"coarse_dt: {solver.coarse_dt}",
                  f"save_ecs_history: {solver.save_ecs_history}",
                  f"save_snapshots: {model.save_snapshots}",
                  f"save_flowproperties: {model.save_flowproperties}",
                  f"save_meanprofiles: {model.save_meanprofiles}",
                  '---------------------------------']
        for line in lines:
            self.write(line)


def reset_flow_properties(solver, filename="flow_properties.csv"):
    """Remove the CSV file of an earlier run in the same folder, so that a new run starts a new file."""
    if solver.model.dist.comm.rank == 0:
        file_path = os.path.join(solver.odir, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)


def write_flow_properties(solver, xi, filename="flow_properties.csv"):
    """Add one line to a CSV file: the searched parameters and the flow properties of xi. Must be
    called on every process, because computing the properties needs all of them."""
    x0, Tp, ax, ay, az = solver.unpack_xi(xi)
    solver.model.set_state(x0)
    properties = solver.model.get_flow_properties()
    if solver.model.dist.comm.rank != 0:
        return
    params = search_values(solver, Tp, ax, ay, az)
    keys = list(properties.keys())
    file_path = os.path.join(solver.odir, filename)
    if not os.path.isfile(file_path):
        with open(file_path, mode='w') as f:
            f.write(", ".join(list(params.keys()) + keys) + "\n")
    with open(file_path, mode='a') as f:
        values = [f"{v:.12f}" for v in params.values()]
        values += [f"{float(properties[k]):.12f}" for k in keys]
        f.write(", ".join(values) + "\n")
    # also on the screen, to follow the run
    logger.info(f"Prop Check: {' | '.join(f'{k}={float(properties[k]):.6f}' for k in keys)}")


def write_iteration_files(solver, Tp, ax, ay, az, residual_norm):
    """Write the latest searched parameters (T.txt, ax.txt, ...) and residual (tol.txt), one number
    per file. Each Newton step overwrites them."""
    if solver.model.dist.comm.rank != 0:
        return
    files = {}
    if solver.Tsearch:  files['T.txt'] = Tp
    if solver.Rxsearch: files['ax.txt'] = ax
    if solver.Rysearch: files['ay.txt'] = ay
    if solver.Rzsearch: files['az.txt'] = az
    files['tol.txt'] = residual_norm
    for name, value in files.items():
        with open(os.path.join(solver.odir, name), 'w') as f:
            f.write(str(value))


# ----------------------------------------------------------------------
# 2. Continuation (continuation.py). cont is a Continuation, cont.ECSSolver its Newton solver
# ----------------------------------------------------------------------
def write_mu(solver, mu):
    """Write the parameter value of the current point to odir/search-<i>/mu.txt."""
    if solver.model.dist.comm.rank == 0:
        with open(os.path.join(solver.odir, "mu.txt"), mode='w') as f:
            f.write(f"{mu}")


def write_branch_point(cont, mu, properties, filename="flow_properties.csv"):
    """Add a converged point to the CSV file of the branch (in the folder of the continuation): the
    parameter mu, the flow properties, and the folder search-<i>/ that holds the solution."""
    if cont.ECSSolver.model.dist.comm.rank != 0:
        return
    keys = list(properties.keys())
    file_path = os.path.join(cont.odir, filename)
    if not os.path.isfile(file_path):
        with open(file_path, mode='w') as f:
            f.write(f"{cont.mu_name}, " + ", ".join(keys) + ", dir\n")
    with open(file_path, mode='a') as f:
        values = [f"{mu:.12f}"] + [f"{float(properties[k]):.12f}" for k in keys]
        f.write(", ".join(values) + f", search-{cont.isearch-1}/\n")


CHECKPOINT = "continuation_state.json"


def write_continuation_state(cont, ds):
    """Save what restart_continuation needs to go on: the points so far, their folders and the next
    step ds. The flow states themselves are in the folders search-<i>/."""
    if cont.ECSSolver.model.dist.comm.rank != 0:
        return
    state = {'mu_name': cont.mu_name,
             'continuation_type': cont.continuation_type,
             'predictor': cont.predictor,
             'searched': cont._searched(),
             'isearch': cont.isearch,
             'ds': float(ds),
             'mu': [float(m) for m in cont.mu_history],
             's': [float(s) for s in cont.s_history],
             'dirs': list(cont.dir_history)}
    for name in cont._searched():
        state[name] = [float(v) for v in cont._history(name)]
    path = os.path.join(cont.odir, CHECKPOINT)
    with open(path + '.tmp', 'w') as f:
        json.dump(state, f, indent=1)
    os.replace(path + '.tmp', path)   # so a crash never leaves a half-written file


def read_continuation_state(cont):
    """What write_continuation_state has saved, as a dictionary, or None if there is no such file."""
    path = os.path.join(cont.odir, CHECKPOINT)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def read_branch_csv(cont, filename="flow_properties.csv"):
    """The same for older runs without continuation_state.json, from the CSV file of the branch: mu, the
    searched parameters (Tp, ax, ...) and the folder of each point, but not s and ds."""
    path = os.path.join(cont.odir, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No {CHECKPOINT} or {filename} in {cont.odir}: nothing to restart from.")
    with open(path) as f:
        rows = [line.strip().split(', ') for line in f if line.strip()]
    header, rows = rows[0], rows[1:]
    state = {'mu_name': header[0],
             'mu': [float(r[0]) for r in rows],
             'dirs': [r[-1] for r in rows]}
    for name in ('Tp', 'ax', 'ay', 'az'):
        if name in header:
            i = header.index(name)
            state[name] = [float(r[i]) for r in rows]
    return state
