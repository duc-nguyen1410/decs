"""
Symmetries of a flow: shifts, reflections and quarter turns.

The idea
--------
A symmetry sigma turns one state of the flow into another one, for example by a mirror. A state x is
symmetric if sigma x = x. The solver can be told to look only for such states (ECSSolver.sigma), which
makes the search easier.

    Symmetry(sx=-1, sz=-1)            mirror in x and in z
    Symmetry(sz=-1, ax=0.5)           mirror in z, then a shift by half the box length in x
    Symmetry(turn=1/3)                round domains: a third of a full turn about the axis
    SymmetryGroup(sym1, sym2)         both symmetries at once

How to read this file
---------------------
    1. Symmetry         one symmetry: only the numbers that describe it
    2. SymmetryGroup    several symmetries imposed together
    3. SymmetryOps      applies a symmetry to the fields of a model (part of FluidModel)
    4. Helpers: symmetries as exact maps of points, to find their order and test whether they commute
    5. Helpers: reflection and shift of Fourier coefficients

docs/symmetries.md explains how to use symmetries, with examples and the .sym files.
"""
import numpy as np
import logging
from .rotation import rotate_z_grid
logger = logging.getLogger(__name__)


# ==================================================================
# 1. One symmetry
# ==================================================================
class Symmetry:
    """One symmetry. It only holds the numbers; model.apply_symmetry(x, symmetry) applies it."""

    def __init__(self, s:int=1, sx:int=1, sy:int=1, sz:int=1, ax:float=0, ay:float=0, az:float=0,
                 rz:int=0, turn:float=0):
        """
        Defines a symmetry operation: S [u(x,y,z)] = s * u(sx*x + ax, sy*y + ay, sz*z + az),
        applied as  shift o rotation o reflections  (reflections first, shifts last).

        Parameters:
        s  : Global parity (usually 1 or -1). It is stored but not applied
        sx : x-reflection (1: no reflection, -1: x -> -x)
        sy : y-reflection (1: no reflection, -1: y -> -y)
        sz : z-reflection (1: no reflection, -1: z -> -z)
        ax : x-shift (translation normalized by Lx)
        ay : y-shift (translation normalized by Ly)
        az : z-shift (translation normalized by Lz)
        rz : number of 90-degree rotations about the z-axis through the origin, counter-clockwise
             seen from +z (3-D only, needs Lx == Ly and Nx == Ny). The rotation moves the points
             and turns (u, v) with them: [R q](x, y, z) = Q q(Q^-1 (x, y), z), Q (x, y) = (-y, x).
             Screw (helical) symmetry: Symmetry(rz=1, az=0.25), see decs/tools/helical.py.
        turn : only in round domains: turn about the axis, as a fraction of a full turn. It is the shift
             along the angle, which is ax or ay, depending on the domain. for_model() puts it there.
             The shift along the axis of a pipe is az, because the axis is z.
        """
        self.s = s
        self.sx, self.sy, self.sz = sx, sy, sz
        self.ax, self.ay, self.az = ax, ay, az
        self.rz = int(round(rz)) % 4
        self.turn = turn

    def for_model(self, model):
        """The same symmetry with `turn` written as the shift ax or ay that it is in this model."""
        if not self.turn:
            return self
        shifts = {'ax': self.ax, 'ay': self.ay, 'az': self.az}
        shifts['a' + model.angle_letter] += self.turn
        return Symmetry(self.s, self.sx, self.sy, self.sz, **shifts, rz=self.rz)

    def __str__(self):
        """The numbers as in a .sym file. The rotation is shown only if there is one."""
        rot = f" {self.rz}" if self.rz else ""
        turn = f", turn {self.turn}" if self.turn else ""
        return f"[{self.s} {self.sx} {self.sy} {self.sz} {self.ax} {self.ay} {self.az}{rot}{turn}]"

    def load_from_file(self, filename:str):
        """Read one symmetry `s sx sy sz ax ay az [rz]` from a .sym file (lines starting with
        % or # are skipped). A file listing several symmetries needs SymmetryGroup.load_from_file."""
        logger.info(f"Loading symmetry from file {filename}")
        lines = _symmetry_lines(filename)
        if len(lines) > 1:
            raise ValueError(f"{filename} lists {len(lines)} symmetries: load it with "
                             "SymmetryGroup().load_from_file(...) to impose all of them.")
        data = lines[0] if lines else []
        if len(data) in (7, 8):
            self.s, self.sx, self.sy, self.sz, self.ax, self.ay, self.az = data[:7]
            self.rz = int(round(data[7])) % 4 if len(data) == 8 else 0
            logger.info("Loaded symmetry: " + str(self))
        else:
            logger.warning(f"File {filename} contains invalid symmetry format! "
                           f"Expected 7 or 8 values, got {len(data)}.")
        return self

    def impose(self, model, x):
        """The map applied by ECSSolver.return_map: sigma x."""
        return model.apply_symmetry(x, self)

    def is_nontrivial(self):
        """True unless the symmetry leaves every state unchanged."""
        return not (self.s == 1 and self.sx == 1 and self.sy == 1 and self.sz == 1 and
                    self.ax == 0 and self.ay == 0 and self.az == 0 and self.rz == 0 and
                    self.turn == 0)

    def directions(self, dim=3):
        """3 x 3 matrix of 0, 1 and -1: row i says how the direction i (x, y, z) of a shift is turned
        when the symmetry is applied after the shift. A mirror in x has the first row (-1, 0, 0)."""
        return _affine_map(self, dim, bounded=False)[0].astype(int)


def _symmetry_lines(filename):
    """Numeric rows of a .sym file; blank lines and lines starting with % or # are skipped
    (a Channelflow-style first line '% N' gives the number of symmetries)."""
    rows = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0] not in '%#':
                rows.append([float(v) for v in line.split()])
    return rows


# ==================================================================
# 2. Several symmetries at once
# ==================================================================
class SymmetryGroup:
    """Several symmetries imposed together. They must commute: applying them in any order gives the
    same result.

        solver.sigma = SymmetryGroup().load_from_file('symmetry_eq1.sym')   # several lines
        solver.sigma = SymmetryGroup().load_from_file('symmetry_pixz.sym',
                                                      'symmetry_piz_taux0.5_tauz0.5.sym')
        solver.sigma = SymmetryGroup(Symmetry(sx=-1, sz=-1), Symmetry(sz=-1, ax=0.5, az=0.5))
        solver.sigma = [sym1, sym2]           # a list is converted to a SymmetryGroup

    The symmetries put into the group are called its generators sigma_i. Averaging a state over all
    repetitions of sigma_i removes the part that is not symmetric. This is the projection P_i:

        P_i = (1/n_i) sum_k sigma_i^k,      P = P_1 P_2 ... P_m

    The order n_i is the number of times sigma_i must be applied to come back to the start (2 for a
    mirror, so P_i = (1 + sigma_i)/2). The solver then uses G(x) = P S(a) F^Tp(x) instead of the map
    G = sigma S(a) F^Tp of a plain Symmetry, with F^Tp the flow map and S(a) the shift.

    For commuting generators, P is the average over the whole group they generate (for two mirrors
    (1 + s1 + s2 + s1 s2)/4); generators that do not commute are rejected. Imposing only the product
    s1 s2 would be weaker: it keeps states symmetric under s1 s2 but not under s1, s2."""

    def __init__(self, *generators):
        self.generators = []
        self.orders = []          # None: computed from the symmetry (symmetry_order)
        for g in generators:
            self.add(g)

    def add(self, sigma, order=None):
        """Add a generator (a Symmetry); `order` overrides the computed n with sigma^n = 1."""
        if not isinstance(sigma, Symmetry):
            raise TypeError(f"SymmetryGroup generators must be Symmetry objects, got {type(sigma)}")
        self.generators.append(sigma)
        self.orders.append(order)
        return self

    def load_from_file(self, *filenames):
        """Add the symmetries of one or more .sym files, one `s sx sy sz ax ay az [rz]` per
        line (an optional Channelflow-style first line '% N' and # comments are skipped)."""
        for filename in filenames:
            logger.info(f"Loading symmetries from file {filename}")
            for data in _symmetry_lines(filename):
                if len(data) not in (7, 8):
                    raise ValueError(f"{filename}: expected 7 or 8 values per line, got {len(data)}")
                self.add(Symmetry(*data[:7], rz=data[7] if len(data) == 8 else 0))
        logger.info("Loaded symmetry group: " + str(self))
        return self

    def for_model(self, model):
        """The same group with every `turn` written as ax or ay, see Symmetry.for_model."""
        if not any(g.turn for g in self.generators):
            return self
        group = SymmetryGroup()
        for g, n in zip(self.generators, self.orders):
            group.add(g.for_model(model), n)
        return group

    def __iter__(self):
        return iter(self.generators)

    def __len__(self):
        return len(self.generators)

    def __str__(self):
        return " ".join(str(g) for g in self.generators) if self.generators else "[]"

    def is_nontrivial(self):
        """True unless every generator leaves every state unchanged."""
        return any(g.is_nontrivial() for g in self.generators)

    def check_commuting(self, dim=3, bounded=False):
        """Raise ValueError unless every pair of generators commutes."""
        maps = [_affine_map(g, dim, bounded) for g in self.generators]
        for i in range(len(maps)):
            for j in range(i):
                if not _same_map(_compose(maps[i], maps[j]), _compose(maps[j], maps[i])):
                    raise ValueError(f"Symmetries {self.generators[j]} and {self.generators[i]} "
                                     "do not commute: their projections cannot be combined.")

    def group_orders(self, dim=3, bounded=False):
        """The order n of each generator: the one given to add(), or else computed."""
        return [n if n is not None else symmetry_order(g, dim, bounded)
                for g, n in zip(self.generators, self.orders)]

    def impose(self, model, x):
        """The map applied by ECSSolver.return_map: the projection P x."""
        group, dim, bounded = self.for_model(model), model.dim, not model.can_shift_z
        group.check_commuting(dim, bounded)
        for g, n in zip(group.generators, group.group_orders(dim, bounded)):
            if g.is_nontrivial():
                x = model.symmetrize(x, g, n)
        return x


def as_symmetry(sigma):
    """Symmetry / SymmetryGroup unchanged; a list or tuple of Symmetry -> SymmetryGroup;
    None -> the identity Symmetry()."""
    if sigma is None:
        return Symmetry()
    if isinstance(sigma, (list, tuple)):
        return SymmetryGroup(*sigma)
    return sigma


# ==================================================================
# 3. Symmetries applied to the fields of a model
# ==================================================================
class SymmetryOps:
    """Shifts, reflections and rotations of the flow state. Part of FluidModel (base.py); uses its
    fields, bases, bounds, dim and bounded.

    apply_symmetry and symmetrize work on a state vector. The other methods change one Dedalus field
    in place. Under MPI, most of them collect the complete field, change it, and hand it back."""

    # Names of the scalar fields that behave like the vertical vorticity, not like a temperature: odd
    # under a mirror in x or y, even under z -> -z. Example: the electric potential of
    # magnetoconvection in a vertical field, lap(Phi) = omega_z.
    pseudoscalars = ()

    def apply_symmetry(self, x, sigma:Symmetry):
        """Return sigma x for a state vector x: first the reflections, then the rotation, then the
        shifts. The fields of the model hold the result afterwards."""
        sigma = sigma.for_model(self)
        self.set_state(x)
        for field in self.fields:
            if sigma.sx == -1:
                self.reflection_x(field)
            if sigma.sy == -1:
                self.reflection_y(field)
            if sigma.sz == -1:
                self.reflection_z(field)
            if getattr(sigma, 'rz', 0):
                self.rotation_z(field, sigma.rz)
            if sigma.ax != 0:
                self.translation_ax(field, sigma.ax)
            if sigma.ay != 0:
                self.translation_ay(field, sigma.ay)
            if sigma.az != 0 and self.can_shift_z:   # between walls a shift in z is not possible
                self.translation_az(field, sigma.az)
        return self.get_state()

    def symmetrize(self, x, sigma:Symmetry, order:int):
        """Remove the part of x that is not symmetric under sigma, by averaging over all repetitions:
        (1/n) sum_k sigma^k x. This is the projection of x onto the states invariant under sigma.
        order: the n with sigma^n = identity, e.g. n = 4 for the screw Symmetry(rz=1, az=0.25),
        n = 2 for a reflection."""
        total = np.array(x, dtype=float, copy=True)
        y = np.array(x, copy=True)
        for _ in range(order - 1):
            y = self.apply_symmetry(y, sigma)
            total += y
        return total/order

    # FluidModel.letters says which direction of the grid is x, y and z; what can be done along a
    # direction depends on its kind (decs/physics/domain.py). Along an angle, a shift is a turn about the axis:
    # the components of a vector follow the angle, so they turn with the flow by themselves.

    # ---- shifts ----
    def translation_ax(self, field, ax:float):
        """Shift field by dx = ax*Lx in the periodic x-direction: f(x) becomes f(x + dx).
        Along an angle: turn it by the part ax of a full turn."""
        self._shift(field, self.direction('x'), ax)

    def translation_ay(self, field, ay:float):
        """Shift field by dy = ay*Ly in the periodic y-direction. Does nothing in 2-D."""
        if self.dim == 3:
            self._shift(field, self.direction('y'), ay)

    def translation_az(self, field, az:float):
        """Shift field by dz = az*Lz in the z-direction. Only for models periodic in z."""
        if not self.can_shift_z:
            raise NotImplementedError("Cannot use phase-shift for bounded (Chebyshev) z-basis.")
        self._shift(field, self.direction('z'), az)

    def _shift(self, field, direction, part):
        """Shift field along a direction by this part of its length."""
        if not direction.can_shift:
            raise ValueError(f"A shift along {direction.name} is not possible: it is not periodic.")
        if direction.kind == 'angle':
            turned = fourier_on_grid(self._grid_data(field), lambda m: np.exp(2j*np.pi*part*m), direction.axis)
            field.load_from_global_grid_data(turned)
        else:
            coeff = _shift_fourier(field.allgather_data('c'), direction.basis.wavenumbers,
                                   part*direction.length, direction.axis)
            field.load_from_global_coeff_data(coeff)

    # ---- reflections ----
    # A mirror moves the points and also turns the velocity component across the mirror around.
    def reflection_x(self, field):
        """Mirror x -> -x: u changes sign; scalars do not, except the pseudoscalars."""
        self._mirror(field, self.direction('x'))

    def reflection_y(self, field):
        """Mirror y -> -y: v changes sign; scalars do not, except the pseudoscalars.
        Does nothing in 2-D."""
        if self.dim == 3:
            self._mirror(field, self.direction('y'))

    def reflection_z(self, field):
        """Mirror z -> -z (between walls: about the midplane). In a box w changes sign, and so do the
        scalars, except the pseudoscalars: upside down, a warm rising flow is a cold sinking one.
        On a sphere this is the mirror at the equator, and scalars keep their sign."""
        self._mirror(field, self.direction('z'), upside_down=not self.is_curved)

    def _mirror(self, field, direction, upside_down=False):
        """Mirror field along a direction. upside_down: the scalars change sign too."""
        axis, kind = direction.axis, direction.kind
        if kind == 'radius':
            raise ValueError(f"There is no mirror along {direction.name}: inside and outside differ.")
        on_grid = kind in ('angle', 'latitude')
        data = self._grid_data(field) if on_grid else field.allgather_data('c')
        if kind == 'periodic':
            data = _reflect_fourier(data, direction.basis.wavenumbers, axis)
        elif kind == 'interval':
            # The Chebyshev polynomials of z are even or odd about the midplane:
            # T_n(-z) = (-1)^n T_n(z). So every second coefficient changes sign.
            data = data*((-1.0)**np.arange(data.shape[axis])).reshape(_axis_shape(data, axis))
        elif kind == 'angle':     # the point j goes to N - j, and the point 0 stays
            data = np.roll(np.flip(data, axis=axis), 1, axis=axis)
        else:                     # latitude: the grid is the same on both halves
            data = np.flip(data, axis=axis).copy()

        for i in range(len(field.tensorsig)):         # the component across the mirror
            data[(slice(None),)*i + (axis,)] *= -1    # components are in the order of the directions
        if not field.tensorsig and upside_down != (field.name in self.pseudoscalars):
            data *= -1
        if on_grid:
            field.load_from_global_grid_data(data)
        else:
            field.load_from_global_coeff_data(data)

    # ---- rotation ----
    def rotation_z(self, field, quarter_turns:int):
        """Rotate field by quarter_turns*90 degrees about the z-axis through the origin. The grid
        values only change places, so this is exact (see decs/physics/rotation.py)."""
        if int(quarter_turns) % 4 == 0:
            return
        if self.dim != 3:
            raise ValueError("Rotation about z needs a 3-D domain.")
        if self.is_curved:
            raise ValueError("rz is for boxes. Use ax or ay for a turn, 0.25 for a quarter.")
        Nx, Ny = self.get_grid_shape()[:2]
        if Nx != Ny or not np.isclose(self.bounds[0], self.bounds[1]):
            raise ValueError(f"Rotation about z needs Lx == Ly and Nx == Ny, got "
                             f"(Lx, Ly) = {self.bounds[:2]}, (Nx, Ny) = {(Nx, Ny)}.")
        field.change_scales(1)
        data = field.allgather_data('g')
        field.load_from_global_grid_data(rotate_z_grid(data, quarter_turns, len(field.tensorsig) > 0))


# ==================================================================
# 4. Symmetries as maps of points
# ==================================================================
# A symmetry moves each point p of the box to L p + b, with a matrix L (reflections, rotation) and a
# shift b. With these small maps one can find the order of a symmetry, and whether two symmetries
# commute, without a flow. The numbers are exact fractions, so there is no round-off.

def symmetry_order(sigma, dim=3, bounded=False, max_order=64):
    """Smallest n >= 1 with sigma^n = identity (2 for reflections and half shifts, 4 for the
    screw Symmetry(rz=1, az=0.25)). dim and bounded as in the model (2-D: y is ignored;
    bounded: the z-shift is ignored, as in apply_symmetry)."""
    g = _affine_map(sigma, dim, bounded)
    identity = (np.eye(3, dtype=int).astype(object), np.zeros(3, dtype=object))
    gn = g      # sigma^n
    for n in range(1, max_order + 1):
        if _same_map(gn, identity):
            return n
        gn = _compose(g, gn)
    raise ValueError(f"Symmetry {sigma} has no finite order <= {max_order}: it cannot be "
                     "imposed by projection (use rational shifts).")


def _affine_map(sigma, dim, bounded):
    """The map g(p) = L p + b of a symmetry, returned as (L, b).

    Coordinates are fractions of the box, so shifts count modulo 1. g is defined by
    (sigma u)(p) = (sign) u(g(p)), as applied by SymmetryOps.apply_symmetry: reflections M, then
    rotation R, then shift T(a) give g(p) = M Q^-1 (p + a). The entries are exact (Fraction)."""
    from fractions import Fraction
    if sigma.turn:
        raise ValueError(f"{sigma}: call for_model(model) first, because the direction of `turn` depends on the domain.")
    refl, shift = [sigma.sx, sigma.sy, sigma.sz], [sigma.ax, sigma.ay, sigma.az]
    if dim == 2:                                # no y direction
        refl[1], shift[1] = 1, 0
    if bounded:                                 # the z-shift is not applied on a Chebyshev basis
        shift[2] = 0
    M = np.diag([int(round(v)) for v in refl]).astype(object)
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=object)   # Q^-1 (x, y) = (y, -x)
    Qinv = np.eye(3, dtype=int).astype(object)
    for _ in range(getattr(sigma, 'rz', 0) % 4):
        Qinv = rot.dot(Qinv)
    L = M.dot(Qinv)
    b = L.dot(np.array([Fraction(v).limit_denominator(10**6) for v in shift], dtype=object))
    return L, b


def _same_map(A, B):
    """True if the maps A and B move every point to the same place (shifts by whole boxes ignored)."""
    (L1, b1), (L2, b2) = A, B
    return np.array_equal(L1, L2) and all((u - v) % 1 == 0 for u, v in zip(b1, b2))


def _compose(A, B):
    """The map that applies first B, then A: (A o B)(p) = A(B(p))."""
    (L1, b1), (L2, b2) = A, B
    return L1.dot(L2), L1.dot(b2) + b1


# ==================================================================
# 5. Reflection and shift of Fourier coefficients
# ==================================================================
# In a periodic direction a field is a sum of waves with the wavenumbers k. Mirrors and shifts are
# exact on the wave coefficients, also for shifts that are not a whole number of grid points.

def _reflect_fourier(coeff, k, axis):
    """Coefficients of f(-x) along a Fourier axis. Complex fields (ComplexFourier): the coefficients
    of k and -k change places. Real fields (RealFourier, coefficients stored as (cos, -sin) pairs):
    the sine coefficients change sign."""
    if np.iscomplexobj(coeff):
        return np.take(coeff, _reflection_perm(k), axis=axis)
    sign = np.where(np.arange(coeff.shape[axis]) % 2, -1.0, 1.0)
    return coeff*sign.reshape(_axis_shape(coeff, axis))


def _shift_fourier(coeff, k, d, axis):
    """Coefficients of f(x + d) along a Fourier axis: the phase exp(i k d) for complex fields,
    the rotation of each (cos, -sin) pair by the angle k d for real fields."""
    if np.iscomplexobj(coeff):
        return coeff*np.exp(1j*k*d).reshape(_axis_shape(coeff, axis))
    c = np.moveaxis(coeff, axis, -1)
    a, b = c[..., 0::2], c[..., 1::2]
    cos, sin = np.cos(k[0::2]*d), np.sin(k[0::2]*d)
    out = np.empty_like(c)
    out[..., 0::2] = a*cos - b*sin
    out[..., 1::2] = a*sin + b*cos
    return np.moveaxis(out, -1, axis)


# Along an angle Dedalus orders the coefficients in another way, so mirrors and turns work on the
# grid values. The angle phi = 2 pi j/N has the wavenumbers 0, 1, 2, ...

def fourier_on_grid(values, factor, axis):
    """Multiply every wave exp(i m phi) of real grid values by factor(m), along the angle `axis`."""
    m = np.arange(values.shape[axis]//2 + 1)
    waves = np.fft.rfft(values, axis=axis)
    return np.fft.irfft(waves*factor(m).reshape(_axis_shape(waves, axis)), values.shape[axis], axis=axis)


def _reflection_perm(k, tol=1e-12):
    """Index permutation mapping each Fourier wavenumber k to -k
    (the Nyquist mode, which has no partner, maps to itself)."""
    perm = np.arange(len(k))
    for i, ki in enumerate(k):
        j = np.where(np.abs(k + ki) < tol)[0]
        if len(j) > 0:
            perm[i] = j[0]
    return perm


def _axis_shape(coeff, axis):
    """Shape that lets a 1-D array multiply coeff along `axis` only, e.g. (1, -1, 1)."""
    shape = [1]*coeff.ndim
    shape[axis] = -1
    return shape
