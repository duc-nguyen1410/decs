"""
The directions of a domain: what is periodic, what is an angle, what ends at a wall.

The idea
--------
Dedalus describes a domain by its bases. A box has one basis for each direction, but a disk, a sphere or a
ball has one basis for two or three directions. Here the bases are translated into a plain list with one
Direction for each axis of the grid. The rest of DECS only asks this list, so it works in every domain:

    domain            directions of the grid     kinds
    box               x, (y,) z                  periodic, or interval between walls
    disk, annulus     phi, r                     angle, radius
    pipe, cylinders   z, phi, r                  periodic, angle, radius   (Dedalus needs z first)
    sphere            phi, theta                 angle, latitude
    shell, ball       phi, theta, r              angle, latitude, radius

What the kinds allow:

    kind         shift                 mirror
    periodic     by a part of L        x -> -x
    angle        a turn about the axis phi -> -phi
    interval     no                    about the middle
    latitude     no                    north <-> south
    radius       no                    no

A model creates its bases as usual in Dedalus and does nothing else for this.
"""
from typing import NamedTuple

import numpy as np
import dedalus.public as de

CURVED = {de.PolarCoordinates: ('angle', 'radius'),
          de.S2Coordinates: ('angle', 'latitude'),
          de.SphericalCoordinates: ('angle', 'latitude', 'radius')}


class Direction(NamedTuple):
    """One axis of the grid."""
    name: str        # name of the coordinate: 'x', 'phi', ...
    kind: str        # 'periodic', 'angle', 'interval', 'latitude' or 'radius'
    length: float    # length of the box in this direction, 2*pi for an angle, None for latitude and radius
    axis: int        # axis of the grid data, counted from the end: -1 is the last direction
    basis: object    # the Dedalus basis it belongs to

    @property
    def can_shift(self):
        """True if a flow can be shifted (or turned) along this direction."""
        return self.kind in ('periodic', 'angle')


def directions_of(bases):
    """The list of Directions of a domain, in the order of the grid axes."""
    dim = sum(basis.dim for basis in bases)
    found = []
    for basis in bases:
        if basis.dim == 1:
            kinds = [('periodic' if hasattr(basis, 'wavenumbers') else 'interval', basis.bounds[1] - basis.bounds[0])]
            names = [basis.coord.name]
        else:
            kinds = [(kind, 2*np.pi if kind == 'angle' else None) for kind in CURVED[type(basis.coordsys)]]
            names = [coord.name for coord in basis.coordsys.coords]
        for name, (kind, length) in zip(names, kinds):
            found.append(Direction(name, kind, length, len(found) - dim, basis))
    return found


def components(field):
    """Number of components of a field: 1 for a scalar, 3 for a vector in 3-D, 9 for a tensor of rank 2."""
    return int(np.prod([system.dim for system in field.tensorsig], dtype=int))
