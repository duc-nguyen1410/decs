"""
Saving and loading the state of a flow, in files of type .nc (NetCDF, the default) or .h5 (HDF5).

A file holds the grid values of every field and the grid itself:

    te, sa, ...    a scalar field, under its own name
    u_0, u_1, ...  the components of a vector field: (u, w) in 2-D, (u, v, w) in 3-D
    <name>_imag    the imaginary part of a complex field (of a model that sets self.complex_fields)
    x, y, z        the grid points
    dim            2 or 3 (called dim_attr in .nc files)

The two types store the axes in opposite order. A .h5 file keeps the order of Dedalus, [x, y, z].
A .nc file uses [z, y, x], the standard of NetCDF that programs such as ParaView expect.
Between two circles the axes are phi and r instead of x and z, and the components (u_phi, u_r).

StateIO is a part of FluidModel (base.py) and uses its fields, grid_axes, dist, dim and ext.
"""
import os
import logging
import numpy as np
import h5py
from .domain import components

logger = logging.getLogger(__name__)


class StateIO:
    """The methods save_state and load_state of every flow model."""

    # ---- saving ----
    def save_state(self, filename, state_vector=None, dealias=False):
        """Save the current state, or state_vector if given, to the file `filename` + self.ext.

        filename has no extension; its folder is created if needed. dealias=True writes the finer
        grid that the fields use for products, instead of the normal grid."""
        if state_vector is not None:
            self.set_state(state_vector)
        filename = filename + self.ext
        target_dir = os.path.dirname(filename)
        if self.dist.comm.rank == 0:
            if target_dir and not os.path.exists(target_dir):
                os.makedirs(target_dir)
        self.dist.comm.Barrier() # Wait for directory to exist before writing
        logger.info(f"Saving state to {filename}")

        # All processes take part in collecting the data; process 0 alone writes the file
        gathered = self._gather_fields(dealias)
        if self.dist.comm.rank == 0:
            if self.ext == '.h5':
                self._write_h5(filename, gathered, dealias)
            elif self.ext == '.nc':
                self._write_nc(filename, gathered, dealias)
            else:
                raise ValueError(f"Unsupported file extension: {self.ext}")
        self.dist.comm.Barrier()

    def _gather_fields(self, dealias):
        """The complete grid values of all fields, as a list of (name in the file, data, is vector).
        The shape of data is [x, y, z], with the component in front for a vector."""
        # Fields listed in self.complex_fields (complex amplitudes of waves)
        # also store their imaginary part
        complex_fields = getattr(self, 'complex_fields', ())
        gathered = []
        for field in self.fields:
            if not dealias: field.change_scales(1.0)
            data = field.allgather_data('g')
            is_vector = len(field.tensorsig) > 0
            if is_vector:       # one component after the other, also for a tensor
                data = data.reshape((-1,) + data.shape[-self.dim:])
            gathered.append((field.name, data.real, is_vector))
            if field.name in complex_fields:
                gathered.append((field.name + '_imag', data.imag, is_vector))
        return gathered

    def _write_h5(self, filename, gathered, dealias):
        """Write a .h5 file, with the axes in the order [x, y, z]."""
        with h5py.File(filename, mode='w') as f:
            for name, data, is_vector in gathered:
                if is_vector:
                    for i in range(data.shape[0]):
                        f.create_dataset(f'{name}_{i}', data=data[i])
                else:
                    f.create_dataset(name, data=data)
            for axis, points in self.grid_axes(dealias):
                f.create_dataset(axis, data=points)
            f.attrs['dim'] = self.dim

    def _write_nc(self, filename, gathered, dealias):
        """Write a .nc file, with the axes in the order [z, y, x]: .T turns the arrays around."""
        try:
            import netCDF4 as nc
        except ImportError:
            raise ImportError("netCDF4 library is required for .nc output.")

        with nc.Dataset(filename, mode='w', format='NETCDF4') as ds:
            ds.dim_attr = self.dim
            axes = self.grid_axes(dealias)[::-1]
            axis_names = tuple(axis for axis, _ in axes)
            for axis, points in axes:
                ds.createDimension(axis, points.size)
                var = ds.createVariable(axis, 'f8', (axis,))
                var[:] = points.flatten()   # Dedalus gives the points as a 2-D or 3-D array

            for name, data, is_vector in gathered:
                if is_vector:
                    for i in range(data.shape[0]):
                        var = ds.createVariable(f'{name}_{i}', 'f8', axis_names)
                        var[:] = data[i].T
                else:
                    var = ds.createVariable(name, 'f8', axis_names)
                    var[:] = data.T

    # ---- loading ----
    def load_state(self, filename):
        """Read the file `filename` + self.ext, written by save_state, into the fields of the model.
        Files written with dealias=True (the finer grid) are read in the same way."""
        filename = filename + self.ext
        logger.info(f"Loading state from {filename}")

        if self.ext == '.h5':
            with h5py.File(filename, mode='r') as f:
                self._read_fields(f, lambda name: f[name][:])
        elif self.ext == '.nc':
            try:
                import netCDF4 as nc
            except ImportError:
                raise ImportError("netCDF4 library is required to load .nc files.")
            with nc.Dataset(filename, mode='r') as ds:
                # .T turns [z, y, x] of the file back into [x, y, z]
                self._read_fields(ds.variables, lambda name: ds.variables[name][:].T)
        else:
            raise ValueError(f"Unsupported file extension: {self.ext}")

    def _read_fields(self, stored, read):
        """Fill all fields from an open file. stored: the names in the file. read(name): the array
        of that name, in the order [x, y, z]."""
        for field in self.fields:
            if len(field.tensorsig) > 0:
                first = read(f'{field.name}_0')
                shape = tuple(system.dim for system in field.tensorsig) + first.shape
                rest = [read(f'{field.name}_{i}') for i in range(1, components(field))]
                data = np.stack([first] + rest).reshape(shape)
            else:
                data = read(field.name)
                if field.name + '_imag' in stored:         # complex amplitude
                    data = data + 1j*read(field.name + '_imag')
            # every process gets the complete array; Dedalus keeps the part that belongs to it
            field.load_from_global_grid_data(data)
