#
# Copyright 2019-2024 Lars Pastewka
#           2020-2021 Michael Röttger
#           2019 Antoine Sanner
#
# ### MIT license
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

import json
import os

import dateutil.parser
import numpy as np
from NuMPI import MPI
from NuMPI.IO.NetCDF3 import NetCDF3File, NotNetCDFError, TruncatedFileError

from ..Exceptions import CorruptFile, FileFormatMismatch, MetadataAlreadyFixedByFile
from ..HeightContainer import NonuniformLineScanInterface, UniformTopographyInterface
from ..NonuniformLineScan import NonuniformLineScan
from ..Support.JSON import ExtendedJSONEncoder
from ..Support.UnitConversion import mangle_length_unit_ascii, mangle_length_unit_utf8
from ..UniformLineScanAndTopography import Topography, UniformLineScan
from .Reader import ChannelInfo, MagicMatch, ReaderBase

# NetCDF files are read and written by NuMPI's `NetCDF3File`: through MPI I/O
# for a file name, and through plain Python I/O for a stream. It transfers
# rectangular windows of a variable, so the heights are converted block by
# block and never held twice.

#: Versions of the classic format by the names the netCDF library gives them
format_to_version = {
    "NETCDF3_CLASSIC": 1,
    "NETCDF3_64BIT_OFFSET": 2,
    "NETCDF3_64BIT_DATA": 5,
}

#: Number of values written to a NetCDF variable at a time
_WRITE_BLOCK_SIZE = 2**20

#: Value stored for undefined heights (the default fill value of the netCDF
#: library); the undefined points are also marked in the variable `mask`
_FILL_VALUE = 9.9692099683868690e36


def _blocks(data):
    """Slices that split the first axis of `data` into blocks of about
    `_WRITE_BLOCK_SIZE` values"""
    if len(data) == 0:
        return []
    rows = max(1, _WRITE_BLOCK_SIZE // max(1, int(np.prod(data.shape[1:]))))
    return [slice(i, i + rows) for i in range(0, len(data), rows)]


def _file_name_or_stream(fobj):
    if hasattr(fobj, "read") or hasattr(fobj, "write"):
        return fobj
    return os.fspath(fobj)


def _read_variable(var, subdomain_locations=None, nb_subdomain_grid_pts=None):
    """
    Read a variable (or a window of it). Missing values (those equal to the
    attribute `_FillValue` or `missing_value`, or outside the valid range)
    are masked, and `scale_factor` and `add_offset` are applied. Returns a
    masked array only if a value is masked.
    """
    data = var.read(subdomain_locations, nb_subdomain_grid_pts, masked=True)
    mask = np.ma.getmask(data)
    data = np.ma.getdata(data)
    scale_factor = var.attributes.get("scale_factor")
    add_offset = var.attributes.get("add_offset")
    if scale_factor is not None or add_offset is not None:
        # In double precision: packed integers would overflow, and single
        # precision loses the heights next to a large offset
        data = np.asarray(data, dtype=np.float64) * (1.0 if scale_factor is None else scale_factor) \
            + (0.0 if add_offset is None else add_offset)
    if mask is not np.ma.nomask:
        data = np.ma.masked_array(data, mask=mask)
    return data


class NCReader(ReaderBase):
    _format = "nc"
    _mime_types = ["application/netcdf"]
    _file_extensions = ["nc"]

    _name = "Network Common Data Format (NetCDF)"
    _description = """
Topography data stored in a classic (version 3)
[NetCDF](https://www.unidata.ucar.edu/software/netcdf/) container. The
reader looks for a variable named `heights` that is interpreted as height
information. A two-dimensional `heights` array with dimensions `x` and `y`
is a topography map, a one-dimensional array with dimension `x` a uniform
line scan, and a one-dimensional array with dimension `n` a nonuniform line
scan whose positions are stored in the variable `x`.

For uniform data, the reader additionally looks for two (optional) variables
`x` and `y` that contain the x- and y-coordinates of the first and second
index of the height arrays. The attribute `length` of `x` and `y` contains
the physical size in the respective direction. The optional attribute `unit`
of these variables (and of `heights`) describes the physical unit. The
optional additional attribute `periodic` indicates whether the direction
contains periodic data. If `periodic` is missing, the reader interprets the
data as non-periodic.

If an additional variable `mask` is present, this variable is used to mark
undefined points. A global attribute `json` holds the `info` dictionary
serialized as JSON.

An example file layout (output of `ncdump -h`) containing a topography map
with 128 x 128 pixels looks like this:
```
netcdf test_nc_file {
dimensions:
    x = 128 ;
    y = 128 ;
variables:
    double x(x) ;
        x:length = 3 ;
        x:periodic = 1 ;
        x:unit = "um" ;
    double y(y) ;
        y:length = 3 ;
        y:periodic = 1 ;
        y:unit = "um" ;
    double heights(x, y) ;
        heights:unit = "um" ;
}
```
"""

    # Classic NetCDF magic (CDF format versions 1 and 2)
    _MAGIC_CDF = b'CDF'
    # HDF5 magic (for NetCDF4)
    _MAGIC_HDF5 = b'\x89HDF\r\n\x1a\n'

    @classmethod
    def can_read(cls, buffer: bytes) -> MagicMatch:
        if len(buffer) < len(cls._MAGIC_HDF5):
            return MagicMatch.MAYBE  # Buffer too short to determine
        if buffer.startswith(cls._MAGIC_CDF):
            return MagicMatch.YES
        if buffer.startswith(cls._MAGIC_HDF5):
            # NetCDF4 is HDF5-based, return MAYBE to allow H5Reader fallback
            return MagicMatch.MAYBE
        return MagicMatch.NO

    def __init__(self, fobj, communicator=None):
        self._nc = None
        if callable(fobj):
            fobj = fobj()
        fobj = _file_name_or_stream(fobj)
        if communicator is not None and communicator.size > 1:
            comm = communicator
        else:
            comm = MPI.COMM_SELF
        try:
            self._nc = NetCDF3File(fobj, "r", comm=comm)
        except NotNetCDFError:
            raise TypeError("File or stream is not a valid NetCDF 3 file") from None
        except TruncatedFileError as exc:
            raise CorruptFile(f"{exc} The file is probably truncated.") from None

        self._communicator = communicator
        dimensions = self._nc.dimensions
        variables = self._nc.variables
        self._n_dim = dimensions.get("n")
        self._x_dim = dimensions.get("x")
        self._y_dim = dimensions.get("y")
        self._x_var = variables.get("x")
        self._y_var = variables.get("y")
        self._heights_var = variables.get("heights")
        self._mask_var = variables.get("mask")
        if self._heights_var is None:
            # This is a NetCDF file, but not one written according to the
            # conventions described above (e.g. a GXSM file)
            self.close()
            raise FileFormatMismatch(
                "NetCDF file does not contain a variable named 'heights'."
            )

        # The following information may be missing from the NetCDF file
        self._physical_sizes = None
        self._periodic = False
        self._unit = None
        self._info = {}

        def attribute(var, name):
            return None if var is None else var.attributes.get(name)

        # Deserialize info dictionary, if present
        if "json" in self._nc.attributes:
            self._info = json.loads(self._nc.attributes["json"])

        # Processing steps applied by this package before the file was
        # written
        self._processing_steps = []
        if "processing_steps" in self._nc.attributes:
            self._processing_steps = json.loads(self._nc.attributes["processing_steps"])

        if "acquisition_time" in self._info:
            self._info["acquisition_time"] = dateutil.parser.parse(
                self._info["acquisition_time"]
            )

        # Determine physical sizes of topography
        if self._n_dim is not None:
            # This is a nonuniform topography
            pass
        else:
            # This is a uniform topography...
            sx = attribute(self._x_var, "length")
            sy = attribute(self._y_var, "length")
            if self._y_var is not None:
                # ...and it is 2D
                if sx is not None and sy is not None:
                    self._physical_sizes = (float(sx), float(sy))
            elif sx is not None:
                # ...and it is 1D (a line scan)
                self._physical_sizes = (float(sx),)

        # Determine if the topography is periodic
        periodic = attribute(self._x_var, "periodic")
        if periodic is not None:
            self._periodic = bool(periodic != 0)

        # Determine unit of topography
        unit = attribute(self._x_var, "unit")
        if unit is not None:
            self._unit = mangle_length_unit_utf8(unit)

        # Check unit consistency
        y_unit = attribute(self._y_var, "unit")
        if y_unit is not None and mangle_length_unit_utf8(y_unit) != self._unit:
            raise ValueError("Units for x- and y-coordinate in NetCDF file differ.")

        heights_unit = attribute(self._heights_var, "unit")
        if heights_unit is not None and mangle_length_unit_utf8(heights_unit) != self._unit:
            raise ValueError(
                "Units for x-coordinate and heights in NetCDF file differ."
            )

    def __del__(self):
        try:
            self.close()
        except Exception:
            # E.g. MPI is finalized already when the interpreter exits
            pass

    def close(self):
        nc, self._nc = getattr(self, "_nc", None), None
        if nc is not None:
            nc.close()

    @property
    def channels(self):
        if self._x_dim is not None:
            # This is a uniform topography
            uniform = True
            nb_grid_pts = (self._x_dim,)
            if self._y_dim is not None:
                # This is a 2D topography
                nb_grid_pts = (self._x_dim, self._y_dim)
        else:
            # This is a nonuniform line scan; the number of points is stored
            # in the 'n' dimension (there is no 'x' dimension here, which is
            # why we ended up in this branch)
            uniform = False
            nb_grid_pts = (self._n_dim,)
        return [
            ChannelInfo(
                self,
                0,
                name="Default",
                dim=len(nb_grid_pts),
                nb_grid_pts=nb_grid_pts,
                physical_sizes=self._physical_sizes,
                periodic=self._periodic,
                uniform=uniform,
                undefined_data=self._mask_var is not None,
                unit=self._unit,
                info=self._info,
            )
        ]

    def _heights(self, subdomain_locations=None, nb_subdomain_grid_pts=None):
        """The heights (or a window of them), with undefined points masked"""
        heights = _read_variable(
            self._heights_var, subdomain_locations, nb_subdomain_grid_pts
        )
        if self._mask_var is not None:
            mask = self._mask_var.read(subdomain_locations, nb_subdomain_grid_pts) != 0
            if mask.any():
                heights = np.ma.masked_array(
                    np.ma.getdata(heights), mask=mask | np.ma.getmaskarray(heights)
                    if np.ma.isMaskedArray(heights) else mask
                )
        return heights

    def topography(
        self,
        channel_index=None,
        physical_sizes=None,
        height_scale_factor=None,
        unit=None,
        info={},
        periodic=None,
        subdomain_locations=None,
        nb_subdomain_grid_pts=None,
    ):
        if channel_index is not None and channel_index != 0:
            raise ValueError("`channel_index` must be None or 0.")

        if unit is not None:
            if self._unit is not None:
                raise MetadataAlreadyFixedByFile("unit")
        else:
            unit = self._unit

        _info = self._info.copy()
        _info.update(info)

        if subdomain_locations is None and nb_subdomain_grid_pts is None:
            heights = self._heights()
            if self._x_dim is not None:
                physical_sizes = self._check_physical_sizes(
                    physical_sizes, self._physical_sizes
                )
                # This is a uniform topography...
                if self._y_dim is not None:
                    # ...and it is 2D
                    topo = Topography(
                        heights,
                        physical_sizes,
                        periodic=self._periodic if periodic is None else periodic,
                        unit=unit,
                        info=_info,
                    )
                else:
                    # .. and it is 1D
                    topo = UniformLineScan(
                        heights,
                        physical_sizes,
                        periodic=self._periodic if periodic is None else periodic,
                        unit=unit,
                        info=_info,
                    )
            else:
                if physical_sizes is not None:
                    raise ValueError(
                        "You cannot specify physical sizes for a nonuniform topography."
                    )

                if self._periodic:
                    raise ValueError(
                        "NetCDF file indicates periodicity, but this is a nonuniform line scan which "
                        "cannot be periodic."
                    )

                # This is a nonuniform line scan
                topo = NonuniformLineScan(
                    _read_variable(self._x_var), heights, unit=unit, info=_info
                )
        else:
            if self._y_dim is None:
                raise ValueError(
                    "Parallel reading only works for topographies, not line scans."
                )

            physical_sizes = self._check_physical_sizes(
                physical_sizes, self._physical_sizes
            )

            if self._communicator is not None and self._communicator.size > 1:
                # Every process reads its subdomain only
                topo = Topography(
                    self._heights(subdomain_locations, nb_subdomain_grid_pts),
                    physical_sizes,
                    periodic=self._periodic if periodic is None else periodic,
                    decomposition="subdomain",
                    nb_grid_pts=(self._x_dim, self._y_dim),
                    subdomain_locations=subdomain_locations,
                    nb_subdomain_grid_pts=nb_subdomain_grid_pts,
                    communicator=self.communicator,
                    unit=unit,
                    info=_info,
                )
            else:
                topo = Topography(
                    self._heights(),
                    physical_sizes,
                    periodic=self._periodic if periodic is None else periodic,
                    decomposition="domain",
                    subdomain_locations=subdomain_locations,
                    nb_subdomain_grid_pts=nb_subdomain_grid_pts,
                    communicator=self.communicator,
                    unit=unit,
                    info=_info,
                )

        # The heights of the file are the result of these steps
        topo._store_processing_steps(self._processing_steps)

        if height_scale_factor is not None:
            if "unit" in _info:
                raise MetadataAlreadyFixedByFile(
                    "height_scale_factor",
                    "The height_scale_factor cannot be given for NC files "
                    "if units are present in the file.",
                )
                # See https://github.com/ContactEngineering/SurfaceTopography/pull/99#discussion_r648364687
            topo = topo.scale(height_scale_factor)

        return topo

    @property
    def communicator(self):
        return self._communicator

    channels.__doc__ = ReaderBase.channels.__doc__
    topography.__doc__ = ReaderBase.topography.__doc__


def _version(format):
    if format is None:
        # CDF-2, and CDF-5 only for data that CDF-2 cannot hold
        return None
    try:
        return format_to_version[format]
    except KeyError:
        raise ValueError(
            f"Unknown NetCDF format '{format}'; it must be one of "
            f"{', '.join(format_to_version)}."
        ) from None


def write_nc_uniform(topography, fobj, format=None):
    """
    Write topography into a NetCDF file.

    The heights are written block by block, so that no second copy of them
    is made. Undefined points are stored as the fill value of the variable
    `heights` and marked in the variable `mask`.

    Parameters
    ----------
    topography : :obj:`SurfaceTopography`
        The topography to write to disk.
    fobj : str or stream
        Name of the NetCDF file or file stream. A domain-decomposed
        topography on more than one MPI process needs a file name.
    format : str, optional
        NetCDF file format: 'NETCDF3_CLASSIC', 'NETCDF3_64BIT_OFFSET' or
        'NETCDF3_64BIT_DATA'. By default 'NETCDF3_64BIT_OFFSET', and
        'NETCDF3_64BIT_DATA' for the rare topography that the former cannot
        hold (a mask of 4 GiB or more, i.e. beyond 65,536 x 65,536 points).
    """
    communicator = topography.communicator
    decomposed = topography.is_domain_decomposed and communicator is not None and communicator.size > 1
    if not decomposed and communicator is not None and communicator.rank > 0:
        # Only the root rank writes the file if the topography is not
        # decomposed; with `rank > 1` both ranks 0 and 1 would write the
        # same file concurrently and corrupt it
        return
    root = not decomposed or communicator.rank == 0

    with NetCDF3File(
        _file_name_or_stream(fobj), "w",
        comm=communicator if decomposed else MPI.COMM_SELF,
        version=_version(format),
    ) as nc:
        # Serialize info dictionary as JSON and write to NetCDF file
        info = topography.info.copy()
        if info != {}:
            nc.attributes["json"] = json.dumps(info, ensure_ascii=True, cls=ExtendedJSONEncoder)
        # The file holds the heights that the pipeline produced
        steps = topography.processing_steps
        if steps:
            nc.attributes["processing_steps"] = json.dumps(steps, ensure_ascii=True)

        try:
            nx, ny = topography.nb_grid_pts
        except ValueError:
            (nx,) = topography.nb_grid_pts

        unit = {}
        if topography.unit is not None:
            # ASCII, as older versions of this reader expect
            unit = {"unit": mangle_length_unit_ascii(topography.unit)}

        nc.create_dimension("x", nx)
        if topography.dim > 1:
            nc.create_dimension("y", ny)
            spatial = ("x", "y")
        else:
            spatial = ("x",)

        # The variables are stored in the order they are created in. The
        # heights come last: the last variable of a file may exceed 4 GiB.

        # Create variables for x- and y-positions, but only if physical_sizes
        # exist. (physical_sizes should always exist, but who knows...)
        x_var = y_var = None
        if topography.physical_sizes is not None:
            try:
                sx, sy = topography.physical_sizes
            except ValueError:
                (sx,) = topography.physical_sizes
            periodic = 1 if topography.is_periodic else 0
            x_var = nc.create_variable(
                "x", "f8", ("x",), {"length": float(sx), "periodic": periodic, **unit}
            )
            if topography.dim > 1:
                y_var = nc.create_variable(
                    "y", "f8", ("y",), {"length": float(sy), "periodic": periodic, **unit}
                )

        # Storing and retrieving masked arrays does not work reliably in
        # NetCDF. We need to store the mask explicitly.
        mask_var = None
        if topography.has_undefined_data:
            mask_var = nc.create_variable("mask", "i1", spatial)

        heights_attributes = dict(unit)
        if mask_var is not None:
            heights_attributes["_FillValue"] = _FILL_VALUE
        heights_var = nc.create_variable("heights", "f8", spatial, heights_attributes)

        if x_var is not None:
            x_var.write(np.arange(nx) / nx * sx if root else None)
        if y_var is not None:
            y_var.write(np.arange(ny) / ny * sy if root else None)

        # Block by block: filling the undefined points and the conversion to
        # the byte order of the file then need the memory of a block, not of
        # the heights of the process. The heights are evaluated block by
        # block, too: those of the last pipeline steps do not exist as a whole
        h = topography.heights_view()
        blocks = _blocks(h)
        nb_blocks = len(blocks)
        if decomposed:
            # Writes are collective, so every process makes as many as the
            # one with the most blocks; those that have run out write nothing
            location = tuple(topography.subdomain_locations)
            nb_blocks = communicator.allreduce(nb_blocks, op=MPI.MAX)
        else:
            location = (0,) * h.ndim

        def write(var, get):
            for i in range(nb_blocks):
                if i < len(blocks):
                    rows = blocks[i]
                    var.write(get(h[rows]), (location[0] + rows.start,) + location[1:])
                else:
                    var.write(None)

        if mask_var is not None:
            write(mask_var, np.ma.getmaskarray)
        write(heights_var, lambda block: np.ma.filled(block, _FILL_VALUE))


def write_nc_nonuniform(line_scan, fobj, format=None):
    """
    Write nonuniform line scan into a NetCDF file.

    Parameters
    ----------
    line_scan : :obj:`SurfaceTopography`
        The topography to write to disk.
    fobj : str or stream
        Name of the NetCDF file or file stream
    format : str, optional
        NetCDF file format: 'NETCDF3_CLASSIC', 'NETCDF3_64BIT_OFFSET' or
        'NETCDF3_64BIT_DATA'. (Default: 'NETCDF3_64BIT_OFFSET')
    """
    if line_scan.communicator is not None and line_scan.communicator.size > 1:
        raise RuntimeError(
            "Parallel writing is not supported for nonuniform line scans"
        )

    with NetCDF3File(
        _file_name_or_stream(fobj), "w", comm=MPI.COMM_SELF, version=_version(format)
    ) as nc:
        # Serialize info dictionary as JSON and write to NetCDF file
        info = line_scan.info.copy()
        try:
            # We store the unit information separately
            del info["unit"]
        except KeyError:
            pass
        if info != {}:
            nc.attributes["json"] = json.dumps(info, cls=ExtendedJSONEncoder)
        steps = line_scan.processing_steps
        if steps:
            nc.attributes["processing_steps"] = json.dumps(steps, ensure_ascii=True)

        (nx,) = line_scan.nb_grid_pts

        nc.create_dimension("n", nx)

        unit = {}
        if line_scan.unit is not None:
            unit = {"unit": mangle_length_unit_ascii(line_scan.unit)}
        x_var = nc.create_variable("x", "f8", ("n",), unit)
        heights_var = nc.create_variable("heights", "f8", ("n",))

        x_var.write(line_scan.positions())
        heights_var.write(line_scan.heights())


# Register analysis functions from this module
UniformTopographyInterface.register_function("to_netcdf", write_nc_uniform, domain_decomposition=True)
NonuniformLineScanInterface.register_function("to_netcdf", write_nc_nonuniform)
