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
import struct

import dateutil.parser
import numpy as np

# We run serial I/O through scipy. This has several advantages:
# 1) lightweight, 2) can handle streams
from scipy.io import netcdf_file

from ..Exceptions import CorruptFile, FileFormatMismatch, MetadataAlreadyFixedByFile
from ..HeightContainer import NonuniformLineScanInterface, UniformTopographyInterface
from ..NonuniformLineScan import NonuniformLineScan
from ..Support.JSON import ExtendedJSONEncoder
from ..Support.UnitConversion import mangle_length_unit_ascii, mangle_length_unit_utf8
from ..UniformLineScanAndTopography import Topography, UniformLineScan
from .common import check_stream_size
from .Reader import ChannelInfo, MagicMatch, ReaderBase

format_to_scipy_version = {"NETCDF3_CLASSIC": 1, "NETCDF3_64BIT_OFFSET": 2}


# we subclass the netcdf_file class such that it
# is not closed by garbage collector in case of file streams
#: Number of values written to a NetCDF variable at a time
_WRITE_BLOCK_SIZE = 2**20

#: What `_SpecialNetCDFFile` uses of scipy's `netcdf_file` that is not part of
#: its interface
_SCIPY_INTERNALS = ("_pack_begin", "_write_var_padding")


class _SpecialNetCDFFile(netcdf_file):
    """
    `scipy.io.netcdf_file` that does not close a stream it was given, and
    that can write a variable from an array without holding the data twice.

    scipy keeps the data of every variable in an array of the file's byte
    order and converts that to bytes as a whole when the file is written:
    for a variable assigned from an array, three copies of the data exist at
    that moment. `write_streamed` assigns nothing; the variable is converted
    and written block by block when the file is written (`_write_var_data`).
    The file is the same, byte for byte.
    """

    def close(self):
        if self.filename != "None":
            super().close()
        else:
            self.flush()
        # we want to disable calling closing the file
        # in case of file streams

    __del__ = close

    def write_streamed(self, name, data):
        """
        Have the variable `name` take its values from the array `data`,
        which must not change before the file is closed. Stands in for
        `variable[...] = data`.
        """
        var = self.variables[name]
        if len(data) == 0:
            var[...] = data
            return
        # The first row is assigned the usual way: with `maskandscale` this
        # records the missing value in the attributes of the variable
        var[0:1] = data[0:1]
        if var.isrec or not all(hasattr(self, attr) for attr in _SCIPY_INTERNALS):
            # Not as this class knows scipy to write a variable
            self._assign(var, data)
            return
        # Through `__dict__`: an attribute set on a `netcdf_file` becomes an
        # attribute of the NetCDF file
        self.__dict__.setdefault("_streamed", {})[name] = data

    @staticmethod
    def _assign(var, data):
        """`var[...] = data` in blocks, which spares the copies of the
        conversion at full size (but not scipy's own of the variable)"""
        for rows in _blocks(data):
            var[rows] = data[rows]

    def _write_var_data(self, name):
        data = self.__dict__.get("_streamed", {}).get(name)
        if data is None:
            return super()._write_var_data(name)
        var = self.variables[name]
        if not all(hasattr(var, attr) for attr in ("_begin", "_vsize")):
            # Not as this class knows scipy to write a variable
            self._assign(var, data)
            return super()._write_var_data(name)

        # Set begin in file header (as `netcdf_file._write_var_data` does)
        begin = self.fp.tell()
        self.fp.seek(var._begin)
        self._pack_begin(begin)
        self.fp.seek(begin)

        # Convert and write the data block by block
        for rows in _blocks(data):
            block = data[rows]
            if var.maskandscale:
                # As `netcdf_variable.__setitem__` converts what it is assigned
                block = (block - var._attributes.get("add_offset", 0.0)) / var._attributes.get(
                    "scale_factor", 1.0
                )
                block = np.ma.asarray(block).filled(var._attributes["_FillValue"])
            self.fp.write(np.ascontiguousarray(block, dtype=var.data.dtype).tobytes())
        self._write_var_padding(var, var._vsize - var.data.size * var.data.itemsize)


def _blocks(data):
    """Slices that split the first axis of `data` into blocks of about
    `_WRITE_BLOCK_SIZE` values"""
    rows = max(1, _WRITE_BLOCK_SIZE // max(1, data[0].size))
    return [slice(i, i + rows) for i in range(0, len(data), rows)]


# Sizes of the NetCDF 3 data types byte, char, short, int, float, double
_NETCDF3_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}


def _netcdf3_data_end(f):
    """
    Offset of the end of the data of a classic NetCDF (version 3) file,
    computed from the offsets (`begin`), dimensions and types of all
    variables in its header. Raises `CorruptFile` if the header itself is
    truncated.

    The sizes are computed from dimensions and types rather than taken from
    `vsize`, which is rounded up to four bytes (also for a single record
    variable, whose records are stored without padding) and is meaningless
    for variables larger than 4 GiB. Padding after the last values is not
    required to be present.
    """
    def read(nb_bytes):
        data = f.read(nb_bytes)
        if len(data) < nb_bytes:
            raise CorruptFile("The file ended within the NetCDF header; it is probably truncated.")
        return data

    def read_uint():
        return struct.unpack(">I", read(4))[0]

    def skip_name():
        length = read_uint()
        read(length + (-length % 4))

    def skip_attributes():
        read_uint()  # NC_ATTRIBUTE or ABSENT
        for _ in range(read_uint()):
            skip_name()
            nc_type, nb_elements = read_uint(), read_uint()
            nb_bytes = nb_elements * _NETCDF3_TYPE_SIZES[nc_type]
            read(nb_bytes + (-nb_bytes % 4))

    magic = read(4)
    offset_format = ">Q" if magic[3] == 2 else ">I"  # 64-bit offsets for version 2
    nb_records = read_uint()
    read_uint()  # NC_DIMENSION or ABSENT
    dimension_lengths = []
    for _ in range(read_uint()):
        skip_name()
        dimension_lengths += [read_uint()]
    skip_attributes()
    read_uint()  # NC_VARIABLE or ABSENT
    end = 0
    record_variables = []
    for _ in range(read_uint()):
        skip_name()
        dimension_ids = [read_uint() for _ in range(read_uint())]
        skip_attributes()
        nc_type = read_uint()
        read_uint()  # vsize
        begin, = struct.unpack(offset_format, read(struct.calcsize(offset_format)))
        lengths = [dimension_lengths[i] for i in dimension_ids]
        is_record_variable = len(lengths) > 0 and lengths[0] == 0  # Unlimited dimension
        if is_record_variable:
            lengths = lengths[1:]  # Size of a single record
        size = int(np.prod(lengths, dtype=np.int64)) * _NETCDF3_TYPE_SIZES[nc_type]
        if is_record_variable:
            record_variables += [(begin, size)]
        else:
            end = max(end, begin + size)
    if record_variables and nb_records not in (0, 0xFFFFFFFF):
        # Records are stored one after another, each variable padded to four
        # bytes within a record; a single record variable is not padded
        if len(record_variables) == 1:
            record_size = record_variables[0][1]
        else:
            record_size = sum(size + (-size % 4) for _, size in record_variables)
        end = max(end, *(begin + (nb_records - 1) * record_size + size for begin, size in record_variables))
    f.seek(0)
    return end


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
        self._var_kwargs = {}  # Keywords arguments to attach to variable creation
        if callable(fobj):
            fobj = fobj()
        if communicator is not None and communicator.size > 1:
            # For parallel I/O we need netCDF4
            from netCDF4 import Dataset

            self._nc = Dataset(
                fobj,
                "r",
                parallel=True,
                comm=communicator,
                format="NETCDF3_64BIT_OFFSET",
            )
        else:
            # We need to check magic ourselves if this is a stream because
            # netcdf_file may close the stream in case of error, probably
            # because of garbage collection
            if hasattr(fobj, "seek"):
                magic = fobj.read(3)
                if not magic == b"CDF":
                    raise TypeError("File or stream is not a valid NetCDF 3 file")
                # we must rewind the file
                fobj.seek(0)
                # scipy fails with numpy errors on truncated files
                check_stream_size(fobj, _netcdf3_data_end(fobj))
            else:
                with open(fobj, "rb") as f:
                    if f.read(3) == b"CDF":
                        f.seek(0)
                        check_stream_size(f, _netcdf3_data_end(f))

            self._nc = _SpecialNetCDFFile(fobj, "r", maskandscale=True)

        self._communicator = communicator
        self._n_dim = self._nc.dimensions["n"] if "n" in self._nc.dimensions else None
        self._x_dim = self._nc.dimensions["x"] if "x" in self._nc.dimensions else None
        self._y_dim = self._nc.dimensions["y"] if "y" in self._nc.dimensions else None
        self._x_var = self._nc.variables["x"] if "x" in self._nc.variables else None
        self._y_var = self._nc.variables["y"] if "y" in self._nc.variables else None
        if "heights" not in self._nc.variables:
            # This is a NetCDF file, but not one written according to the
            # conventions described above (e.g. a GXSM file)
            self._heights_var = None
            self.close()
            raise FileFormatMismatch(
                "NetCDF file does not contain a variable named 'heights'."
            )
        self._heights_var = self._nc.variables["heights"]
        self._mask_var = (
            self._nc.variables["mask"] if "mask" in self._nc.variables else None
        )

        # The following information may be missing from the NetCDF file
        self._physical_sizes = None
        self._periodic = False
        self._unit = None
        self._info = {}

        # Deserialize info dictionary, if present
        try:
            self._info = json.loads(self._nc.json)
        except AttributeError:
            pass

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
            if self._y_var is not None:
                # ...and it is 2D
                try:
                    self._physical_sizes = (
                        float(self._x_var.length),
                        float(self._y_var.length),
                    )
                except AttributeError:
                    pass
            else:
                # ...and it is 1D (a line scan)
                try:
                    self._physical_sizes = (float(self._x_var.length),)
                except AttributeError:
                    pass

        # Determine if the topography is periodic
        try:
            self._periodic = self._x_var.periodic != 0
        except AttributeError:
            pass

        # Determine unit of topography
        try:
            self._unit = mangle_length_unit_utf8(self._x_var.unit)
        except AttributeError:
            pass

        # Check unit consistency
        if self._y_var is not None:
            try:
                y_unit = mangle_length_unit_utf8(self._y_var.unit)
            except AttributeError:
                y_unit = None
            if y_unit is not None and y_unit != self._unit:
                raise ValueError("Units for x- and y-coordinate in NetCDF file differ.")

        try:
            heights_unit = mangle_length_unit_utf8(self._heights_var.unit)
        except AttributeError:
            heights_unit = None
        if heights_unit is not None and heights_unit != self._unit:
            raise ValueError(
                "Units for x-coordinate and heights in NetCDF file differ."
            )

    def __del__(self):
        self.close()

    def close(self):
        if self._nc is not None:
            if self._x_var is not None:
                del self._x_var
            if self._y_var is not None:
                del self._y_var
            if self._heights_var is not None:
                del self._heights_var

            del self._nc
            self._nc = None

    @property
    def channels(self):
        if self._x_dim is not None:
            # This is a uniform topography
            uniform = True
            try:
                # netCDF4
                nx = self._x_dim.size
            except AttributeError:
                # scipy.io.netcdf_file
                nx = self._x_dim
            nb_grid_pts = (nx,)
            if self._y_dim is not None:
                # This is a 2D topography
                try:
                    # netCDF4
                    ny = self._y_dim.size
                except AttributeError:
                    # scipy.io.netcdf_file
                    ny = self._y_dim
                nb_grid_pts = (nx, ny)
        else:
            # This is a nonuniform line scan; the number of points is stored
            # in the 'n' dimension (there is no 'x' dimension here, which is
            # why we ended up in this branch)
            uniform = False
            try:
                # netCDF4
                nx = self._n_dim.size
            except AttributeError:
                # scipy.io.netcdf_file
                nx = self._n_dim
            nb_grid_pts = (nx,)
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

        heights = self._heights_var[...]
        if self._mask_var is not None:
            heights = np.ma.masked_where(self._mask_var[...], heights)
        if not np.ma.is_masked(heights):
            # If is it not masked, make sure it becomes a proper numpy array
            heights = np.array(heights)
        heights = heights.copy()

        if subdomain_locations is None and nb_subdomain_grid_pts is None:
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
                    self._x_var[...].copy(), heights, unit=unit, info=_info
                )
        else:
            if self._y_dim is None:
                raise ValueError(
                    "Parallel reading only works for topographies, not line scans."
                )

            physical_sizes = self._check_physical_sizes(
                physical_sizes, self._physical_sizes
            )

            topo = Topography(
                heights,
                physical_sizes,
                periodic=self._periodic if periodic is None else periodic,
                decomposition="domain",
                subdomain_locations=subdomain_locations,
                nb_subdomain_grid_pts=nb_subdomain_grid_pts,
                communicator=self.communicator,
                unit=unit,
                info=_info,
            )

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


def write_nc_uniform(topography, fobj, format="NETCDF3_64BIT_OFFSET"):
    """
    Write topography into a NetCDF file.

    Parameters
    ----------
    topography : :obj:`SurfaceTopography`
        The topography to write to disk.
    fobj : str or stream
        Name of the NetCDF file or file stream
    format : str
        NetCDF file format. Default is 'NETCDF3_64BIT_OFFSET'.
    """
    if topography.communicator is not None and topography.communicator.size > 1:
        from netCDF4 import Dataset, default_fillvals

        kwargs = dict(
            format=format,
            parallel=topography.is_domain_decomposed,
            comm=topography.communicator,
        )
        var_kwargs = {"fill_value": default_fillvals["f8"]}
    else:
        Dataset = _SpecialNetCDFFile
        kwargs = dict(version=format_to_scipy_version[format], maskandscale=True)
        var_kwargs = {}
    if not topography.is_domain_decomposed and topography.communicator.rank > 0:
        # Only the root rank writes the file if the topography is not
        # decomposed; with `rank > 1` both ranks 0 and 1 would write the
        # same file concurrently and corrupt it
        return
    with Dataset(fobj, "w", **kwargs) as nc:
        # Serialize info dictionary as JSON and write to NetCDF file
        info = topography.info.copy()
        if info != {}:
            nc.json = json.dumps(info, ensure_ascii=True, cls=ExtendedJSONEncoder)

        # Create dimensions and heights variable
        try:
            nx, ny = topography.nb_grid_pts
        except ValueError:
            (nx,) = topography.nb_grid_pts

        nc.createDimension("x", nx)
        if topography.dim > 1:
            nc.createDimension("y", ny)
            spatial = ("x", "y")
            heights_var = nc.createVariable("heights", "f8", spatial, **var_kwargs)
        else:
            spatial = ("x",)
            heights_var = nc.createVariable("heights", "f8", spatial, **var_kwargs)

        # Storing and retrieving masked arrays does not work reliably in
        # NetCDF. We need to store the mask explicitly.
        mask_var = None
        if topography.has_undefined_data:
            mask_var = nc.createVariable("mask", "b", spatial, **var_kwargs)
            mask_var.maskandscale = False  # numpy-2: _FillValue overflows

        # Create variables for x- and y-positions, but only if physical_sizes
        # exist. (physical_sizes should always exist, but who knows...)
        if topography.physical_sizes is not None:
            try:
                sx, sy = topography.physical_sizes
            except ValueError:
                (sx,) = topography.physical_sizes

            x_var = nc.createVariable("x", "f8", ("x",), **var_kwargs)
            x_var.length = sx

            x_var.periodic = 1 if topography.is_periodic else 0
            if topography.unit is not None:
                # scipy.io.netcdf_file does not support UTF-8
                x_var.unit = mangle_length_unit_ascii(topography.unit)

            x_var[...] = np.arange(nx) / nx * sx
            if topography.dim > 1:
                y_var = nc.createVariable("y", "f8", ("y",), **var_kwargs)

                y_var.length = sy
                y_var.periodic = 1 if topography.is_periodic else 0
                if topography.unit is not None:
                    # scipy.io.netcdf_file does not support UTF-8
                    y_var.unit = mangle_length_unit_ascii(topography.unit)
                y_var[...] = np.arange(ny) / ny * sy

        h = topography.heights()
        if topography.is_domain_decomposed:
            heights_var.set_collective(True)
            heights_var[topography.subdomain_slices] = h
            if mask_var is not None:
                mask_var[topography.subdomain_slices] = np.ma.getmask(h)
        else:
            if isinstance(nc, _SpecialNetCDFFile):
                # Written from `h` as the file is closed, without a copy
                nc.write_streamed("heights", h)
                if mask_var is not None:
                    nc.write_streamed("mask", np.ma.getmaskarray(h))
            else:
                heights_var[...] = h
                if mask_var is not None:
                    mask_var[...] = np.ma.getmask(h)
        if topography.unit is not None:
            heights_var.unit = mangle_length_unit_ascii(topography.unit)


def write_nc_nonuniform(line_scan, fobj, format="NETCDF3_64BIT_OFFSET"):
    """
    Write nonuniform line scan into a NetCDF file.

    Parameters
    ----------
    line_scan : :obj:`SurfaceTopography`
        The topography to write to disk.
    fobj : str or stream
        Name of the NetCDF file or file stream
    format : str
        NetCDF file format. Default is 'NETCDF3_64BIT_OFFSET'.
    """
    if line_scan.communicator is not None and line_scan.communicator.size > 1:
        raise RuntimeError(
            "Parallel writing is not supported for nonuniform line scans"
        )

    with _SpecialNetCDFFile(
        fobj, "w", version=format_to_scipy_version[format], maskandscale=True
    ) as nc:
        # Serialize info dictionary as JSON and write to NetCDF file
        info = line_scan.info.copy()
        try:
            # We store the unit information separately
            del info["unit"]
        except KeyError:
            pass
        if info != {}:
            nc.json = json.dumps(info, cls=ExtendedJSONEncoder)

        (nx,) = line_scan.nb_grid_pts

        nc.createDimension("n", nx)

        x_var = nc.createVariable("x", "f8", ("n",))
        heights_var = nc.createVariable("heights", "f8", ("n",))

        x_var[...] = line_scan.positions()
        if line_scan.unit is not None:
            # scipy.io.netcdf_file does not support UTF-8
            x_var.unit = mangle_length_unit_ascii(line_scan.unit)
        heights_var[...] = line_scan.heights()


# Register analysis functions from this module
UniformTopographyInterface.register_function("to_netcdf", write_nc_uniform, domain_decomposition=True)
NonuniformLineScanInterface.register_function("to_netcdf", write_nc_nonuniform)
