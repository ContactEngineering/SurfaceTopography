#
# Copyright 2022-2024 Lars Pastewka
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

#
# Reference information and implementations:
# http://gwyddion.net/documentation/user-guide-en/gwyfile-format.html
# https://sourceforge.net/p/gwyddion/code/HEAD/tree/trunk/gwyddion/modules/file/gwyfile.c
#

import io
import os
import re
from struct import calcsize, pack, unpack

import numpy as np

from ..Exceptions import CorruptFile, FileFormatMismatch, MetadataAlreadyFixedByFile
from ..HeightContainer import UniformTopographyInterface
from ..Support.UnitConversion import (
    get_unit_conversion_factor,
    is_length_unit,
    mangle_length_unit_utf8,
)
from ..UniformLineScanAndTopography import Topography
from . import processing as P
from .common import OpenFromAny, check_stream_size, stream_size
from .Reader import ChannelInfo, MagicMatch, ReaderBase


def _read_null_terminated_string(f):
    characters = []
    while (character := f.read(1)) != b"\x00":
        if character == b"":
            # Without this check, reading at the end of a truncated file
            # would loop forever
            raise CorruptFile("The file ended within a string; it is probably truncated.")
        characters += [character]
    return b"".join(characters).decode("utf-8")


def _gwy_read_atomic(f, atomic_type):
    atomic_size = calcsize("<" + atomic_type)
    (value,) = unpack("<" + atomic_type, f.read(atomic_size))
    if atomic_type == "b":  # booleans are special
        return value != 0
    return value


_gwy_atomic_readers = {
    "b": lambda f, **kwargs: _gwy_read_atomic(f, "b"),
    "c": lambda f, **kwargs: _gwy_read_atomic(f, "c"),
    "i": lambda f, **kwargs: _gwy_read_atomic(f, "i"),
    "q": lambda f, **kwargs: _gwy_read_atomic(f, "q"),
    "d": lambda f, **kwargs: _gwy_read_atomic(f, "d"),
    "s": lambda f, **kwargs: _read_null_terminated_string(f),
}


def _gwy_read_array(f, atomic_type, skip_arrays=False, size=None):
    """
    Read an array of atomic values. `size` is the total size of the stream;
    it is determined once per file and passed to all readers, because
    determining it is expensive for compressed streams.
    """
    offset = f.tell()
    (nb_items,) = unpack("<L", f.read(4))
    type = np.dtype(atomic_type)
    check_stream_size(f, f.tell() + nb_items * type.itemsize, size=size)
    if skip_arrays:
        # Skip reading this data
        f.seek(type.itemsize * nb_items, os.SEEK_CUR)
        return {
            "offset": offset,
            "type": atomic_type,
        }  # If we skip reading the array, return the file offset
    else:
        return np.frombuffer(f.read(nb_items * type.itemsize), dtype=type)


def _gwy_read_string_array(f):
    (nb_items,) = unpack("<L", f.read(4))
    return [_read_null_terminated_string(f) for i in range(nb_items)]


_gwy_array_readers = {
    "C": lambda f, **kwargs: _gwy_read_array(f, "c", **kwargs),
    "I": lambda f, **kwargs: _gwy_read_array(f, "i", **kwargs),
    "Q": lambda f, **kwargs: _gwy_read_array(f, "q", **kwargs),
    "D": lambda f, **kwargs: _gwy_read_array(f, "d", **kwargs),
    "S": lambda f, **kwargs: _gwy_read_string_array(f),
}


def _gwy_read_component(f, skip_arrays=False, size=None):
    """
    Read a single component from a GWY file.

    Parameters
    ----------
    f : stream-like
        The file stream to read from.
    skip_arrays : bool, optional
        Skip reading arrays to avoid reading image data.
        (Default: False)
    size : int, optional
        Total size of the stream in bytes, for detecting truncated files.
        (Default: determined from the stream)

    Returns
    -------
    data : dict
        Dictionary containing the decoded data.
    """
    name = _read_null_terminated_string(f)
    type = f.read(1).decode("ascii")
    return {name: _gwy_readers[type](f, skip_arrays=skip_arrays, size=size)}


def _gwy_read_object(f, skip_arrays=False, size=None):
    """
    Read a single object from a GWY file.

    Parameters
    ----------
    f : stream-like
        The file stream to read from.
    skip_arrays : bool, optional
        Skip reading arrays to avoid reading image data.
        (Default: False)
    size : int, optional
        Total size of the stream in bytes, for detecting truncated files.
        (Default: determined from the stream)

    Returns
    -------
    data : dict
        Dictionary containing the decoded data.
    """
    if size is None:
        size = stream_size(f)
    name = _read_null_terminated_string(f)
    (object_size,) = unpack("<L", f.read(4))
    start = f.tell()
    check_stream_size(f, start + object_size, size=size)
    data = {}
    while f.tell() < start + object_size:
        data.update(_gwy_read_component(f, skip_arrays=skip_arrays, size=size))
    return {name: data}


def _gwy_read_object_array(f, skip_arrays=False, size=None):
    (nb_items,) = unpack("<L", f.read(4))
    return [_gwy_read_object(f, skip_arrays=skip_arrays, size=size) for i in range(nb_items)]


_gwy_readers = {
    **_gwy_atomic_readers,
    **_gwy_array_readers,
    "o": _gwy_read_object,
    "O": _gwy_read_object_array,
}


def _gwy_unit(data_field, key):
    """
    Unit string of a `GwySIUnit` entry of a data field. A missing unit means
    a dimensionless quantity.
    """
    try:
        return data_field[key]["GwySIUnit"].get("unitstr", "")
    except (KeyError, AttributeError):
        return ""


# Gwyddion functions and tools that correspond to a step of the processing
# vocabulary, with fixed parameters; all others are reported as `other`.
# Names are those of Gwyddion's process modules (`modules/process/`) and tool
# types (`modules/tools/`).
_GWYDDION_STEPS = {
    "proc::level": (P.PLANE_FIT, {"order": 1}),
    "proc::facet_level": (P.PLANE_FIT, {"method": "facet"}),
    "proc::align_rows": (P.LINE_FIT, {}),
    "proc::polylevel": (P.POLYNOMIAL_LEVELLING, {}),
    "proc::flatten_base": (P.FLATTENING, {}),
    "proc::fix_zero": (P.OFFSET_REMOVAL, {}),
    "proc::zero_mean": (P.OFFSET_REMOVAL, {}),
    "proc::fft_filter_1d": (P.FILTER, {"type": "FFT"}),
    "proc::fft_filter_2d": (P.FILTER, {"type": "FFT"}),
    "proc::gaussian_filter": (P.FILTER, {"type": "gaussian"}),
    "proc::laplace": (P.INTERPOLATION, {}),
    "tool::GwyToolLevel3": (P.PLANE_FIT, {"order": 1, "method": "three points"}),
    "tool::GwyToolFilter": (P.FILTER, {}),
}

# An entry of a Gwyddion log: `qualifier::function(arguments)@time`
_GWYDDION_LOG_ENTRY = re.compile(r"^(?P<type>\w+)::(?P<function>[^(@]+)(?:\((?P<args>.*)\))?(?:@(?P<time>[^@]*))?$")
# Arguments are `name=value` pairs separated by ", "; strings are quoted
_GWYDDION_LOG_ARGUMENT = re.compile(r'\s*([^=,\s]+)=("(?:[^"\\]|\\.)*"|[^,]*)\s*(?:,|$)')


def _parse_gwyddion_log_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    elif value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    # NaN and infinities are not JSON-serializable
    return number if np.isfinite(number) else value


def parse_gwyddion_log(entries):
    """
    Convert the entries of a Gwyddion data processing log into processing
    steps.

    Gwyddion logs every operation on a channel in the string list
    `/<n>/data/log`, as `qualifier::function(name=value, ...)@time` (see
    `app/log.c` of Gwyddion and the "Data Process Log" section of its user
    guide). `proc::` entries are data processing functions and `tool::`
    entries operations of tools; both are reported as software steps.
    `file::` entries record the import or export of the data and are not
    processing; `builtin::` entries (duplicate, undo, redo) and entries of
    other data types (graphs, volume data) are ignored.

    Parameters
    ----------
    entries : list of str
        Log entries.

    Returns
    -------
    steps : list of dict
        Processing steps.
    """
    steps = []
    for entry in entries:
        match = _GWYDDION_LOG_ENTRY.match(entry.strip())
        if match is None or match["type"] not in ("proc", "tool"):
            continue
        function = match["function"].strip()
        qualified_name = f"{match['type']}::{function}"
        name, parameters = _GWYDDION_STEPS.get(qualified_name, (P.OTHER, {}))
        parameters = {"operation": function, **parameters}
        if match["args"]:
            for key, value in _GWYDDION_LOG_ARGUMENT.findall(match["args"]):
                parameters.setdefault(key, _parse_gwyddion_log_value(value))
        steps.append(
            P.step(
                name, P.APPLIED_BY_SOFTWARE, software="Gwyddion", parameters=parameters
            )
        )
    return steps


def _processing_from_log(log):
    """Processing information from the log of a channel, if there is one."""
    try:
        entries = log["GwyStringList"]["strings"]
    except (KeyError, TypeError):
        return None
    # Without processing entries, the log does not show what happened to the
    # data before it was imported into Gwyddion
    return P.processing(parse_gwyddion_log(entries))


def _sanitize_size(size):
    """Gwyddion accepts negative sizes and replaces vanishing ones with 1."""
    return abs(size) if size != 0 else 1.0


def _instrument_from_meta(meta):
    """
    Extract instrument information from Gwyddion's per-channel metadata.

    Gwyddion's file modules copy header fields into the metadata. Its
    MetroPro module stores the 16-bit `sys_serial` (as a signed number) as
    "Instrument serial number" and the full 32-bit `sys_serial2` as
    "Instrument serial number 2".

    Parameters
    ----------
    meta : dict or None
        Entry `/<index>/meta` of the Gwyddion container.

    Returns
    -------
    instrument : dict or None
        Instrument information, or None if the metadata carries none.
    """
    if not isinstance(meta, dict):
        return None
    meta = meta.get("GwyContainer", meta)
    serial = meta.get("Instrument serial number 2")
    if serial in (None, "0"):
        serial = meta.get("Instrument serial number")
        try:
            # Undo the sign of the 16-bit field
            serial = str(int(serial) & 0xFFFF)
        except (TypeError, ValueError):
            pass
    if serial is None:
        return None
    return {"serial": serial}


class GWYReader(ReaderBase):
    _format = "gwy"
    _mime_types = ["application/x-gwyddion-spm"]
    _file_extensions = ["gwy"]

    _name = "Gwyddion"
    _description = """
Native file format of the open-source SPM visualization and analysis
software [Gwyddion](http://gwyddion.net/).
"""

    _MAGIC = b"GWYP"

    @classmethod
    def can_read(cls, buffer: bytes) -> MagicMatch:
        if len(buffer) < len(cls._MAGIC):
            return MagicMatch.MAYBE  # Buffer too short to determine
        if buffer.startswith(cls._MAGIC):
            return MagicMatch.YES
        return MagicMatch.NO

    # Reads in the positions of all the data and metadata
    def __init__(self, file_path):
        self.file_path = file_path
        with OpenFromAny(file_path, "rb") as f:
            # Detect file magic
            magic = f.read(4)
            if magic != self._MAGIC:
                raise FileFormatMismatch(
                    "File magic does not match. This is not Gwyddion file."
                )

            # Read native metadata dictionary; the size of the stream is
            # determined once here (it is expensive for compressed streams)
            gwy = _gwy_read_object(f, skip_arrays=True, size=stream_size(f))
            self._metadata = gwy["GwyContainer"]

            # Construct channels
            self._channels = {}
            self._masks = {}
            self._indices = []
            for key, value in self._metadata.items():
                if key.endswith("/data"):
                    match = re.match(r"\/([0-9]+)\/data", key)
                    if match is None:
                        # Not a channel key (e.g. '/sps/data' or similar)
                        continue
                    index = int(match[1])
                    data = value["GwyDataField"]

                    # It's not height data if 'si_unit_z' is missing.
                    if "si_unit_z" in data:
                        # Get number of grid points
                        nb_grid_pts = [data["xres"]]
                        if "yres" in data:
                            nb_grid_pts += [data["yres"]]

                        # Get physical sizes; like Gwyddion, we accept
                        # negative sizes (and replace vanishing ones)
                        physical_sizes = [_sanitize_size(data["xreal"])]
                        if "yreal" in data:
                            physical_sizes += [_sanitize_size(data["yreal"])]

                        assert len(nb_grid_pts) == len(physical_sizes)

                        xyunit = _gwy_unit(data, "si_unit_xy")
                        zunit = _gwy_unit(data, "si_unit_z")

                        if is_length_unit(zunit) and is_length_unit(xyunit):
                            # This is height data!
                            self._indices += [index]
                            self._channels[index] = ChannelInfo(
                                self,
                                len(self._channels),
                                # The title is optional
                                name=self._metadata.get(f"/{index}/data/title"),
                                dim=len(nb_grid_pts),
                                nb_grid_pts=tuple(nb_grid_pts),
                                physical_sizes=tuple(physical_sizes),
                                unit=xyunit,
                                height_scale_factor=get_unit_conversion_factor(
                                    zunit, xyunit
                                ),
                                periodic=False,
                                uniform=True,
                                info={
                                    "instrument": _instrument_from_meta(
                                        self._metadata.get(f"/{index}/meta")
                                    ),
                                    "processing": _processing_from_log(
                                        self._metadata.get(f"/{index}/data/log")
                                    ),
                                    "raw_metadata": {
                                        key: value
                                        for key, value in self._metadata.items()
                                        if key.startswith(f"/{index}/")
                                    },
                                },
                                tags={"data": data["data"], "index": index},
                            )
                elif key.endswith("/mask"):
                    match = re.match(r"\/([0-9]+)\/mask", key)
                    if match is None:
                        continue
                    index = int(match[1])
                    data = value["GwyDataField"]
                    self._masks[index] = data["data"]

    @property
    def channels(self):
        return [self._channels[i] for i in self._indices]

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
        if subdomain_locations is not None or nb_subdomain_grid_pts is not None:
            raise RuntimeError("This reader does not support MPI parallelization.")

        if channel_index is None:
            channel_index = self._default_channel_index

        if physical_sizes is not None:
            raise MetadataAlreadyFixedByFile("physical_sizes")

        if height_scale_factor is not None:
            raise MetadataAlreadyFixedByFile("height_scale_factor")

        if unit is not None:
            raise MetadataAlreadyFixedByFile("unit")

        gwy_index = self._indices[channel_index]
        channel = self._channels[gwy_index]
        with OpenFromAny(self.file_path, "rb") as f:
            nx, ny = channel.nb_grid_pts
            size = stream_size(f)
            f.seek(channel.tags["data"]["offset"])
            height_data = (
                _gwy_read_array(f, channel.tags["data"]["type"], size=size).reshape((ny, nx)).T
            )
            if gwy_index in self._masks:
                f.seek(self._masks[gwy_index]["offset"])
                mask_data = (
                    _gwy_read_array(f, self._masks[gwy_index]["type"], size=size)
                    .reshape((ny, nx))
                    .T
                )
                height_data = np.ma.masked_array(height_data, mask=mask_data > 0.5)

        _info = channel.info.copy()
        _info.update(info)

        topo = Topography(
            height_data,
            channel.physical_sizes,
            unit=channel.unit,
            periodic=False if periodic is None else periodic,
            info=_info,
        )
        return topo.scale(channel.height_scale_factor)


# =============================================================================
# GWY Writer
# =============================================================================

def _write_null_terminated_string(f, s):
    """Write a null-terminated UTF-8 string."""
    f.write(s.encode("utf-8") + b"\x00")


def _gwy_write_atomic(f, value, atomic_type):
    """Write an atomic value."""
    f.write(pack("<" + atomic_type, value))


def _gwy_write_component(f, name, type_char, value):
    """Write a single component (name + type + value)."""
    _write_null_terminated_string(f, name)
    f.write(type_char.encode("ascii"))

    if type_char == "b":  # boolean
        _gwy_write_atomic(f, 1 if value else 0, "b")
    elif type_char == "c":  # char
        _gwy_write_atomic(f, value, "c")
    elif type_char == "i":  # int32
        _gwy_write_atomic(f, value, "i")
    elif type_char == "q":  # int64
        _gwy_write_atomic(f, value, "q")
    elif type_char == "d":  # double
        _gwy_write_atomic(f, value, "d")
    elif type_char == "s":  # string
        _write_null_terminated_string(f, value)
    elif type_char == "S":  # string array
        f.write(pack("<L", len(value)))
        for item in value:
            _write_null_terminated_string(f, item)
    elif type_char == "D":  # double array
        arr = np.asarray(value, dtype="<f8")
        f.write(pack("<L", arr.size))
        f.write(arr.tobytes())
    elif type_char == "o":  # object
        # value should be a tuple (object_name, object_data_dict)
        obj_name, obj_data = value
        _gwy_write_object(f, obj_name, obj_data)
    else:
        raise ValueError(f"Unknown type character: {type_char}")


def _gwy_write_object(f, name, data):
    """Write an object (name + size + components)."""
    _write_null_terminated_string(f, name)

    # Write object data to a buffer first to get the size
    buf = io.BytesIO()
    for comp_name, (type_char, value) in data.items():
        _gwy_write_component(buf, comp_name, type_char, value)

    # Write size and data
    obj_data = buf.getvalue()
    f.write(pack("<L", len(obj_data)))
    f.write(obj_data)


def write_gwy(
    self,
    fobj,
    name="Topography",
):
    """
    Write topography to a Gwyddion (GWY) file.

    GWY is the native file format of the open-source SPM visualization
    and analysis software Gwyddion.

    Parameters
    ----------
    self : :obj:`Topography`
        The topography to write.
    fobj : str or file-like object
        File path or file-like object to write to.
    name : str, optional
        Name/title for the channel. (Default: 'Topography')
    """
    if self.dim != 2:
        raise ValueError("GWY format only supports 2D topographies.")

    if self.communicator is not None and self.communicator.size > 1:
        raise RuntimeError("GWY writer does not support MPI parallelization.")

    nx, ny = self.nb_grid_pts

    # GWY stores values in SI base units; Gwyddion ignores any prefix of the
    # unit string (i.e. 'µm' would be read as 'm'). Convert to meters.
    unit = self.unit if self.unit is not None else "m"
    fac = get_unit_conversion_factor(mangle_length_unit_utf8(unit), "m")
    unit_str = "m"
    sx, sy = (fac * s for s in self.physical_sizes)

    # Get height data
    heights = fac * self.heights()
    has_mask = False
    if np.ma.isMaskedArray(heights):
        mask = np.ma.getmask(heights)
        if mask is not np.ma.nomask and np.any(mask):
            has_mask = True
            mask_data = mask.astype(np.float64)
        heights = np.ma.filled(heights, 0.0)

    # Heights stored in column-major order (transposed)
    heights_data = heights.T.astype("<f8").flatten()

    # Build GwySIUnit objects
    si_unit_xy = {
        "unitstr": ("s", unit_str),
    }

    si_unit_z = {
        "unitstr": ("s", unit_str),
    }

    # Build GwyDataField object
    data_field = {
        "xres": ("i", nx),
        "yres": ("i", ny),
        "xreal": ("d", float(sx)),
        "yreal": ("d", float(sy)),
        "xoff": ("d", 0.0),
        "yoff": ("d", 0.0),
        "si_unit_xy": ("o", ("GwySIUnit", si_unit_xy)),
        "si_unit_z": ("o", ("GwySIUnit", si_unit_z)),
        "data": ("D", heights_data),
    }

    # Build GwyContainer
    container = {
        "/0/data/title": ("s", name),
        "/0/data": ("o", ("GwyDataField", data_field)),
    }

    # Add mask if present
    if has_mask:
        mask_field = {
            "xres": ("i", nx),
            "yres": ("i", ny),
            "xreal": ("d", float(sx)),
            "yreal": ("d", float(sy)),
            "xoff": ("d", 0.0),
            "yoff": ("d", 0.0),
            "si_unit_xy": ("o", ("GwySIUnit", si_unit_xy)),
            "si_unit_z": ("o", ("GwySIUnit", {"unitstr": ("s", "")})),
            "data": ("D", mask_data.T.astype("<f8").flatten()),
        }
        container["/0/mask"] = ("o", ("GwyDataField", mask_field))

    # Write file
    def write_to_stream(f):
        # Write magic
        f.write(b"GWYP")
        # Write container object
        _gwy_write_object(f, "GwyContainer", container)

    if isinstance(fobj, str):
        with open(fobj, "wb") as f:
            write_to_stream(f)
    else:
        write_to_stream(fobj)


UniformTopographyInterface.register_function("to_gwy", write_gwy)
