#
# Copyright 2023-2026 Lars Pastewka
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
# https://sourceforge.net/p/gwyddion/code/HEAD/tree/trunk/gwyddion/modules/file/wsxmfile.c
#

from ..Exceptions import CorruptFile, FileFormatMismatch
from . import processing as P
from .binary import BinaryArray, TextHeader, TextLine
from .expr import C, Cond, DictExpr, F, Lit, Tup, V
from .Reader import Check, CompoundLayout, DeclarativeReaderBase

_MAGIC = "WSxM file copyright"

# Binary data types
_DTYPES = {
    "short": "<i2",
    "integer": "<i2",
    "float": "<f4",
    "double": "<f8",
}

# Floating-point data is stored in the unit of the z amplitude (as in
# Gwyddion's wsxmfile.c); integer data is normalized.
_is_float_data = C.header["General Info"]["Image Data Type"].isin(
    "float", "double"
)

# The height scale of integer data is defined in terms of the z amplitude.
# For this we need to know the actual data range. The data range is stored in the
# metadata, but only up to fixed precision. This may lead to imprecise
# data conversion, but we should not open and scan through the whole file
# here. A perfectly flat scan has zero data range; any scale factor
# reproduces it.
_data_range = F.float(C.header.Miscellaneous.Maximum) - F.float(
    C.header.Miscellaneous.Minimum
)
_z_amplitude = F.float(
    F.split(C.header["General Info"]["Z Amplitude"], " ")[0]
)
_z_unit = F.mangle_length_unit(
    F.split(C.header["General Info"]["Z Amplitude"], " ")[-1]
)


_acquisition_time = F.get(C.header["General Info"], "Acquisition time", None)

# Serial number of the Nanotec Dulcinea controller, if the file has one
_controller_serial = F.get(
    F.get(C.header, "Miscellaneous", {}), "Dulcinea serial number", None
)


# Processes applied to the image in WSxM after the measurement, as listed by
# WSxM in the header (e.g. "Flatten Plus"). The separator between several
# processes is not documented, so the entry is reported as a single step
# that carries the text; only the flatten processes are named. A field
# without a value reports the entry with an undetermined history.
_image_processes_field = F.get(
    F.get(C.header, "General Info", {}), "Image processes", None
)
_image_processes = F.strip(
    F.get(F.get(C.header, "General Info", {}), "Image processes", "")
)
_processing = P.processing_expr(
    [
        (
            _image_processes != "",
            DictExpr(
                {
                    "name": Cond(
                        _image_processes.isin("Flatten", "Flatten Plus"),
                        P.FLATTENING,
                        P.OTHER,
                    ),
                    "applied_by": P.APPLIED_BY_SOFTWARE,
                    "software": "WSxM",
                    "parameters": DictExpr({"operation": _image_processes}),
                }
            ),
        ),
    ],
    present=_image_processes_field != None,  # noqa: E711
)


def _lateral_size(amplitude):
    """Physical size along one direction, converted to the height unit."""
    return (
        F.float(F.split(amplitude, " ")[0])
        * F.unit_conversion_factor(F.split(amplitude, " ")[-1], _z_unit)
    )


class WSXMReader(DeclarativeReaderBase):
    _format = "wsxm"
    _mime_types = ["application/x-wsxm-spm"]
    _file_extensions = ["cur", "stp", "tom", "top"]

    _name = "WSxM"
    _description = """
Data files of WSxM, a standalone software package for scanning probe
microscopy available at http://www.wsxm.eu/.
"""

    _magic = [(0, _MAGIC.encode("ascii"))]

    _file_layout = CompoundLayout(
        [
            TextLine("copyright_line"),
            Check(
                C.copyright_line[: len(_MAGIC)] == _MAGIC,
                FileFormatMismatch,
                "This is not a WSxM file, because the first line does not "
                f"start with '{_MAGIC}'.",
            ),
            TextLine("filetype_line"),
            Check(
                C.filetype_line == "SxM Image file",
                FileFormatMismatch,
                "This is not a WSxM file, because the second line does not "
                "equal 'SxM Image file'.",
            ),
            TextLine("header_size_line"),
            Check(
                C.header_size_line[:18] == "Image header size:",
                CorruptFile,
                "This WSxM file appears corrupted, because the third line "
                "does not start with 'Image header size:'.",
            ),
            TextHeader(
                name="header",
                separator=":",
                sections="ini",
                terminator="[Header end]",
                strict=True,
            ),
            BinaryArray(
                "data",
                Tup(
                    F.int(C.header["General Info"]["Number of rows"]),
                    F.int(C.header["General Info"]["Number of columns"]),
                ),
                F.dtype(Lit(_DTYPES)[C.header["General Info"]["Image Data Type"]]),
                # Transpose to (nx, ny) order. The image is stored rotated
                # by 180 degrees; rotate such that the orientation matches
                # Gwyddion's (wsxmfile.c) when plotted with
                # imshow(t.heights().T)
                conversion_fun=F.flip(F.flip(F.transpose(V), 0), 1),
            ),
        ]
    )

    _channel_bindings = [
        {
            "name": "Default",
            "dim": 2,
            "nb_grid_pts": Tup(
                F.int(C.header["General Info"]["Number of columns"]),
                F.int(C.header["General Info"]["Number of rows"]),
            ),
            "physical_sizes": Tup(
                _lateral_size(C.header.Control["X Amplitude"]),
                # A missing y amplitude means a square scan
                _lateral_size(
                    F.get(
                        C.header.Control,
                        "Y Amplitude",
                        C.header.Control["X Amplitude"],
                    )
                ),
            ),
            "height_scale_factor": Cond(
                _is_float_data,
                1,
                Cond(_data_range > 0, _z_amplitude / _data_range, 1),
            ),
            "uniform": True,
            "unit": _z_unit,
            "info": {
                # The acquisition time is optional
                "acquisition_time": Cond(
                    _acquisition_time != None,  # noqa: E711
                    F.parse_datetime(_acquisition_time),
                    None,
                ),
                "instrument": Cond(
                    _controller_serial != None,  # noqa: E711
                    DictExpr({"serial": _controller_serial}),
                    None,
                ),
                "processing": _processing,
                "raw_metadata": C.header,
            },
            "data": C.data,
        }
    ]
