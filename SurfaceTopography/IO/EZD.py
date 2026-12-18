#
# Copyright 2023 Lars Pastewka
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
# https://sourceforge.net/p/gwyddion/code/HEAD/tree/trunk/gwyddion/modules/file/ezdfile.c
#

import datetime
import re
from collections import defaultdict

import numpy as np

from ..Exceptions import FileFormatMismatch, MetadataAlreadyFixedByFile
from ..Support.UnitConversion import get_unit_conversion_factor, is_length_unit
from ..UniformLineScanAndTopography import Topography
from .common import OpenFromAny, check_stream_size
from .Reader import ChannelInfo, ReaderBase

###


class EZDReader(ReaderBase):
    _format = "ezd"
    _mime_types = ["application/x-nanosurf-spm"]
    _file_extensions = ["ezd", "nid"]

    _name = "Nanosurf easyScan"
    _description = """
EZD/NID data files of Nanosurf scanning probe microscopes, e.g. the easyScan
series: an INI-style text header describing the channels, followed by binary
data blocks.
"""

    _MAGIC = "[DataSet]\r\n"
    _DATA_MAGIC = b"#!"

    def __init__(self, file_path):
        """
        Load NanoSurf easyScan data files.

        Arguments
        ---------
        file_path : filename or file object
             File or data stream to open.
        """
        self._file_path = file_path

        # The start of the file is textual with metadata; we need to parse it
        with OpenFromAny(self._file_path, "rb") as fobj:
            metadata = {}
            line = fobj.readline()
            if line != self._MAGIC.encode("latin-1"):
                raise FileFormatMismatch("This is not a NanoSurf easyScan data file")

            section_name = "DataSet"
            section_metadata = {}
            p = fobj.read(2)
            while p and not p[: len(self._DATA_MAGIC)] == self._DATA_MAGIC:
                line = (p + fobj.readline()).decode("latin-1").strip()
                if len(line) > 0:
                    if line.startswith("[") and line.endswith("]"):
                        # This starts a new section
                        metadata[section_name] = section_metadata
                        # Store new section header
                        section_name = line[1:-1]
                        section_metadata = {}
                    else:
                        key, value = line.split("=", 1)
                        section_metadata[key] = value

                # Store file position where binary data blocks start
                self._start_of_data = fobj.tell() + 2

                p = fobj.read(2)
            metadata[section_name] = section_metadata

        # Acquisition time
        acquisition_time = (
            datetime.datetime.combine(
                datetime.datetime.strptime(
                    metadata["DataSet-Info"]["Date"], r"%d-%m-%Y"
                ).date(),
                datetime.datetime.strptime(
                    metadata["DataSet-Info"]["Time"], r"%H:%M:%S"
                ).time(),
            )
        )

        # Instrument information. The controller and the scan head have
        # separate serial numbers; the latter is in the calibration section.
        dataset_info = metadata.get("DataSet-Info", {})
        scan_head_calibration = metadata.get("DataSet\\Calibration\\Scanhead", {})
        instrument = {"vendor": "Nanosurf"}
        if "Head type" in dataset_info:
            instrument["name"] = dataset_info["Head type"]
        if "Controller S/N" in dataset_info:
            instrument["serial"] = dataset_info["Controller S/N"]
        if "SerialNo" in scan_head_calibration:
            instrument["scanner_serial"] = scan_head_calibration["SerialNo"]

        # Turn metadata in channel information
        self._channels = []
        global_metadata = metadata["DataSet"]
        nb_groups = int(global_metadata["GroupCount"])
        channel_index = 0

        # Offset of data block
        offset = 0

        # The channels the header describes, per group: entries missing from
        # the header are skipped below, and a count far beyond them would
        # loop for nothing
        described = defaultdict(set)
        for key in global_metadata:
            match = re.fullmatch(r"Gr([0-9]+)-Ch([0-9]+)", key)
            if match:
                described[int(match[1])].add(int(match[2]))

        # Loop over all groups and all channels
        for i in range(nb_groups):
            nb_datasets = int(global_metadata[f"Gr{i}-Count"])
            for j in sorted(described[i]):
                if j >= nb_datasets:
                    break
                # Entries may be missing
                try:
                    section_name = global_metadata[f"Gr{i}-Ch{j}"]
                    dataset_metadata = metadata[section_name]
                except KeyError:
                    dataset_metadata = None

                # Missing entry? Continue with next one
                if dataset_metadata is None:
                    continue

                if dataset_metadata["SaveMode"] != "Binary":
                    raise NotImplementedError(
                        "Cannot handle data set with 'SaveMode' other than 'Binary'."
                    )

                # Compute size of data block
                nb_grid_pts = (
                    int(dataset_metadata["Points"]),
                    int(dataset_metadata["Lines"]),
                )
                byte_order = "<" if dataset_metadata["SaveOrder"] == "Intel" else ">"
                data_type = "i" if dataset_metadata["SaveSign"] == "Signed" else "u"
                nb_bytes = int(dataset_metadata["SaveBits"]) // 8
                dtype = np.dtype(f"{byte_order}{data_type}{nb_bytes}")

                if is_length_unit(dataset_metadata["Dim2Unit"]):
                    name = (
                        f"{dataset_metadata['Frame']} ({dataset_metadata['Dim2Name']})"
                    )
                    # The lateral sizes are reported in the unit of the
                    # heights
                    unit = dataset_metadata["Dim2Unit"]
                    physical_sizes = (
                        float(dataset_metadata["Dim0Range"])
                        * get_unit_conversion_factor(
                            dataset_metadata.get("Dim0Unit", unit), unit
                        ),
                        float(dataset_metadata["Dim1Range"])
                        * get_unit_conversion_factor(
                            dataset_metadata.get("Dim1Unit", unit), unit
                        ),
                    )
                    # The data covers the value range [Dim2Min, Dim2Min +
                    # Dim2Range]: signed raw values are shifted by half of
                    # the range of the data type (as in Gwyddion's
                    # ezdfile.c)
                    height_scale_factor = float(dataset_metadata["Dim2Range"]) / 2 ** (
                        8 * nb_bytes
                    )
                    height_offset = float(dataset_metadata.get("Dim2Min", 0))
                    if data_type == "i":
                        height_offset += float(dataset_metadata["Dim2Range"]) / 2
                    self._channels += [
                        ChannelInfo(
                            self,
                            channel_index,  # channel index
                            name=name,
                            dim=2,
                            nb_grid_pts=nb_grid_pts,
                            physical_sizes=physical_sizes,
                            uniform=True,
                            unit=unit,
                            height_scale_factor=height_scale_factor,
                            info={
                                "acquisition_time": acquisition_time,
                                "instrument": dict(instrument),
                                "raw_metadata": dataset_metadata,
                            },
                            tags={
                                "dtype": dtype,
                                "offset": offset,
                                "height_offset": height_offset,
                            },
                        )
                    ]
                    channel_index += 1

                offset += np.prod(nb_grid_pts) * dtype.itemsize
        self._metadata = metadata

    @property
    def channels(self):
        return self._channels

    def topography(
        self,
        channel_index=None,
        physical_sizes=None,
        height_scale_factor=None,
        unit=None,
        info={},
        periodic=False,
        subdomain_locations=None,
        nb_subdomain_grid_pts=None,
    ):

        if channel_index is None:
            channel_index = self._default_channel_index

        if subdomain_locations is not None or nb_subdomain_grid_pts is not None:
            raise RuntimeError("This reader does not support MPI parallelization.")

        if unit is not None:
            raise MetadataAlreadyFixedByFile("unit")

        channel = self._channels[channel_index]
        with OpenFromAny(self._file_path, "rb") as fobj:
            sx, sy = self._check_physical_sizes(physical_sizes, channel.physical_sizes)

            nx, ny = channel.nb_grid_pts

            offset = channel.tags["offset"]
            dtype = channel.tags["dtype"]

            # The header describes the position of the data of each channel
            check_stream_size(fobj, self._start_of_data + offset + nx * ny * dtype.itemsize)
            fobj.seek(self._start_of_data + offset)
            rawdata = fobj.read(nx * ny * dtype.itemsize)
            # The data is stored line by line, i.e. the buffer has C-order
            # shape (ny, nx). Transposing yields the (nx, ny) array with the
            # x index first that `Topography` expects.
            unscaleddata = (
                np.frombuffer(rawdata, count=nx * ny, dtype=dtype)
                .reshape(ny, nx)
                .T
            )

        # Apply the offset of the heights (in units of the height scale
        # factor, which is applied below)
        if channel.tags["height_offset"] != 0 and channel.height_scale_factor != 0:
            unscaleddata = (
                unscaleddata
                + channel.tags["height_offset"] / channel.height_scale_factor
            )

        # internal information from file
        _info = channel.info.copy()
        _info.update(info)

        # it is not allowed to provide extra `physical_sizes` here:
        if physical_sizes is not None:
            raise MetadataAlreadyFixedByFile("physical_sizes")

        # the orientation of the heights is modified in order to match
        # the image of gwyddion when plotted with imshow(t.heights().T)
        # or pcolormesh(t.heights().T) for origin in lower left and
        # with inverted y axis (cartesian coordinate system)

        topography = Topography(
            np.fliplr(unscaleddata),
            physical_sizes=(sx, sy),
            unit=channel.unit,
            info=_info,
            periodic=periodic,
        )
        if height_scale_factor is None:
            height_scale_factor = channel.height_scale_factor
        elif channel.height_scale_factor is not None:
            raise MetadataAlreadyFixedByFile("height_scale_factor")
        if height_scale_factor is not None:
            topography = topography.scale(height_scale_factor)

        return topography

    channels.__doc__ = ReaderBase.channels.__doc__
    topography.__doc__ = ReaderBase.topography.__doc__
