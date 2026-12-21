#
# Copyright 2022-2024 Lars Pastewka
#           2022-2023 Johannes Hörmann
#           2023 Antoine Sanner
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

import logging
import re
import zipfile

import dateutil.parser
import numpy as np

from ..Exceptions import FileFormatMismatch, ForbiddenXMLFeature, MetadataAlreadyFixedByFile
from ..NonuniformLineScan import NonuniformLineScan
from ..Support.UnitConversion import get_unit_conversion_factor
from ..UniformLineScanAndTopography import UniformLineScan
from . import processing as P
from .common import refuse_dtd
from .limits import check_zip_contents
from .Reader import ChannelInfo, MagicMatch, ReaderBase

R_metric_regex = re.compile(
    r"(?P<key>[^\s]+)\s+(?P<value>[+-]?(?:[0-9]*[.])?[0-9]+)\s+(?P<unit>[^\s]*)"
)
cut_off_regex = re.compile(r"(?P<value>[+-]?(?:[0-9]*[.])?[0-9]+)\s*(?P<unit>[^\s]+)")

_log = logging.getLogger(__file__)

# Parts every xlsx workbook has
_WORKBOOK_PARTS = ("[Content_Types].xml", "xl/workbook.xml")


def _check_is_workbook(fobj):
    """Raise `FileFormatMismatch` if the ZIP archive `fobj` lacks the parts of
    an xlsx workbook. Reads only the archive's directory; a file object is
    left at the position it had."""
    position = fobj.tell() if hasattr(fobj, "read") else None
    try:
        with zipfile.ZipFile(fobj) as archive:
            names = set(archive.namelist())
    finally:
        if position is not None:
            fobj.seek(position)
    missing = [part for part in _WORKBOOK_PARTS if part not in names]
    if missing:
        raise FileFormatMismatch(
            f"Not an xlsx workbook: the archive has no {', '.join(missing)}."
        )


def _refuse_dtds(fobj):
    """Raise `ForbiddenXMLFeature` if a part of the xlsx workbook `fobj` has
    a document type declaration. Reads each part only up to its root
    element; a file object is left at the position it had."""
    position = fobj.tell() if hasattr(fobj, "read") else None
    try:
        with zipfile.ZipFile(fobj) as archive:
            for info in archive.infolist():
                with archive.open(info) as part:
                    refuse_dtd(part)
    finally:
        if position is not None:
            fobj.seek(position)


class MitutoyoReader(ReaderBase):
    """
    Mitutoyo SurfTest surface roughness testers produce specifically formatted
    Excel spreadsheets.
    """

    _format = "mitutoyo"
    _mime_types = ["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"]
    _file_extensions = ["xlsx"]

    _name = "Mitutoyo SurfTest"
    _description = """
Excel spreadsheets (xlsx) exported by Mitutoyo SurfTest surface roughness
testers. The file contains a line scan and standard roughness metrics; the
latter are reported as metadata.
    """

    @classmethod
    def can_read(cls, buffer: bytes) -> MagicMatch:
        # An .xlsx workbook is a ZIP archive: rule out anything else from its first
        # bytes, so that format detection does not open (and import openpyxl
        # for) files of other formats
        if len(buffer) < 4:
            return MagicMatch.MAYBE
        if buffer[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
            return MagicMatch.MAYBE
        return MagicMatch.NO

    def __init__(self, fobj):
        """
        Open Excel spreadsheet produced by Mitutoyo SurfTest surface roughness
        testers.

        The reader expects a line scan by positions and heights in columns
        5 and 6 (E, F) and tries to extract standard roughness metrics from
        column 1 (A) on the sheet 'DATA'. The reader expects the
        acquisition date in column 5 (E) row 2 on sheet 'Certificate'.

        Parameters
        ----------
        fobj : filename or file object
             File to read.
        """

        import openpyxl
        from defusedxml import DefusedXmlException

        # openpyxl refuses XML entities only when it parses with defusedxml,
        # which OPENPYXL_DEFUSEDXML=False switches off
        if not openpyxl.DEFUSEDXML:
            raise RuntimeError(
                "openpyxl parses without defusedxml (OPENPYXL_DEFUSEDXML is "
                "set to False); Excel files are not read without it."
            )

        if callable(fobj):
            fobj = fobj()
        # Format detection tries this reader on every ZIP archive: tell other
        # formats apart by the archive's directory, without reading members
        _check_is_workbook(fobj)
        # openpyxl opens the workbook with its own zipfile.ZipFile and reads
        # whole members: hold it to the decompression limits first
        check_zip_contents(fobj)
        # defusedxml refuses entities, but not other DTDs (attribute defaults
        # can still multiply a document): refuse them in every part
        _refuse_dtds(fobj)
        try:
            wb = openpyxl.load_workbook(fobj)
            _data = wb["DATA"]
            _metadata = wb["Certificate"]
            # How should a reader properly fulfill test_no_resource_warning_on_failure?
        except openpyxl.utils.exceptions.InvalidFileException as exc:
            # reraise openpyxl exceptions as IOError
            raise IOError(exc)
        except Exception as exc:
            # openpyxl wraps defusedxml's refusal in errors of its own
            cause = exc
            while cause is not None:
                if isinstance(cause, DefusedXmlException):
                    raise ForbiddenXMLFeature(
                        f"XML in the file declares entities, which the readers "
                        f"refuse ({cause})."
                    ) from exc
                cause = cause.__cause__ or cause.__context__
            raise
        else:
            _x_cells, _h_cells = _data["E:F"]
            _x = np.array([cell.value for cell in _x_cells if cell.value is not None])
            # We store the profile (and metadata) in the object since there
            # can only be a single data channel.
            self._h = np.array(
                [cell.value for cell in _h_cells if cell.value is not None]
            )

            # check if positions are distributed uniformly
            _diff = np.diff(_x)
            if len(_diff) == 0 or np.all(np.isclose(_diff, _diff[0])):
                self._uniform = True
            else:
                self._uniform = False
                # Height values are assigned to the "end" of each "pixel" in
                # the xlsx format, starting at non-zero x. Uniform line scans
                # always start at x0 = 0; to conform with this convention, the
                # first grid point's absolute position is subtracted (rather
                # than shifting positions to pixel centers).
                _x -= _x[0]

            # try extracting simple roughness metrics from first column

            _roughness_metrics_cells = _data["A"]
            _roughness_metrics_list = []
            for cell in _roughness_metrics_cells:
                # iterate until first empty row
                if cell.value is None:
                    break

                R_metric_regex_match = R_metric_regex.match(cell.value)
                if R_metric_regex_match is not None:
                    _roughness_metrics_record = {
                        key: float(value) if key == "value" else value
                        for key, value in R_metric_regex_match.groupdict().items()
                    }

                    _roughness_metrics_list.append(_roughness_metrics_record)
                else:
                    _log.warning(
                        "%s does not conform with MitutoyoReader scalar roughness metrics regex",
                        cell.value,
                    )

            # get creation date
            _date_string = _metadata["E2"].value

            # remove all whitespace from date string
            _date_string = re.sub(r"\s+", "", _date_string, flags=re.UNICODE)

            # try to infer x unit from cut off
            _cut_off_string = _metadata["E48"].value
            _cut_off_dict = cut_off_regex.match(_cut_off_string).groupdict()
            _x_unit = _cut_off_dict["unit"]

            # try to infer heights unit from roughness metrics; fall back to
            # the lateral unit if no roughness metrics are present in the
            # spreadsheet
            if len(_roughness_metrics_list) > 0:
                _h_unit = _roughness_metrics_list[0]["unit"]
            else:
                _h_unit = _x_unit

            # convert x unit to h unit
            self._x = _x * get_unit_conversion_factor(_x_unit, _h_unit)
            self._unit = _h_unit

            # with n data points spaced by distance dx,
            #   internal format of positions in uniform line scan is [0, dx, 2*dx, ... (n-1)*dx]
            #   Mitutoyo format of positions is [dx, 2*dx, ..., n*dx]
            # _physical_sizes must capture n*dx to result in valid zero-initiated uniform distribution
            self._physical_sizes = np.max(self._x)

            self._info = {
                # Note: `dateutil` parses month names independent of the
                # current locale (datetime.strptime with '%b' fails on
                # non-English locales for the same file)
                "acquisition_time": dateutil.parser.parse(_date_string, dayfirst=True),
                "instrument": {"vendor": "Mitutoyo"},
                # The exported profile is filtered by the instrument with the
                # cutoff wavelength stated in the file
                "processing": P.processing(
                    [
                        P.step(
                            P.FILTER,
                            P.APPLIED_BY_INSTRUMENT,
                            parameters={
                                "cutoff": {
                                    "value": float(_cut_off_dict["value"]),
                                    "unit": _cut_off_dict["unit"],
                                }
                            },
                        )
                    ]
                ),
                "raw_metadata": {
                    "roughness_metrics": _roughness_metrics_list,
                    "cut_off": _cut_off_dict,
                },
            }
            self._channels = [
                ChannelInfo(
                    self,
                    0,  # channel index
                    # Since the is only a single channel and the file has no channel information,
                    # the name is 'Default'
                    name="Default",
                    dim=1,
                    uniform=self._uniform,
                    nb_grid_pts=len(self._h),
                    unit=self._unit,
                    physical_sizes=self._physical_sizes,
                    info=self._info,
                )
            ]
            wb.close()

    # Return list of channels (here only a single one)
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
        periodic=None,
        subdomain_locations=None,
        nb_subdomain_grid_pts=None,
    ):

        # Check if only a subdomain should be loaded
        if subdomain_locations is not None or nb_subdomain_grid_pts is not None:
            raise RuntimeError("This reader does not support MPI parallelization.")

        # Check that channel_index is valid
        if channel_index is not None and channel_index != 0:
            raise ValueError("`channel_index` must be None or 0.")

        # If no channel index is given, we use the default index
        if channel_index is None:
            channel_index = self._default_channel_index

        # Units are specified in the XLSX file and cannot be overridden
        if unit is not None:
            if self._unit is not None:
                raise MetadataAlreadyFixedByFile("unit")
        else:
            unit = self._unit
        # Augment info dictionary with user-specified data
        _info = self._info.copy()
        _info.update(info)

        # Get channel information (there is only one)
        channel = self._channels[channel_index]

        # Make sure `physical_sizes` is present, either fixed by the file
        # or given by the user. Also make sure that if the user specifies it,
        # it cannot be set in the file. (We cannot override metadata from
        # files.)
        physical_sizes = self._check_physical_sizes(
            physical_sizes, channel.physical_sizes
        )

        # may a reader return either NonuniformLineScan or UniformLineScan?
        if self._uniform:
            # Return a uniform line scan if data is equally spaced
            topography = UniformLineScan(
                self._h,
                physical_sizes,
                periodic=False if periodic is None else periodic,
                unit=unit,
                info=_info,
            )
        else:
            if periodic is not None and periodic:
                raise ValueError(
                    "Mitutoyo reader found nonuniform data, and the user specified that it is periodic. "
                    "Nonuniform line scans cannot be periodic."
                )

            # Return a nonuniform line scan otherwise
            topography = NonuniformLineScan(self._x, self._h, unit=unit, info=_info)

        # Check if there is a user-specified height scale factor
        if height_scale_factor is not None:
            topography = topography.scale(height_scale_factor)

        return topography

    channels.__doc__ = ReaderBase.channels.__doc__
    topography.__doc__ = ReaderBase.topography.__doc__
