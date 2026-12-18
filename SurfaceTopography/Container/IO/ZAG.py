#
# Copyright 2020, 2023 Lars Pastewka
#           2019-2020 Antoine Sanner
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
# Copyright 2021 Lars Pastewka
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

import contextlib
import logging
import ntpath
import os

import defusedxml.ElementTree as ElementTree

from ...Exceptions import CorruptFile, FileFormatMismatch
from ...IO.limits import MemberCopies, open_zip
from ..SurfaceContainer import LazySurfaceContainer
from .Reader import ContainerMember, ContainerReaderBase

_log = logging.getLogger(__name__)


class ZAGFileOpener(object):
    """
    Callable that (re)opens a member of the ZIP archive embedded in a ZAG
    file. Readers constructed from ZAG containers hold on to this callable
    instead of an open stream, so that reading topographies still works
    after `ZAGReader.close` has been called (e.g. when the reader was used
    as a context manager by `read_container`).
    """

    def __init__(self, fobj, filename, copies=None):
        self._fobj = fobj  # file name or stream
        self._filename = filename
        self._copies = MemberCopies() if copies is None else copies

    def __call__(self):
        # `ZipFile` automatically skips the ZAG header (magic + BMP
        # thumbnail) preceding the ZIP archive, since ZIP archives are
        # located through their central directory at the end of the file.
        #
        # A copy of the member is returned, made once for format detection
        # and the reader, which open the member several times in a row
        return self._copies.open(self._filename, self._open_archive)

    @contextlib.contextmanager
    def _open_archive(self):
        if hasattr(self._fobj, "read"):
            with open_zip(self._fobj) as zip_file:
                yield zip_file
        else:
            with open(self._fobj, "rb") as rawfile, \
                    open_zip(rawfile) as zip_file:
                yield zip_file


class _ReadZONTopography(object):
    """
    Callable that opens and reads a single ZON measurement of a ZAG container.

    Constructing the ZON reader is deferred to the first call: it re-opens the
    ZAG archive and parses the measurement's headers, which for containers
    with many measurements makes eager construction prohibitively slow (each
    construction re-reads the archive's central directory). Opening a ZAG
    container therefore parses only its inventory; a corrupt measurement
    surfaces when the topography is accessed.
    """

    def __init__(self, opener):
        self._opener = opener

    def __call__(self):
        # Lazy import to avoid circular dependency during package initialization
        from ...IO import ZONReader

        return ZONReader(self._opener).topography()


class ZAGReader(ContainerReaderBase):
    _format = "zag"
    _mime_types = ["application/zip"]
    _file_extensions = ["zag"]

    _name = "Keyence ZAG"
    _description = """
    This reader imports Keyence containers stored in the ZAG format.
    """

    _MAGIC = "KPK0"

    # The files within ZON (zip) files are named using UUIDs. Some of these
    # UUIDs are fixed and contain the same information in each of these files.

    # This file contains the inventory
    _INVENTORY_UUID = "f1724dc6-686c-4502-9227-2a594bc8ed33"

    # This file contains the actual topography data
    _ZON_UUID = "84b648d7-e44f-4909-ac11-0476720a67ff"

    # XML tags
    _INVENTORY_TAG = "DeserializeDataMap"  # This is a toplevel tag corresponding to _INVENTORY_UUID. Is it unqiue?
    _ITEM_TAG = "Item"
    _PATH_TAG = "Path"
    _MEASUREMENT_TAG = (
        "MeasurementDataMap"  # This is a toplevel tag. Is the file UUID unique?
    )
    _DATA_TAG = "MeasurementData"
    _ORIGINAL_FILE_NAME_TAG = "OriginalFileName"
    _VISIBLE_TAG = "Visible"

    _header_structure = [("magic", "4s"), ("bmp_size", "L")]

    def __init__(self, fobj):
        """
        Open a Keyence ZAG container. A ZAG file consists of a header (file
        magic and size of a BMP thumbnail), the BMP thumbnail and a ZIP
        archive. The archive contains an XML inventory of the measurements,
        each of which is stored as a ZON file. All visible measurements are
        exposed as a single surface container.

        Opening the file parses only the inventory; the individual ZON
        measurements are read when the topographies are accessed.

        Parameters
        ----------
        fobj : str or stream
            File name or stream that contains the ZAG container.
        """
        # Lazy import to avoid circular dependency during package initialization
        from ...IO.binary import decode
        from ...IO.common import OpenFromAny

        # Open if a file name is given
        self._fobj = fobj
        if not hasattr(fobj, "read"):
            # This is a string
            self._fstream = open(fobj, "rb")
            self._do_close = True
        else:
            self._fstream = fobj
            self._do_close = False

        self._containers = []

        with OpenFromAny(self._fstream, "rb") as f:
            # There is a header with a file magic and size information
            header = decode(f, self._header_structure, "<")
            if header["magic"] != self._MAGIC:
                raise FileFormatMismatch("This is not a Keyence ZAG file.")

            # The beginning of the file contains a BMP thumbnail, we skip it
            f.seek(header["bmp_size"], os.SEEK_CUR)

            readers = []
            members = []
            # The measurements share one copy at a time
            copies = MemberCopies()
            with open_zip(f) as z:
                # Parse inventory
                root = ElementTree.parse(z.open(self._INVENTORY_UUID)).getroot()
                if root.tag != self._INVENTORY_TAG:
                    raise CorruptFile(
                        f"Found {root.tag} for toplevel inventory XML item, but expected "
                        f"{self._INVENTORY_TAG}."
                    )

                # Get all items
                for item in root.findall(self._ITEM_TAG):
                    item_path = item.find(self._PATH_TAG).text
                    data_uuid = os.path.split(item_path)[0]

                    # Parse per item inventory
                    item_root = ElementTree.parse(z.open(item_path)).getroot()
                    if item_root.tag == self._MEASUREMENT_TAG:
                        for data in item_root.findall(self._DATA_TAG):
                            data_path = data.find(self._PATH_TAG).text

                            # The name of the file that was originally imported
                            # into the container is the only human-readable
                            # identification of a measurement. It is a Windows
                            # path; `ntpath` splits it on both separator styles.
                            name_element = data.find(self._ORIGINAL_FILE_NAME_TAG)
                            name = None
                            if name_element is not None:
                                name = ntpath.basename(name_element.text or "")
                            if not name:
                                name = f"measurement-{data_path}.zon"

                            # Measurements can be hidden (without being
                            # deleted) in the Keyence software; the container
                            # excludes them, mirroring what the vendor
                            # software displays, but they are still
                            # enumerated as (invisible) members.
                            visible_element = data.find(self._VISIBLE_TAG)
                            visible = (
                                visible_element is None
                                or visible_element.text is None
                                or visible_element.text.strip().lower() != "false"
                            )

                            # We pass a callable that reopens the ZIP member
                            # rather than an open stream: the stream `f`
                            # is closed when this reader is closed, but the
                            # lazy container must be able to read
                            # topographies after that (see `read_container`).
                            opener = ZAGFileOpener(
                                self._fobj,
                                f"{data_uuid}/{data_path}/{self._ZON_UUID}",
                                copies,
                            )
                            members += [
                                ContainerMember(
                                    name=name, open=opener, visible=visible
                                )
                            ]
                            if visible:
                                # We currently assume that all measurements
                                # are ZON files
                                readers += [_ReadZONTopography(opener)]
                    else:
                        _log.info(f"ZAG reader: Ignoring tag {item_root.tag}")

        self._containers = [LazySurfaceContainer(readers)]
        self._members = [members]

    def __del__(self):
        self.close()

    def close(self):
        if self._do_close:
            self._fstream.close()

    def members(self, index=0):
        """
        Enumerate the raw data files (measurements) stored in this container,
        including hidden ones. See :meth:`ContainerReaderBase.members`.
        """
        return self._members[index]

    def container(self, index=0):
        """
        Returns an instance of a subclass of :obj:`SurfaceContainer` that
        contains a list of topographies.

        Arguments
        ---------
        index : int
            Index of the container to load.
            (Default: 0, which loads the first container)

        Returns
        -------
        surface_container : subclass of :obj:`SurfaceContainer`
            The object containing a list with actual topography data.
        """
        return self._containers[index]
