#
# Copyright 2026 Lars Pastewka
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

"""
An xlsx workbook is a ZIP archive that openpyxl opens with its own
`zipfile.ZipFile`, reading whole members into memory. These tests check that
the Mitutoyo reader holds such a workbook to the decompression limits before
openpyxl reads it.
"""

import io
import os
import struct
import tracemalloc
import zipfile
import zlib

import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import open_topography
from SurfaceTopography.Exceptions import (
    DecompressionLimitExceeded,
    FileFormatMismatch,
    UnsupportedCompressionMethod,
)
from SurfaceTopography.IO import MitutoyoReader
from SurfaceTopography.IO import Mitutoyo

pytestmark = serial_only

MiB = 1024**2

EXAMPLE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    "file_format_examples",
    "mitutoyo_mock.xlsx",
)


def _workbook(replace=None, compression=zipfile.ZIP_DEFLATED):
    """The example workbook as an in-memory archive, with the members in
    `replace` (name -> bytes) substituted."""
    replace = replace or {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(EXAMPLE) as source, zipfile.ZipFile(
        buffer, "w", compression=compression
    ) as target:
        for info in source.infolist():
            data = replace.get(info.filename, source.read(info.filename))
            target.writestr(info.filename, data)
    buffer.seek(0)
    return buffer


def _declare_size(buffer, name, declared, crc=None):
    """Overwrite the uncompressed size the archive declares for member `name`,
    and its CRC if given, in its local header and in the central directory."""
    data = bytearray(buffer.getvalue())
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as z:
        local = z.getinfo(name).header_offset
    struct.pack_into("<I", data, local + 22, declared)
    if crc is not None:
        struct.pack_into("<I", data, local + 14, crc)
    encoded = name.encode()
    central = data.index(b"PK\x01\x02")
    while True:
        length = struct.unpack_from("<H", data, central + 28)[0]
        if bytes(data[central + 46:central + 46 + length]) == encoded:
            break
        central = data.index(b"PK\x01\x02", central + 4)
    struct.pack_into("<I", data, central + 24, declared)
    if crc is not None:
        struct.pack_into("<I", data, central + 16, crc)
    return io.BytesIO(bytes(data))


def _peak_allocation(function):
    """Largest amount of memory, in bytes, allocated while `function` runs."""
    tracemalloc.start()
    try:
        function()
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return peak


# A worksheet padded with whitespace after its root element: 16 MiB that
# compress to a few kilobytes
with zipfile.ZipFile(EXAMPLE) as _z:
    _SHEET = _z.read("xl/worksheets/sheet2.xml")
_PADDED_SHEET = _SHEET + b" " * (16 * MiB)


def test_ordinary_workbook_reads():
    # The example stays readable under the default limits, from a file
    # object as well as from a path
    for source in (EXAMPLE, _workbook()):
        reader = MitutoyoReader(source)
        assert reader.topography().nb_grid_pts[0] > 0


def test_refuses_member_over_the_member_limit(monkeypatch):
    # A worksheet declaring 16 MiB, above a member limit of 1 MiB, is refused
    # before openpyxl reads it
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", str(MiB))
    workbook = _workbook({"xl/worksheets/sheet2.xml": _PADDED_SHEET})
    with pytest.raises(DecompressionLimitExceeded):
        MitutoyoReader(workbook)


def test_refuses_workbook_over_the_archive_limit(monkeypatch):
    # The example's members add up to about 650 kB
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", str(100_000))
    with pytest.raises(DecompressionLimitExceeded):
        MitutoyoReader(EXAMPLE)


def test_format_detection_reports_the_limit(monkeypatch):
    # Detection tries every reader; the limit is reported, not an unknown
    # file format
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", str(MiB))
    workbook = _workbook({"xl/worksheets/sheet2.xml": _PADDED_SHEET})
    with pytest.raises(DecompressionLimitExceeded):
        open_topography(workbook)


def test_member_decompressing_beyond_its_declared_size():
    # The worksheet declares its real size, 600 kB, but its data decompresses
    # to 16 MiB. A plain zipfile reads all of it into memory, as openpyxl
    # does; the workbook has to be refused without that
    workbook = _declare_size(
        _workbook({"xl/worksheets/sheet2.xml": _PADDED_SHEET}),
        "xl/worksheets/sheet2.xml",
        len(_SHEET),
    )

    def attempt():
        with pytest.raises((zipfile.BadZipFile, DecompressionLimitExceeded)):
            MitutoyoReader(workbook)

    assert _peak_allocation(attempt) < 8 * MiB


def test_member_holding_more_than_it_declares_with_a_matching_crc():
    # The styles declare their real size and CRC, but their data decompresses
    # to 16 MiB more. Read to the declared size, the member looks intact;
    # openpyxl reads the styles whole with zipfile's read(), which
    # decompresses all of the data before cutting it to the declared size
    with zipfile.ZipFile(EXAMPLE) as z:
        styles = z.read("xl/styles.xml")
    workbook = _declare_size(
        _workbook({"xl/styles.xml": styles + b" " * (16 * MiB)}),
        "xl/styles.xml",
        len(styles),
        crc=zlib.crc32(styles),
    )

    def attempt():
        with pytest.raises(zipfile.BadZipFile):
            MitutoyoReader(workbook)

    assert _peak_allocation(attempt) < 8 * MiB


def test_archives_that_are_not_workbooks_are_not_read():
    # Format detection tries the Mitutoyo reader on every ZIP archive. One
    # that is not a workbook should be told apart by its directory alone,
    # without reading its members. To tell whether its members were read,
    # this archive's only member is damaged: reading it raises BadZipFile
    # for its CRC, which is what happened before the directory check. With
    # the check, the reader stops at FileFormatMismatch before reading it
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("data.npy", b"x" * 1000)
    data = bytearray(archive.getvalue())
    data[data.index(b"x" * 1000)] = ord("y")  # breaks the CRC
    with pytest.raises(FileFormatMismatch):
        MitutoyoReader(io.BytesIO(bytes(data)))


def test_format_detection_does_not_scan_other_archives(monkeypatch):
    # Opening another ZIP-based format reads none of its members for the
    # Mitutoyo reader
    scanned = []
    original = Mitutoyo.check_zip_contents

    def spy(fobj, *args, **kwargs):
        # Record each archive the Mitutoyo reader scans, then scan it as usual
        scanned.append(fobj)
        return original(fobj, *args, **kwargs)

    monkeypatch.setattr(Mitutoyo, "check_zip_contents", spy)
    path = os.path.join(os.path.dirname(EXAMPLE), "plux-1.plux")
    open_topography(path).topography()
    assert scanned == []


def test_with_zipfile_rejecting_compression_mismatches(monkeypatch):
    # Since Python 3.14.11, zipfile refuses to open a member under another
    # compression method than its local file header names (CPython
    # gh-161945). The checks must not rely on that, and here every Python
    # does the same: the workbook still reads
    original = zipfile.ZipFile.open

    def strict_open(self, name, mode="r", pwd=None, **kwargs):
        if mode != "r":
            return original(self, name, mode, pwd, **kwargs)
        info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
        self.fp.seek(info.header_offset + 8)  # compression method
        (method,) = struct.unpack("<H", self.fp.read(2))
        if method != info.compress_type:
            raise zipfile.BadZipFile(
                f"Compression method for {info.filename!r} differs between "
                f"the central directory and the local file header."
            )
        return original(self, name, mode, pwd, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", strict_open)
    reader = MitutoyoReader(_workbook())
    assert reader.topography().nb_grid_pts[0] > 0


def test_refuses_bzip2_members():
    # Only stored and deflated members are allowed by default
    with pytest.raises(UnsupportedCompressionMethod):
        MitutoyoReader(_workbook(compression=zipfile.ZIP_BZIP2))
