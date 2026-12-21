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
Files whose headers, or data, declare sizes or counts that the file cannot
back up must be refused as corrupt, without allocating memory or looping
according to the declared numbers first.
"""

import gzip
import io
import struct
import threading
import time
import tracemalloc
import zipfile

import numpy as np
import pytest

from SurfaceTopography.Exceptions import CorruptFile
from SurfaceTopography.IO import EZDReader, NMMReader, OPDxReader, XYZReader
from SurfaceTopography.IO import OPDx, common
from SurfaceTopography.IO.binary import BinaryArray, _read_exactly
from SurfaceTopography.IO.MNT import _decode_block_array
from SurfaceTopography.IO.OPDx import DEKTAK_STRING, DEKTAK_STRING_LIST, MAGIC

MiB = 1024**2
GiB = 1024**3


# Longest a call may take; a reader looping over a declared count fails the
# test instead of hanging the test run
TIMEOUT = 60


def _within_timeout(function):
    """Call `function` in a thread and wait at most `TIMEOUT` seconds. A
    call that takes longer fails the test; its thread cannot be stopped and
    runs on in the background until the test process ends."""
    outcome = {}

    def run():
        try:
            function()
        except BaseException as exception:
            outcome["exception"] = exception

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(TIMEOUT)
    if thread.is_alive():
        pytest.fail(f"Still running after {TIMEOUT} s")
    if "exception" in outcome:
        raise outcome["exception"]


def _peak_allocation(function):
    """Peak memory allocated while calling `function`, in bytes."""
    tracemalloc.start()
    try:
        _within_timeout(function)
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return peak


def _refuses_cheaply(function):
    """Assert that `function` raises `CorruptFile` without allocating more
    than a few MiB."""
    def call():
        with pytest.raises(CorruptFile):
            function()

    assert _peak_allocation(call) < 16 * 1024**2


def test_xyz_grid_spacing_that_needs_a_huge_grid(tmp_path):
    # The grid is derived from the spacing of the points: two points 1 um
    # apart and a third 1 mm away would need a grid of 10^9 cells per row
    path = tmp_path / "points.txt"
    path.write_text("0 0 1\n1e-6 0 2\n1000 0 3\n"
                    "0 1 4\n1e-6 1 5\n1000 1 6\n")
    _refuses_cheaply(lambda: XYZReader(str(path)))


def test_xyz_bins_that_need_a_grid_larger_than_the_points(tmp_path):
    # Four clusters of points around the corners of a unit square: two
    # columns and two rows with equal numbers of points each, as on a
    # regular grid, but the counts make a grid of 3000 x 3000 cells for
    # 6000 points
    nb_per_cluster = 1500
    lines = []
    for x0, y0 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        lines += [f"{x0} {y0} 1"]
        for k in range(1, nb_per_cluster):
            d = 0.01 + 0.38 * k / nb_per_cluster
            lines += [f"{x0 + d} {y0 + d / 2} 1"]
    path = tmp_path / "clusters.txt"
    path.write_text("\n".join(lines) + "\n")
    _refuses_cheaply(lambda: XYZReader(str(path)))


def _opdx_name(name):
    return struct.pack("<I", len(name)) + name


def test_opdx_finds_the_size_of_the_stream_once(file_format_examples,
                                                monkeypatch):
    # Finding the size of a compressed stream decompresses it to the end;
    # done for every item that is checked, parsing takes time proportional
    # to the number of items times the size of the file
    with open(f"{file_format_examples}/opdx-1.opdx", "rb") as f:
        data = f.read()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("measurement.opdx", data)
    calls = []
    original = common.stream_size

    def counting(stream):
        calls.append(stream)
        return original(stream)

    # Wherever the size is found
    monkeypatch.setattr(common, "stream_size", counting)
    monkeypatch.setattr(OPDx, "stream_size", counting, raising=False)
    with zipfile.ZipFile(archive) as z:
        OPDxReader(z.open("measurement.opdx"))
    assert len(calls) == 1


def test_opdx_string_list_beyond_the_end_of_the_file():
    # A string list declares 100 bytes of strings, and the file ends
    data = (MAGIC + _opdx_name(b"list") + bytes([DEKTAK_STRING_LIST])
            + _opdx_name(b"type") + bytes([1, 100]))
    _refuses_cheaply(lambda: OPDxReader(io.BytesIO(data)))


@pytest.mark.parametrize("item", [
    # An item whose name is 4 GiB long
    struct.pack("<I", 0xFFFFFFF0),
    # A string item 4 GiB long
    _opdx_name(b"text") + bytes([DEKTAK_STRING, 4]) + struct.pack("<I", 0xFFFFFFF0),
], ids=["name", "string"])
def test_opdx_text_longer_than_the_file(tmp_path, item):
    # Reading from a file allocates the length asked for before reading
    path = tmp_path / "text.opdx"
    path.write_bytes(MAGIC + item + bytes(100))
    _refuses_cheaply(lambda: OPDxReader(str(path)))


def test_ezd_channel_count_beyond_the_header():
    # A group declares 10^18 channels, none of which is described. Channels
    # missing from the header are skipped (valid files may count more
    # channels than they describe), so the file is read, with no channels,
    # without looping over the count
    header = ("[DataSet]\r\n"
              "GroupCount=1\r\n"
              "Gr0-Count=1000000000000000000\r\n"
              "[DataSet-Info]\r\n"
              "Date=01-01-2020\r\n"
              "Time=00:00:00\r\n")
    data = header.encode("latin-1") + b"#!"
    readers = []
    assert _peak_allocation(
        lambda: readers.append(EZDReader(io.BytesIO(data)))) < 16 * 1024**2
    assert readers[0].channels == []


def test_ezd_many_groups_are_read_in_linear_time():
    # 20000 groups of one undescribed channel each, a header of 330 kB;
    # looking up each group's channels by scanning the whole header took
    # time quadratic in its size (about 15 s)
    nb_groups = 20000
    header = ("[DataSet]\r\n"
              f"GroupCount={nb_groups}\r\n"
              + "".join(f"Gr{i}-Count=1\r\n" for i in range(nb_groups))
              + "[DataSet-Info]\r\n"
              "Date=01-01-2020\r\n"
              "Time=00:00:00\r\n")
    data = header.encode("latin-1") + b"#!"
    start = time.perf_counter()
    assert EZDReader(io.BytesIO(data)).channels == []
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("key", ["Gr0-Ch01", "Gr0-Ch\xb2"],
                         ids=["leading zero", "superscript two"])
def test_ezd_channel_keys_that_are_not_plain_numbers(
        file_format_examples, key):
    # A second key for channel 1 must not read it twice, and a key that is
    # not a channel number must be ignored, as before
    with open(f"{file_format_examples}/nid-1.nid", "rb") as f:
        data = f.read()
    line = b"Gr0-Ch1=DataSet-0:1\r\n"
    assert data.count(line) == 1
    extra = data.replace(line, line + f"{key}=DataSet-0:1\r\n".encode("latin-1"))
    names = [c.name for c in EZDReader(io.BytesIO(data)).channels]
    assert [c.name for c in EZDReader(io.BytesIO(extra)).channels] == names


@pytest.mark.parametrize("nb_bytes", [4 * GiB, 2**63], ids=["4 GiB", "2^63"])
def test_mnt_array_size_beyond_its_blocks(nb_bytes):
    # The array declares its size; no block backs it up
    data = struct.pack("<Q", nb_bytes)
    _refuses_cheaply(lambda: _decode_block_array(data, 1))


def _nmm_with(file_format_examples, path, replacements):
    """The NMM example with lines of its scan procedure replaced."""
    source = zipfile.ZipFile(f"{file_format_examples}/nmm-1.zip")
    with zipfile.ZipFile(path, "w") as z:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "0deg/profile_1mm_10ums.dsc":
                text = data.decode("utf-8")
                for old, new in replacements:
                    assert old in text
                    text = text.replace(old, new)
                data = text.encode("utf-8")
            z.writestr(info, data)
    return str(path)


def test_nmm_scan_count_beyond_the_archive(file_format_examples, tmp_path):
    # The archive holds the data of one scan, its description claims 10^12
    path = _nmm_with(file_format_examples, tmp_path / "scans.zip", [
        ("Number of scans  : 1", "Number of scans  : 1000000000000")])
    _refuses_cheaply(lambda: NMMReader(path).channels)


def test_nmm_scan_count_with_no_lines(file_format_examples, tmp_path):
    # Zero lines need zero data files, whatever the number of scans; a
    # negative field width keeps the line spacing consistent
    path = _nmm_with(file_format_examples, tmp_path / "scans.zip", [
        ("Number of lines  : 10", "Number of lines  : 0"),
        ("Scan field width : 9. [um]", "Scan field width : -1. [um]"),
        ("Number of scans  : 1", "Number of scans  : 1000000")])
    _refuses_cheaply(lambda: NMMReader(path).channels)


def test_nmm_zero_point_spacing(file_format_examples, tmp_path):
    path = _nmm_with(file_format_examples, tmp_path / "spacing.zip", [
        ("Distance beetween points  : 0.05 [um]",
         "Distance beetween points  : 0. [um]")])
    _refuses_cheaply(lambda: NMMReader(path))


def test_nmm_line_length_beyond_the_data(file_format_examples, tmp_path):
    # A line of 5 * 10^8 points, 40 GB for the ten lines, where each data
    # file holds 20001; reading the first line (with pandas) takes some
    # memory, the declared size must not
    path = _nmm_with(file_format_examples, tmp_path / "length.zip", [
        ("Scan line length : 1000. [um]",
         "Scan line length : 25000000. [um]")])
    reader = NMMReader(path)

    def read():
        with pytest.raises(CorruptFile):
            reader.topography()

    assert _peak_allocation(read) < 256 * 1024**2


def test_nmm_lines_hold_only_their_heights(file_format_examples):
    # The heights of a line are one column of its data file; kept as a view
    # (pandas before 3 stores the columns in one array), each line read
    # would keep all of its file's columns in memory until the last line
    reader = NMMReader(f"{file_format_examples}/nmm-1.zip")
    prefix = reader._prefix
    with zipfile.ZipFile(f"{file_format_examples}/nmm-1.zip") as z:
        heights = reader._read(z.open(f"{prefix}_1_1.dsc"),
                               z.open(f"{prefix}_1_1.dat"))
    array = heights
    while isinstance(array.base, np.ndarray):
        array = array.base
    assert array.nbytes == heights.nbytes


def _write(path, data, opener):
    """Write `data` to `path`, compressed if `opener` is "gzip"."""
    if opener == "gzip":
        with gzip.open(path, "wb") as f:
            f.write(data)
    else:
        path.write_bytes(data)


def _open(path, opener):
    """A file opened for reading (rb), for reading and writing (r+b), or a
    gzip stream."""
    if opener == "gzip":
        return gzip.open(path, "rb")
    return open(path, opener)


# Streams that allocate the size asked for before reading
OPENERS = pytest.mark.parametrize("opener", ["rb", "r+b", "gzip"])


@OPENERS
def test_declared_block_longer_than_the_file(tmp_path, opener):
    path = tmp_path / "block.bin"
    _write(path, bytes(100), opener)
    with _open(path, opener) as f:
        _refuses_cheaply(lambda: _read_exactly(f, 4 * GiB))


@pytest.mark.parametrize("stream", ["memory", "gzip"])
def test_blocks_from_buffers_around_other_streams(tmp_path, stream):
    # A buffered reader need not wrap a file; around a gzip stream its
    # file descriptor is that of the compressed file, much smaller here
    data = bytes(range(256)) * (MiB // 256)
    path = tmp_path / "block.gz"
    _write(path, data, "gzip")
    raw = io.BytesIO(data) if stream == "memory" else gzip.open(path, "rb")
    with io.BufferedReader(raw) as f:
        assert _read_exactly(f, MiB) == data
        _refuses_cheaply(lambda: _read_exactly(f, 4 * GiB))


@pytest.mark.parametrize("shape", [
    (2**16, 2**16),  # 32 GiB of doubles
    (2**33, 2**33),  # overflows int64 to zero
    (-1, 10),  # negative, read the rest of the file
], ids=["32 GiB", "overflow", "negative"])
def test_declared_array_shape_beyond_the_file(tmp_path, shape):
    path = tmp_path / "array.bin"
    path.write_bytes(bytes(1000))
    array = BinaryArray("heights", shape, np.dtype("<f8"))
    for opener in ["rb", "r+b", "gzip"]:
        if opener == "gzip":
            _write(tmp_path / "array.gz", bytes(1000), opener)
        with _open(tmp_path / ("array.gz" if opener == "gzip" else "array.bin"),
                   opener) as f:
            _refuses_cheaply(lambda: array.read(f, {}))
    # Opening checks the shape against the size of a file, in either mode
    for opener in ["rb", "r+b"]:
        with _open(path, opener) as f:
            _refuses_cheaply(lambda: array.from_stream(f, {}))
