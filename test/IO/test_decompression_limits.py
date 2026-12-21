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
Limits on what a measurement file may decompress to. A small archive can
declare members of gigabytes, or hold a member that decompresses to far more
than it declares; the readers refuse such files instead of exhausting memory.
The limits have defaults and can be set with environment variables.
"""

import collections
import gc
import io
import os
import struct
import tempfile
import tracemalloc
import zipfile
import zlib

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import open_topography
from SurfaceTopography.Container.IO import (
    CEReader,
    ZAGReader,
    detect_format,
    read_container,
)
from SurfaceTopography.Exceptions import (
    CorruptFile,
    DecompressionLimitExceeded,
    UnsupportedCompressionMethod,
    UnsupportedFormatFeature,
)
from SurfaceTopography.IO import (
    NMMReader,
    NPZReader,
    POIRReader,
    QEPReader,
    X3PReader,
)
from SurfaceTopography.IO.binary import ZlibBlockChain
from SurfaceTopography.IO.common import is_binary_stream
from SurfaceTopography.IO.expr import _FUNCTIONS as FUNCTIONS
from SurfaceTopography.IO import limits
from SurfaceTopography.IO.limits import (
    LimitSettingError,
    MemberCopies,
    open_zip,
    zlib_decompress,
)
from SurfaceTopography.IO import MNT
from SurfaceTopography.IO.MNT import _decode_block_array

from .test_zag import build_zag

pytestmark = serial_only

MiB = 1024**2


def _zip(members, compression=zipfile.ZIP_DEFLATED):
    """An in-memory ZIP archive of `members` (name -> bytes)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=compression) as z:
        for name, data in members.items():
            z.writestr(name, data)
    buffer.seek(0)
    return buffer


def _declare_size(buffer, declared):
    """Overwrite the uncompressed size the archive declares for its only
    member, in the local header and in the central directory."""
    data = bytearray(buffer.getvalue())
    local = data.index(b"PK\x03\x04")
    struct.pack_into("<I", data, local + 22, declared)
    central = data.rindex(b"PK\x01\x02")
    struct.pack_into("<I", data, central + 24, declared)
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


#
# Declared sizes, checked when the archive is opened
#

def test_ordinary_archive_opens():
    with open_zip(_zip({"a": b"x" * 1000, "b": b"y" * 1000})) as z:
        assert z.read("a") == b"x" * 1000


def test_refuses_member_larger_than_limit(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", "1000")
    open_zip(_zip({"a": os.urandom(1000)})).close()
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_zip(_zip({"a": os.urandom(1001)}))


def test_refuses_declared_size_before_reading(monkeypatch):
    # The archive is small, but declares a member of 2 GiB; it is refused
    # from its directory, without decompressing anything
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", str(MiB))
    archive = _declare_size(_zip({"a": b"x" * 100}), 2 * 1024**3)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_zip(archive)


def test_refuses_archive_larger_than_limit(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", "3000")
    members = {name: os.urandom(1000) for name in "abc"}
    open_zip(_zip(members)).close()
    members["d"] = os.urandom(1)
    with pytest.raises(DecompressionLimitExceeded, match="archive"):
        open_zip(_zip(members))


def test_counts_members_with_the_same_name(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", "2500")
    buffer = io.BytesIO()
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(buffer, "w") as z:
            for _ in range(3):
                z.writestr("a", os.urandom(1000))
    buffer.seek(0)
    with pytest.raises(DecompressionLimitExceeded, match="archive"):
        open_zip(buffer)


#
# What reading actually decompresses
#

@pytest.mark.parametrize("read", [
    lambda member: member.read(),
    lambda member: member.read(100),
    lambda member: member.seek(0, 2),
    lambda member: io.TextIOWrapper(member).readline(),
], ids=["read()", "read(100)", "seek to end", "readline"])
def test_member_decompressing_beyond_its_declared_size(read):
    # The member declares 100 bytes, but its data decompresses to 64 MiB.
    # zipfile returns at most 100 bytes and fails on the checksum, but
    # without a bound read() decompresses everything into memory first. On
    # current Pythons zipfile itself bounds the other ways of reading, for
    # deflated members; they are here to keep it that way
    archive = _declare_size(_zip({"a": bytes(64 * MiB)}), 100)

    def attempt():
        with open_zip(archive) as z, z.open("a") as member:
            try:
                read(member)
                member.read()
            except zipfile.BadZipFile:
                pass

    assert _peak_allocation(attempt) < 8 * MiB


@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_refuses_bzip2_and_lzma_members(compression):
    # Some Python versions decompress such members whole whatever is read
    with open_zip(_zip({"a": b"x" * 1000}, compression)) as z:
        with pytest.raises(UnsupportedFormatFeature, match="compression"):
            z.read("a")


@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_bzip2_and_lzma_members_can_be_allowed(monkeypatch, compression):
    monkeypatch.setenv("SURFACETOPOGRAPHY_ALLOW_ZIP_BZIP2_LZMA", "1")
    with open_zip(_zip({"a": b"x" * 1000}, compression)) as z:
        assert z.read("a") == b"x" * 1000


@pytest.mark.parametrize("read", [
    lambda member: member.read(),
    lambda member: member.seek(0, 2),
], ids=["read", "seek"])
def test_rereading_counts_against_the_archive_limit(monkeypatch, read):
    # A layout can refer to the same member any number of times; what is
    # decompressed counts each time against the limit of the archive
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", str(5 * MiB))
    with open_zip(_zip({"a": os.urandom(MiB)})) as z:
        for _ in range(5):
            with z.open("a") as member:
                read(member)
        with z.open("a") as member:
            with pytest.raises(DecompressionLimitExceeded, match="archive"):
                read(member)


def test_readline_charges_each_piece_before_the_next(monkeypatch):
    # A line is charged to the archive's budget piece by piece, not once it
    # is complete: rereading a 16 MiB member without a newline, with 4 MiB
    # of the budget left, stops at the limit without reading the whole line
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", str(20 * MiB))
    with open_zip(_zip({"a": bytes(16 * MiB)})) as z:
        with z.open("a") as member:
            while member.read(MiB):
                pass

        def attempt():
            with z.open("a") as member:
                with pytest.raises(DecompressionLimitExceeded,
                                   match="archive"):
                    member.readline()

        assert _peak_allocation(attempt) < 8 * MiB


def test_seeking_back_counts_the_data_read_again(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE", str(5 * MiB))
    with open_zip(_zip({"a": os.urandom(MiB)})) as z, z.open("a") as member:
        with pytest.raises(DecompressionLimitExceeded, match="archive"):
            for _ in range(10):
                member.seek(MiB)
                member.seek(MiB // 2)


def test_member_stream_reads_like_the_original():
    data = os.urandom(3 * MiB + 17) + b"line one\nline two\n"
    with open_zip(_zip({"a": data})) as z, z.open("a") as member:
        assert member.read(10) == data[:10]
        assert member.tell() == 10
        member.seek(-18, 2)
        assert member.readline() == b"line one\n"
        member.seek(5)
        assert member.read() == data[5:]
        assert member.read() == b""


def test_member_stream_reads_into_arrays():
    # tifffile, for one, reads into NumPy arrays
    data = np.arange(1000, dtype=np.uint16)
    with open_zip(_zip({"a": data.tobytes()})) as z, z.open("a") as member:
        array = np.zeros(1000, dtype=np.uint16)
        assert member.readinto(array) == data.nbytes
        np.testing.assert_array_equal(array, data)


#
# The settings
#

@pytest.mark.parametrize("value", ["", "lots", "-1", "1.5", "1e9", "0x10",
                                   "1_000", "٣"])
def test_invalid_setting_is_an_error(monkeypatch, value):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", value)
    with pytest.raises(LimitSettingError,
                       match="SURFACETOPOGRAPHY_MAX_MEMBER_SIZE"):
        open_zip(_zip({"a": b"x"}))


def test_setting_may_have_surrounding_whitespace(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", " 1000\n")
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_zip(_zip({"a": os.urandom(1001)}))


#
# Readers of ZIP containers
#

def test_x3p_reads_with_default_limits(file_format_examples):
    reader = X3PReader(os.path.join(file_format_examples, "x3p-4.x3p"))
    assert reader.topography().nb_grid_pts is not None


def _x3p_member_limit(file_format_examples, monkeypatch):
    path = os.path.join(file_format_examples, "x3p-1.x3p")
    with zipfile.ZipFile(path) as z:
        largest = max(info.file_size for info in z.infolist())
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", str(largest - 1))
    return path


def test_x3p_refuses_member_over_limit(file_format_examples, monkeypatch):
    path = _x3p_member_limit(file_format_examples, monkeypatch)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        X3PReader(path).topography()


def test_detection_reports_the_limit(file_format_examples, monkeypatch):
    # Format detection does not hide a refused archive behind "cannot
    # detect the format", nor hand it on to other readers
    path = _x3p_member_limit(file_format_examples, monkeypatch)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_topography(path)


def test_detection_reports_an_invalid_setting(file_format_examples,
                                              monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", "5GiB")
    path = os.path.join(file_format_examples, "x3p-1.x3p")
    with pytest.raises(LimitSettingError):
        open_topography(path)


class _TwoProcesses:
    """
    Stands in for an MPI communicator of two processes. Nothing runs in
    parallel: format detection only reads the communicator's `size`. With
    more than one process, it tries only the readers that can read in
    parallel (NetCDF, NumPy) and skips the others, such as X3P; if none of
    the former can read the file, it tries the skipped readers one by one,
    in the ordinary way, only to name the format in its error. That second
    pass is what these tests exercise.
    """
    size = 2


def _x3p_with_bzip2(file_format_examples, tmp_path):
    """The X3P example, its members compressed with bzip2."""
    path = tmp_path / "bzip2.x3p"
    with zipfile.ZipFile(os.path.join(file_format_examples, "x3p-1.x3p")) \
            as source, zipfile.ZipFile(path, "w", zipfile.ZIP_BZIP2) as target:
        for info in source.infolist():
            target.writestr(info.filename, source.read(info.filename))
    return str(path)


def test_parallel_detection_reports_the_limit(file_format_examples,
                                              monkeypatch):
    path = _x3p_member_limit(file_format_examples, monkeypatch)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_topography(path, communicator=_TwoProcesses())


def test_parallel_detection_reports_an_invalid_setting(file_format_examples,
                                                       monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", "5GiB")
    path = os.path.join(file_format_examples, "x3p-1.x3p")
    with pytest.raises(LimitSettingError):
        open_topography(path, communicator=_TwoProcesses())


def test_parallel_detection_reports_bzip2_members(file_format_examples,
                                                  tmp_path):
    path = _x3p_with_bzip2(file_format_examples, tmp_path)
    with pytest.raises(UnsupportedCompressionMethod):
        open_topography(path, communicator=_TwoProcesses())


#
# Readers that open archives themselves
#

def _limit_below_largest_member(monkeypatch, path):
    """Set the member limit one byte below the largest member of `path`."""
    with zipfile.ZipFile(path) as z:
        largest = max(info.file_size for info in z.infolist())
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", str(largest - 1))


@pytest.fixture
def npz_file(tmp_path):
    path = str(tmp_path / "arrays.npz")
    np.savez(path, heights=np.random.random((50, 50)))
    return path


@pytest.fixture
def zag_file(file_format_examples, tmp_path):
    with open(os.path.join(file_format_examples, "zon-1.zon"), "rb") as f:
        payload = f.read()
    return str(build_zag(tmp_path / "zag-1.zag", [{"payload": payload}]))


@pytest.fixture(params=[
    ("npz", NPZReader, True),
    ("poir-1.poir", POIRReader, True),
    ("nmm-1.zip", NMMReader, True),
    ("qep-1.qep", QEPReader, False),
], ids=["NPZ", "POIR", "NMM", "QEP"])
def measurement(request, file_format_examples, npz_file):
    """Path of a file, its reader, and whether `topography()` reopens the
    archive."""
    name, reader, reopens = request.param
    path = npz_file if name == "npz" else \
        os.path.join(file_format_examples, name)
    return path, reader, reopens


def test_measurement_reader_refuses_member_over_limit(measurement,
                                                      monkeypatch):
    path, reader, _ = measurement
    _limit_below_largest_member(monkeypatch, path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        reader(path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        open_topography(path)


def test_packed_oir_refuses_members_it_may_not_decompress(
        file_format_examples):
    # A packed OIR file skips OIR members with unsupported features, which
    # carry no heights; a member compressed with bzip2 is refused instead
    buffer = io.BytesIO()
    with zipfile.ZipFile(os.path.join(file_format_examples, "poir-1.poir")) \
            as source, zipfile.ZipFile(buffer, "w", zipfile.ZIP_BZIP2) as target:
        for info in source.infolist():
            target.writestr(info.filename, source.read(info.filename))
    buffer.seek(0)
    with pytest.raises(UnsupportedCompressionMethod):
        POIRReader(buffer)
    buffer.seek(0)
    with pytest.raises(UnsupportedCompressionMethod):
        open_topography(buffer)


def test_measurement_reader_checks_when_reopening(measurement, monkeypatch):
    path, reader, reopens = measurement
    opened = reader(path)
    _limit_below_largest_member(monkeypatch, path)
    if not reopens:
        pytest.skip(f"{reader.__name__} reads everything when opened")
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        opened.topography(physical_sizes=(1.0, 1.0)
                          if opened.default_channel.physical_sizes is None
                          else None)


@pytest.fixture(params=["ce", "zag"])
def container(request, file_format_examples, zag_file):
    if request.param == "ce":
        return os.path.join(file_format_examples, "container-1.zip"), CEReader
    return zag_file, ZAGReader


def test_container_refuses_member_over_limit(container, monkeypatch):
    path, reader = container
    _limit_below_largest_member(monkeypatch, path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        reader(path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        detect_format(path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        read_container(path)


def test_container_checks_when_reading_a_measurement(container,
                                                     monkeypatch):
    path, _ = container
    (opened,) = read_container(path)
    _limit_below_largest_member(monkeypatch, path)
    with pytest.raises(DecompressionLimitExceeded, match="member"):
        opened[0]


#
# Compressed streams inside files
#

def test_zlib_decompress_matches_zlib():
    data = os.urandom(5000)
    compressed = zlib.compress(data)
    assert zlib_decompress(compressed) == data
    # Data after the end of the stream is ignored, as by zlib.decompress
    assert zlib_decompress(compressed + b"garbage") == data
    for broken in (compressed[:-5], b""):
        with pytest.raises(zlib.error, match="truncated"):
            zlib.decompress(broken)
        with pytest.raises(zlib.error, match="truncated"):
            zlib_decompress(broken)


def test_zlib_reader_stops_at_the_limit(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_DECOMPRESSED_SIZE", str(MiB))
    zlib_reader = FUNCTIONS["zlib_reader"]
    assert zlib_reader(io.BytesIO(zlib.compress(bytes(MiB)))).read() == \
        bytes(MiB)
    compressed = zlib.compress(bytes(64 * MiB))

    def attempt():
        with pytest.raises(DecompressionLimitExceeded, match="limit"):
            zlib_reader(io.BytesIO(compressed)).read()

    assert _peak_allocation(attempt) < 8 * MiB


@pytest.mark.parametrize("read", [
    lambda stream: stream.read(),
    lambda stream: stream.read(64 * MiB),
    lambda stream: stream.seek(64 * MiB),
], ids=["read()", "read(n)", "seek"])
def test_zstd_reader_stops_at_the_limit(monkeypatch, read):
    zstandard = pytest.importorskip("zstandard")
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_DECOMPRESSED_SIZE", str(MiB))
    zstd_reader = FUNCTIONS["zstd_reader"]
    compressed = zstandard.ZstdCompressor().compress(bytes(64 * MiB))

    def attempt():
        with pytest.raises(DecompressionLimitExceeded, match="limit"):
            read(zstd_reader(io.BytesIO(compressed)))

    assert _peak_allocation(attempt) < 8 * MiB


def test_zstd_reader_reads_like_the_original():
    zstandard = pytest.importorskip("zstandard")
    data = os.urandom(3 * MiB + 17)
    stream = FUNCTIONS["zstd_reader"](
        io.BytesIO(zstandard.ZstdCompressor().compress(data)))
    assert stream.read(10) == data[:10]
    stream.seek(MiB)
    assert stream.tell() == MiB
    assert stream.read() == data[MiB:]


def _block_chain(blocks):
    """Data of a `ZlibBlockChain`: per block, a `<QII` prefix (element
    offset, elements per block, compressed size) and the zlib stream."""
    data = b""
    for offset, block in enumerate(blocks):
        compressed = zlib.compress(block)
        data += struct.pack("<QII", offset, len(block), len(compressed))
        data += compressed
    return data


def test_zlib_block_chain_stops_at_the_limit(monkeypatch):
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_DECOMPRESSED_SIZE",
                       str(3 * MiB))
    chain = ZlibBlockChain("blocks")
    blocks = chain.from_stream(io.BytesIO(_block_chain([bytes(MiB)] * 3)),
                               {})["blocks"]
    assert [len(block["data"]) for block in blocks] == [MiB] * 3
    # One block more than the limit, counted over all blocks
    with pytest.raises(DecompressionLimitExceeded, match="limit"):
        chain.from_stream(io.BytesIO(_block_chain([bytes(MiB)] * 4)), {})
    # A single block far beyond the limit
    data = _block_chain([bytes(64 * MiB)])

    def attempt():
        with pytest.raises(DecompressionLimitExceeded, match="limit"):
            chain.from_stream(io.BytesIO(data), {})

    assert _peak_allocation(attempt) < 16 * MiB


def _mnt_array(nb_bytes, blocks):
    """Data of an MNT block array: its size in bytes, then per block its
    element offset and length (8-byte elements), its compressed size and
    the zlib stream."""
    data = struct.pack("<Q", nb_bytes)
    for offset, nb_elements, block in blocks:
        compressed = zlib.compress(block)
        data += struct.pack("<QII", offset, nb_elements, len(compressed))
        data += compressed
    return data


def test_mnt_array_reads_within_limits():
    block = os.urandom(800)
    buffer, element_size = _decode_block_array(
        _mnt_array(1600, [(0, 100, block), (100, 100, block)]), 200)
    assert element_size == 8 and bytes(buffer) == block + block


def test_mnt_array_refuses_declared_size_over_limit(monkeypatch):
    # The array is allocated at the size its header declares
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_DECOMPRESSED_SIZE", str(MiB))
    with pytest.raises(DecompressionLimitExceeded, match="limit"):
        _decode_block_array(_mnt_array(16 * MiB, []), 2 * MiB)


def test_mnt_block_decompresses_no_further_than_it_declares():
    # The block declares 100 elements, but decompresses to 64 MiB
    data = _mnt_array(800, [(0, 100, bytes(64 * MiB))])

    def attempt():
        with pytest.raises(CorruptFile, match="Inconsistent block"):
            _decode_block_array(data, 100)

    assert _peak_allocation(attempt) < 8 * MiB


def test_mnt_blocks_decompress_no_more_than_the_array(monkeypatch):
    # Each block fits the array, but all ten start at element 0: together
    # they would decompress to ten times its size. The array is refused
    # before the block that would exceed it is decompressed
    data = _mnt_array(800, [(0, 100, os.urandom(800))] * 10)
    decompressed = []
    original = MNT.zlib_decompress

    def counting(*args):
        # Record the size of each block that is decompressed
        block = original(*args)
        decompressed.append(len(block))
        return block

    monkeypatch.setattr(MNT, "zlib_decompress", counting)
    with pytest.raises(CorruptFile, match="Inconsistent block"):
        _decode_block_array(data, 100)
    assert decompressed == [800]


#
# What reading and seeking are charged to an archive's budget
#

def _member(z, name="a"):
    return z.open(name)


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED,
                                         zipfile.ZIP_DEFLATED],
                         ids=["stored", "deflated"])
def test_reading_charges_what_it_returns(compression):
    data = os.urandom(4 * MiB)
    with open_zip(_zip({"a": data}, compression)) as z, _member(z) as m:
        assert z.nb_decompressed == 0
        m.read(MiB + 5)
        assert z.nb_decompressed == MiB + 5
        m.read()
        assert z.nb_decompressed == 4 * MiB


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED,
                                         zipfile.ZIP_DEFLATED],
                         ids=["stored", "deflated"])
def test_seeking_forwards_charges_the_distance(compression):
    with open_zip(_zip({"a": os.urandom(4 * MiB)}, compression)) as z:
        with _member(z) as m:
            m.seek(3 * MiB)
            assert z.nb_decompressed == 3 * MiB


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED,
                                         zipfile.ZIP_DEFLATED],
                         ids=["stored", "deflated"])
def test_seeking_backwards_charges_the_data_read_again(compression):
    # zipfile seeks back by reading again from the start of the member, and
    # discards what it had read ahead
    read_ahead = zipfile.ZipExtFile.MIN_READ_SIZE
    with open_zip(_zip({"a": os.urandom(4 * MiB)}, compression)) as z:
        with _member(z) as m:
            m.read(3 * MiB)
            m.seek(2 * MiB)
            assert z.nb_decompressed == 3 * MiB + 2 * MiB + read_ahead


def test_seeking_to_the_end_of_a_member_charges_only_the_member():
    # Seeks are clamped to the member's declared size
    with open_zip(_zip({"a": os.urandom(MiB)})) as z, _member(z) as m:
        m.seek(10 * MiB)
        assert z.nb_decompressed == MiB


class _CountingDecompressor:
    """Wraps a zipfile decompressor and counts the bytes it produces."""

    def __init__(self, decompressor, counter):
        self._decompressor = decompressor
        self._counter = counter

    def decompress(self, *args):
        data = self._decompressor.decompress(*args)
        self._counter["bytes"] += len(data)
        return data

    def flush(self, *args):
        data = self._decompressor.flush(*args)
        self._counter["bytes"] += len(data)
        return data

    def __getattr__(self, name):
        return getattr(self._decompressor, name)


class _CountingFile(io.BytesIO):
    """In-memory file that counts the bytes read from it."""

    def __init__(self, data, counter):
        super().__init__(data)
        self._counter = counter

    def read(self, *args):
        data = super().read(*args)
        self._counter["bytes"] += len(data)
        return data


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED,
                                         zipfile.ZIP_DEFLATED],
                         ids=["stored", "deflated"])
def test_charges_keep_up_with_what_zipfile_does(monkeypatch, compression):
    # Counts what zipfile actually decompresses (deflated members) or reads
    # (stored members), and checks after each operation that the charge is
    # not behind it. zipfile reads ahead of what it returns by at most
    # MIN_READ_SIZE bytes, kept in its buffer and charged when returned
    counter = {"bytes": 0}
    get_decompressor = zipfile._get_decompressor

    def counting_decompressor(compress_type):
        decompressor = get_decompressor(compress_type)
        if decompressor is None:
            return None
        return _CountingDecompressor(decompressor, counter)

    monkeypatch.setattr(zipfile, "_get_decompressor", counting_decompressor)
    data = os.urandom(2 * MiB) + bytes(2 * MiB)
    archive = _zip({"a": data}, compression)
    if compression == zipfile.ZIP_STORED:
        # Count the bytes read for a stored member, not for a deflated one
        archive = _CountingFile(archive.getvalue(), counter)
    read_ahead = zipfile.ZipExtFile.MIN_READ_SIZE

    operations = [
        lambda m: m.read(10),
        lambda m: m.read(MiB + 3),
        *[lambda m: (m.seek(-4, io.SEEK_CUR), m.read(4))] * 20,
        lambda m: m.seek(3 * MiB),
        lambda m: m.seek(100),
        lambda m: m.read(1000),
        lambda m: m.peek(50),
        lambda m: m.readline(),
        lambda m: m.seek(0, io.SEEK_END),
        lambda m: m.seek(MiB),
        lambda m: m.read(),
    ]
    with open_zip(archive) as z, z.open("a") as m:
        if compression == zipfile.ZIP_STORED:
            # Not counting the reading of the archive's directory and the
            # member's header
            counter["bytes"] = 0
        for index, operation in enumerate(operations):
            operation(m)
            assert counter["bytes"] <= z.nb_decompressed + read_ahead, \
                f"Charge behind after operation {index}"


def test_peeking_charges_what_it_may_decompress():
    with open_zip(_zip({"a": os.urandom(4 * MiB)})) as z, _member(z) as m:
        m.peek(100)
        assert z.nb_decompressed == 100
        m.peek(10**9)
        assert z.nb_decompressed == 100 + MiB


def test_peeking_is_bounded():
    # A member declaring 100 bytes that decompresses to 64 MiB
    archive = _declare_size(_zip({"a": bytes(64 * MiB)}), 100)

    def attempt():
        with open_zip(archive) as z, z.open("a") as member:
            try:
                member.peek(10**9)
            except zipfile.BadZipFile:
                pass

    assert _peak_allocation(attempt) < 8 * MiB


def test_member_streams_are_binary_streams():
    with open_zip(_zip({"a": b"x"})) as z, _member(z) as m:
        assert is_binary_stream(m)


#
# Archives inside archives
#

def test_measurement_in_a_container_is_charged_once(zag_file, monkeypatch):
    # Format detection tries readers one after the other, each from the
    # start of the measurement, and a ZON measurement is itself an archive
    # that zipfile seeks around in; the container's budget pays for the
    # measurement once
    with zipfile.ZipFile(zag_file) as z:
        largest = max(info.file_size for info in z.infolist())
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE",
                       str(2 * largest))
    (opened,) = read_container(zag_file)
    assert opened[0].nb_grid_pts is not None


@pytest.fixture(params=["ce", "zag"])
def container_with_two_measurements(request, file_format_examples, tmp_path):
    if request.param == "ce":
        return os.path.join(file_format_examples, "container-2.zip")
    with open(os.path.join(file_format_examples, "zon-1.zon"), "rb") as f:
        payload = f.read()
    return str(build_zag(tmp_path / "zag-2.zag",
                         [{"payload": payload}, {"payload": payload}]))


def _read_all(path, after_each=None):
    for container in read_container(path):
        for topography in container:
            topography.heights()
            if after_each is not None:
                after_each()


def test_container_opens_each_member_once(container_with_two_measurements,
                                          monkeypatch):
    # Format detection, the reader's constructor and topography() each open
    # a measurement; it is decompressed from the container once
    path = container_with_two_measurements
    counts = collections.Counter()
    zip_open = zipfile.ZipFile.open

    def counting_open(self, name, *args, **kwargs):
        if self.filename == path:
            counts[getattr(name, "filename", name)] += 1
        return zip_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", counting_open)
    _read_all(path)
    assert counts and max(counts.values()) == 1, counts


def test_container_keeps_one_copy_at_a_time(container_with_two_measurements,
                                            monkeypatch, tmp_path):
    # Copies over the in-memory size go to temporary files: at most one
    # exists while reading, and none once the container is released
    tempdir = tmp_path / "tmp"
    tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tempdir))
    monkeypatch.setattr(limits, "COPY_IN_MEMORY_SIZE", 0)
    nb_files = []
    _read_all(container_with_two_measurements,
              lambda: nb_files.append(len(os.listdir(tempdir))))
    assert nb_files and max(nb_files) <= 1
    gc.collect()
    assert os.listdir(tempdir) == []


@pytest.mark.parametrize("in_memory_size", [0, 2 * MiB],
                         ids=["on disk", "in memory"])
def test_member_copies_read_like_the_member(monkeypatch, in_memory_size):
    # Readers built on tifffile, for one, use the stream's name
    monkeypatch.setattr(limits, "COPY_IN_MEMORY_SIZE", in_memory_size)
    data = os.urandom(MiB)
    archive = _zip({"dir/a.tif": data})
    copies = MemberCopies()
    first = copies.open("dir/a.tif", lambda: open_zip(archive))
    second = copies.open("dir/a.tif", lambda: open_zip(archive))
    with first, second:
        assert first.name == second.name == "dir/a.tif"
        assert is_binary_stream(first)
        assert first.read(10) == data[:10]
        # Each handle has a position of its own
        assert second.read() == data
        first.close()
        second.seek(5)
        assert second.read(5) == data[5:10]
    with copies.open("dir/a.tif", lambda: pytest.fail("Copied again")) as third:
        assert third.read() == data


def test_member_copies_are_charged_once():
    archive = _zip({"a": os.urandom(MiB)})
    with open_zip(archive) as z:
        copies = MemberCopies()
        for _ in range(3):
            copies.open("a", lambda: _not_closing(z)).close()
        assert z.nb_decompressed == MiB


class _not_closing:
    """Context manager handing out an archive without closing it."""

    def __init__(self, archive):
        self._archive = archive

    def __enter__(self):
        return self._archive

    def __exit__(self, *exc):
        return False


def test_zag_opener_closes_the_file_when_refused(zag_file, monkeypatch):
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("Counts open files through /proc")
    (opened,) = read_container(zag_file)
    monkeypatch.setenv("SURFACETOPOGRAPHY_MAX_MEMBER_SIZE", "1")
    nb_open = len(os.listdir("/proc/self/fd"))
    # The exceptions are kept: CPython would otherwise close a leaked file
    # as soon as the exception, which refers to it, is discarded
    refusals = []
    for _ in range(5):
        with pytest.raises(DecompressionLimitExceeded) as refusal:
            opened[0]
        refusals.append(refusal)
    assert len(os.listdir("/proc/self/fd")) == nb_open


#
# Compression methods that are not read
#

def _rezip(path, destination, compression):
    """Copy of the archive `path` with every member compressed anew."""
    with zipfile.ZipFile(path) as source, \
            zipfile.ZipFile(destination, "w", compression) as target:
        for info in source.infolist():
            target.writestr(info.filename, source.read(info))
    return str(destination)


def test_detection_reports_an_unsupported_compression_method(
        file_format_examples, tmp_path):
    path = _rezip(os.path.join(file_format_examples, "x3p-1.x3p"),
                  tmp_path / "bzip2.x3p", zipfile.ZIP_BZIP2)
    with pytest.raises(UnsupportedCompressionMethod, match="compression"):
        open_topography(path)


def test_container_detection_reports_an_unsupported_compression_method(
        file_format_examples, tmp_path):
    path = _rezip(os.path.join(file_format_examples, "container-1.zip"),
                  tmp_path / "bzip2.zip", zipfile.ZIP_BZIP2)
    with pytest.raises(UnsupportedCompressionMethod, match="compression"):
        read_container(path)


#
# MNT blocks that do not fit their array
#

def test_mnt_block_declaring_more_elements_than_its_array():
    # The array has one element, the block declares 2**32 - 1 and
    # decompresses to 64 MiB
    data = struct.pack("<Q", 8)
    compressed = zlib.compress(bytes(64 * MiB))
    data += struct.pack("<QII", 0, 2**32 - 1, len(compressed)) + compressed

    def attempt():
        with pytest.raises(CorruptFile, match="Inconsistent block"):
            _decode_block_array(data, 1)

    assert _peak_allocation(attempt) < 8 * MiB


def test_mnt_block_larger_than_it_declares_is_corrupt():
    # Not over a limit, just inconsistent
    data = _mnt_array(1600, [(0, 100, os.urandom(808))])
    with pytest.raises(CorruptFile, match="Inconsistent block"):
        _decode_block_array(data, 200)
