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

import io
import os
import struct
import tracemalloc
import zipfile

import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import open_topography
from SurfaceTopography.Exceptions import (
    DecompressionLimitExceeded,
    UnsupportedFormatFeature,
)
from SurfaceTopography.IO import X3PReader
from SurfaceTopography.IO.limits import LimitSettingError, open_zip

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
    # without a bound it decompresses everything into memory first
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
