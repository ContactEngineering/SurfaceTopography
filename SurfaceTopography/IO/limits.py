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

"""
Limits on what reading a measurement file may cost.

A small file can decompress to gigabytes. Archives opened with `open_zip` are
checked before anything is decompressed, against the uncompressed sizes they
declare, and every member stream decompresses in bounded pieces and counts
what it decompresses against a budget per archive. Compressed streams inside
files (`zstd_stream`, `zlib_decompress`) stop at a limit of their own. A file
over a limit fails with `DecompressionLimitExceeded` instead of exhausting
memory. HDF5 files are walked (`SurfaceTopography.IO.common.visit_hdf5`)
to a limited depth and number of links; a file beyond them fails with
`UnsupportedFormatFeature`.

Each setting has a default and can be set with an environment variable, read
each time an archive is opened, a compressed stream decompressed or an HDF5
file walked:

``SURFACETOPOGRAPHY_MAX_MEMBER_SIZE``
    Largest uncompressed size an archive member may declare, in bytes.
    (Default: 5 GiB)
``SURFACETOPOGRAPHY_MAX_ARCHIVE_SIZE``
    Largest uncompressed size all members of an archive may declare
    together, in bytes. Also the most a reader may decompress from one
    opened archive: this counts work rather than memory, as data read again
    (a member read twice, a seek back) counts each time. (Default: 5 GiB)
``SURFACETOPOGRAPHY_MAX_DECOMPRESSED_SIZE``
    Largest size, in bytes, that a compressed stream inside a file (zstd or
    zlib, e.g. in ZON or MNT files) may decompress to. (Default: 5 GiB)
``SURFACETOPOGRAPHY_ALLOW_ZIP_BZIP2_LZMA``
    Set to ``1`` to read archive members compressed with bzip2 or LZMA.
    Some Python versions decompress such members whole, whatever is read
    from them, which no limit here can bound. (Default: ``0``)
``SURFACETOPOGRAPHY_HDF5_MAX_DEPTH``
    Deepest an HDF5 file may nest groups below its root. (Default: 64)
``SURFACETOPOGRAPHY_HDF5_MAX_OBJECTS``
    Most links the groups of an HDF5 file may hold together.
    (Default: 100000)

The defaults only stop files that no reader could hold in memory; a server
should set the sizes to what its workers can hold. A setting that is not a
non-negative integer (digits only) raises `LimitSettingError`.
"""

import io
import os
import re
import shutil
import struct
import tempfile
import threading
import weakref
import zipfile
import zlib

from ..Exceptions import (
    DecompressionLimitExceeded,
    UnsupportedCompressionMethod,
)

_GiB = 1024**3

DEFAULT_MAX_MEMBER_SIZE = 5 * _GiB
DEFAULT_MAX_ARCHIVE_SIZE = 5 * _GiB
DEFAULT_MAX_DECOMPRESSED_SIZE = 5 * _GiB
DEFAULT_HDF5_MAX_DEPTH = 64
DEFAULT_HDF5_MAX_OBJECTS = 100_000

# Most a member stream asks zipfile to decompress at a time
CHUNK_SIZE = 1024**2

# Most zipfile decompresses ahead of what it returns, into its buffer
_READ_AHEAD = getattr(zipfile.ZipExtFile, "MIN_READ_SIZE", 4096)

# Copies of archive members (`MemberCopies`) are held in memory up to this
# size, and in a temporary file beyond
COPY_IN_MEMORY_SIZE = 64 * 1024**2

_ALWAYS_ALLOWED_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)


class LimitSettingError(ValueError):
    """Raised when an environment variable setting a limit is invalid."""
    pass


def _setting(name, default):
    """Value of the environment variable `SURFACETOPOGRAPHY_<name>`, a
    non-negative integer, or `default` if it is not set."""
    variable = f"SURFACETOPOGRAPHY_{name}"
    value = os.environ.get(variable)
    if value is None:
        return default
    if re.fullmatch(r"[0-9]+", value.strip(), flags=re.ASCII) is None:
        raise LimitSettingError(
            f"The environment variable {variable} must be a non-negative "
            f"integer, not {value!r}."
        )
    return int(value)


def max_member_size():
    """Largest uncompressed size an archive member may declare, in bytes."""
    return _setting("MAX_MEMBER_SIZE", DEFAULT_MAX_MEMBER_SIZE)


def max_archive_size():
    """Most an archive may decompress to, in bytes."""
    return _setting("MAX_ARCHIVE_SIZE", DEFAULT_MAX_ARCHIVE_SIZE)


def max_decompressed_size():
    """Most a compressed stream inside a file may decompress to, in bytes."""
    return _setting("MAX_DECOMPRESSED_SIZE", DEFAULT_MAX_DECOMPRESSED_SIZE)


def hdf5_max_depth():
    """Deepest an HDF5 file may nest groups below its root."""
    return _setting("HDF5_MAX_DEPTH", DEFAULT_HDF5_MAX_DEPTH)


def hdf5_max_objects():
    """Most links the groups of an HDF5 file may hold together."""
    return _setting("HDF5_MAX_OBJECTS", DEFAULT_HDF5_MAX_OBJECTS)


def allowed_zip_methods():
    """Compression methods of archive members that may be read."""
    if _setting("ALLOW_ZIP_BZIP2_LZMA", 0):
        return _ALWAYS_ALLOWED_METHODS + (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA)
    return _ALWAYS_ALLOWED_METHODS


class _Budget:
    """Bytes a reader may still decompress from one archive or stream."""

    def __init__(self, limit, what="the archive"):
        self._limit = limit
        self._what = what
        self._used = 0

    @property
    def used(self):
        """Bytes charged so far."""
        return self._used

    def charge(self, nb_bytes):
        self._used += nb_bytes
        if self._used > self._limit:
            raise DecompressionLimitExceeded(
                f"Reading {self._what} decompresses more than the limit of "
                f"{self._limit} bytes."
            )


class _BoundedStream(io.BufferedIOBase):
    """
    Decompressing stream (an archive member or a zstd stream) that asks the
    underlying stream for at most `CHUNK_SIZE` bytes at a time and charges
    every byte it returns, and every byte a seek decompresses, to a budget.

    Reading an archive member in one call lets `zipfile` decompress up to
    1 GiB before cutting the data to the size the member declares; reading
    in pieces bounds that by the piece. `size` is the size of the
    decompressed data, if known.
    """

    def __init__(self, member, budget, size=None):
        super().__init__()
        self._member = member
        self._size = size
        self._budget = budget

    @property
    def name(self):
        return self._member.name

    @property
    def mode(self):
        return "rb"

    def readable(self):
        return True

    def seekable(self):
        return self._member.seekable()

    def tell(self):
        return self._member.tell()

    def _read_piece(self, size):
        data = self._member.read(min(size, CHUNK_SIZE))
        self._budget.charge(len(data))
        return data

    def read(self, size=-1):
        if size is None or size < 0:
            size = float("inf") if self._size is None else self._size
        pieces = []
        while size > 0:
            piece = self._read_piece(size)
            if not piece:
                break
            pieces.append(piece)
            size -= len(piece)
        return b"".join(pieces)

    def read1(self, size=-1):
        if size is None or size < 0:
            size = CHUNK_SIZE
        return self._read_piece(size)

    def readinto(self, buffer):
        # The buffer may hold items of any size, e.g. a NumPy array
        view = memoryview(buffer).cast("B")
        data = self.read(view.nbytes)
        view[:len(data)] = data
        return len(data)

    def readline(self, size=-1):
        # zipfile builds the whole line before returning it: read the line
        # in pieces of at most CHUNK_SIZE, each charged before the next
        if size is None or size < 0:
            size = float("inf")
        pieces = []
        while size > 0:
            piece = self._member.readline(min(size, CHUNK_SIZE))
            self._budget.charge(len(piece))
            if not piece:
                break
            pieces.append(piece)
            size -= len(piece)
            if piece.endswith(b"\n"):
                break
        return b"".join(pieces)

    def peek(self, size=0):
        # zipfile decompresses up to the size asked for into its buffer,
        # and returns at most a few hundred bytes of it
        size = min(max(size, 1), CHUNK_SIZE)
        self._budget.charge(size)
        return self._member.peek(size)

    def seek(self, offset, whence=io.SEEK_SET):
        # zipfile seeks by decompressing up to the new position: from the
        # current position forwards, or from the start backwards, where it
        # also discards what it had read ahead. Charging that never
        # undercounts; it overcounts seeks that zipfile makes without
        # decompressing (within the data it last read, or forwards in a
        # stored member)
        position = self._member.tell()
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = position + offset
        elif whence == io.SEEK_END and self._size is not None:
            target = self._size + offset
        else:
            # Not supported by the underlying stream, which raises
            return self._member.seek(offset, whence)
        if self._size is None:
            if target < position:
                # Not supported by the underlying stream, which raises
                return self._member.seek(offset, whence)
            # Seek forwards by reading, so that the budget stops it
            while self._member.tell() < target:
                if not self._read_piece(target - self._member.tell()):
                    break
            return self._member.tell()
        target = max(0, min(target, self._size))
        if target >= position:
            self._budget.charge(target - position)
        else:
            self._budget.charge(target + _READ_AHEAD)
        return self._member.seek(offset, whence)

    def close(self):
        if not self.closed:
            self._member.close()
        super().close()


class _LimitedZipFile(zipfile.ZipFile):
    """A `zipfile.ZipFile` whose members are read through `_BoundedStream`
    and only with the allowed compression methods."""

    def _set_limits(self, budget, methods):
        self._budget = budget
        self._allowed_methods = methods

    @property
    def nb_decompressed(self):
        """Bytes decompressed, or read again, from this archive so far, as
        counted against its limit."""
        return self._budget.used

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        if mode != "r":
            return super().open(name, mode, pwd, force_zip64=force_zip64)
        info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
        if info.compress_type not in self._allowed_methods:
            raise UnsupportedCompressionMethod(
                f"Archive member `{info.filename}` uses compression method "
                f"{info.compress_type}; only stored and deflated members are "
                f"read."
            )
        member = super().open(info, mode, pwd)
        return _BoundedStream(member, self._budget, info.file_size)


def check_zip_limits(zip_file, member_limit=None, archive_limit=None):
    """
    Raise `DecompressionLimitExceeded` if a member of an open
    `zipfile.ZipFile` declares an uncompressed size above the member limit,
    or all members together above the archive limit. Uses the sizes in the
    archive's directory; reads no member.
    """
    if member_limit is None:
        member_limit = max_member_size()
    if archive_limit is None:
        archive_limit = max_archive_size()
    total = 0
    for info in zip_file.infolist():
        size = info.file_size
        if size > member_limit:
            raise DecompressionLimitExceeded(
                f"Archive member `{info.filename}` declares an uncompressed "
                f"size of {size} bytes, more than the limit of {member_limit} "
                f"bytes."
            )
        total += size
        if total > archive_limit:
            raise DecompressionLimitExceeded(
                f"The members of the archive declare uncompressed sizes of "
                f"more than the limit of {archive_limit} bytes together."
            )


def open_zip(fobj):
    """
    Open a ZIP archive for reading, as `zipfile.ZipFile(fobj, "r")`, within
    the limits of this module: the sizes the members declare are checked
    first (`check_zip_limits`), and members are read in bounded pieces,
    against a budget for the archive, and only if stored or deflated.

    Raises `zipfile.BadZipFile` for a file that is not a ZIP archive,
    `DecompressionLimitExceeded` for one over the limits and
    `LimitSettingError` for an invalid setting.
    """
    member_limit = max_member_size()
    archive_limit = max_archive_size()
    methods = allowed_zip_methods()
    zip_file = _LimitedZipFile(fobj, "r")
    try:
        check_zip_limits(zip_file, member_limit, archive_limit)
    except Exception:
        zip_file.close()
        raise
    zip_file._set_limits(_Budget(archive_limit), methods)
    return zip_file


def check_zip_contents(fobj):
    """
    Read every member of the ZIP archive `fobj` within the limits of
    `open_zip`, discarding the data. For archives that a third-party library
    opens with its own `zipfile.ZipFile`: check them with this first. A file
    object is left at the position it had.

    A deflated member is also decompressed in full, in bounded pieces: read
    to its declared size, a member holding more data can look intact, while
    `zipfile.ZipFile.read` decompresses all of its data at once.

    Raises the errors of `open_zip`, and `zipfile.BadZipFile` for a member
    that is damaged or holds other data than it declares.
    """
    position = fobj.tell() if hasattr(fobj, "read") else None
    try:
        with open_zip(fobj) as zip_file:
            deflated = []
            for info in zip_file.infolist():
                with zip_file.open(info) as member:
                    while member.read(CHUNK_SIZE):
                        pass
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    deflated.append(info)
        if deflated:
            if position is None:
                with open(fobj, "rb") as archive:
                    for info in deflated:
                        _check_deflated_size(archive, info)
            else:
                for info in deflated:
                    _check_deflated_size(fobj, info)
    finally:
        if position is not None:
            fobj.seek(position)


# Local file header of a ZIP member: signature, then fixed fields, of which
# the lengths of the name and the extra field are the last two
_LOCAL_HEADER = struct.Struct("<4s22xHH")


def _check_deflated_size(archive, info):
    """Raise `zipfile.BadZipFile` if the deflated data of member `info`
    decompresses to more than its declared size. Reads the member's raw data
    from the binary file `archive`, after its local file header, and
    decompresses it in pieces of at most `CHUNK_SIZE`."""
    archive.seek(info.header_offset)
    header = archive.read(_LOCAL_HEADER.size)
    if len(header) != _LOCAL_HEADER.size or header[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(
            f"Archive member `{info.filename}` has no local file header."
        )
    _, name_length, extra_length = _LOCAL_HEADER.unpack(header)
    archive.seek(name_length + extra_length, io.SEEK_CUR)
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
    nb_left = info.compress_size
    nb_decompressed = 0
    while not decompressor.eof:
        data = decompressor.unconsumed_tail
        if not data:
            data = archive.read(min(CHUNK_SIZE, nb_left))
            if not data:
                break
            nb_left -= len(data)
        nb_decompressed += len(decompressor.decompress(data, CHUNK_SIZE))
        if nb_decompressed > info.file_size:
            raise zipfile.BadZipFile(
                f"Archive member `{info.filename}` holds more data than "
                f"the {info.file_size} bytes it declares."
            )


class _Copy:
    """Decompressed copy of an archive member, held in memory or in a
    temporary file. The file is removed once the copy and every handle on it
    are gone."""

    def __init__(self, member, size):
        self.name = member.name
        self._data = None
        self._path = None
        if size <= COPY_IN_MEMORY_SIZE:
            self._data = member.read()
            return
        fd, path = tempfile.mkstemp(prefix="SurfaceTopography-")
        try:
            with os.fdopen(fd, "wb") as copy:
                shutil.copyfileobj(member, copy, CHUNK_SIZE)
        except BaseException:
            os.remove(path)
            raise
        self._path = path
        weakref.finalize(self, os.remove, path)

    def open(self):
        if self._path is None:
            # Shares the data of the copy until written to
            handle = io.BytesIO(self._data)
            handle.name = self.name
        else:
            raw = io.FileIO(self._path, "r")
            raw.name = self.name
            handle = io.BufferedReader(raw)
        # Keeps the copy, and its file, while the handle is in use
        handle._copy = self
        return handle


class MemberCopies:
    """
    Copies of archive members for readers that open a member several times
    in a row, such as format detection followed by the reader. The member is
    decompressed, and counted against the archive's limit, once; each
    `open` returns a handle of its own on the copy, positioned at its start
    and named like the member (readers built on tifffile, for one, use the
    name).

    Only the copy of the member opened last is kept, in memory up to
    `COPY_IN_MEMORY_SIZE` and in a temporary file beyond, so that reading
    the measurements of a container one after the other holds one copy at a
    time.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._name = None
        self._copy = None

    def open(self, name, open_archive):
        """Handle on a copy of the member `name` of the archive that the
        context manager `open_archive()` opens with `open_zip`."""
        with self._lock:
            if self._copy is None or self._name != name:
                self._copy = None
                with open_archive() as zip_file, zip_file.open(name) as member:
                    self._copy = _Copy(member, zip_file.getinfo(name).file_size)
                self._name = name
            return self._copy.open()


def zstd_stream(stream_obj):
    """
    Stream of the zstd-compressed data in `stream_obj`, which stops with
    `DecompressionLimitExceeded` when more than `max_decompressed_size()`
    bytes have been read from it.
    """
    import zstandard

    return _BoundedStream(
        zstandard.ZstdDecompressor().stream_reader(stream_obj),
        _Budget(max_decompressed_size(), "the compressed stream"),
    )


def zlib_decompress(data, limit=None):
    """
    `zlib.decompress(data)`, but raising `DecompressionLimitExceeded`
    instead of decompressing more than `limit` bytes (default:
    `max_decompressed_size()`). As `zlib.decompress`, raises `zlib.error`
    for an incomplete stream and ignores data after the end of the stream.
    """
    if limit is None:
        limit = max_decompressed_size()
    decompressor = zlib.decompressobj()
    decompressed = decompressor.decompress(data, limit + 1)
    if len(decompressed) > limit:
        raise DecompressionLimitExceeded(
            f"A compressed stream in the file decompresses to more than the "
            f"limit of {limit} bytes."
        )
    if not decompressor.eof:
        raise zlib.error(
            "Error -5 while decompressing data: incomplete or truncated stream"
        )
    return decompressed
