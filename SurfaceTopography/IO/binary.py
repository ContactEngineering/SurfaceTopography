#
# Copyright 2022-2023 Lars Pastewka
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

import inspect
import io
import math
import numbers
import os
import struct
import zlib
from struct import calcsize, unpack
from zipfile import BadZipFile

import defusedxml.ElementTree as ElementTree
import numpy as np

from ..Exceptions import CorruptFile, FileFormatMismatch
from .common import check_stream_size
from .expr import Expr
from .limits import max_decompressed_size, open_zip, zlib_decompress


class ValidationError(CorruptFile):
    """
    Raised when a `Validate` hook without an explicit exception class
    fails. A plain validation failure means the file is corrupt, hence
    this is a `CorruptFile` (and thus `ReadFileError`); the format
    description contract maps it to the `corrupt_file` error taxonomy
    name.
    """
    pass


def _identity(x):
    """Default (no-op) hook; shared so that serialization can detect
    unset hooks by identity."""
    return x


# Size of the pieces in which streams other than files are read
_PIECE_SIZE = 1024**2


def _file_size(stream_obj):
    """
    Size of the file `stream_obj` reads, if it reads a file of the
    operating system directly (`FileIO`, or a buffered reader or
    reader-writer around one); None for other streams, including buffered
    readers around streams in memory or gzip streams, whose file (if any)
    does not hold what they return.
    """
    raw = stream_obj
    if type(stream_obj) in (io.BufferedReader, io.BufferedRandom):
        raw = stream_obj.raw
    if type(raw) is io.FileIO:
        return os.fstat(raw.fileno()).st_size
    return None


def _read_exactly(stream_obj, size):
    """
    Read `size` bytes from the stream; raise `CorruptFile` if the stream
    ends before (i.e. the file is truncated), or if `size` is negative.

    Buffered streams allocate the size asked for before reading. For a file
    the size is checked against what is left of it first; other streams
    (gzip, archive members, wrappers) are read in pieces, so that no more
    is allocated than they hold. Streams in memory return no more than they
    hold.
    """
    size = int(size)
    if size < 0:
        raise CorruptFile(f"A data block declares a negative size ({size}).")
    file_size = _file_size(stream_obj)
    if file_size is not None:
        # A file on disk (opened with `open`, in any mode): its size is
        # known, so a declared size beyond its end is refused before
        # reading, which would allocate it
        if stream_obj.tell() + size > file_size:
            raise CorruptFile(
                f"A data block declares {size} bytes, but the file has "
                f"{file_size - stream_obj.tell()} bytes left; it is probably "
                f"truncated."
            )
        data = stream_obj.read(size)
    elif type(stream_obj) is io.BytesIO or size <= _PIECE_SIZE:
        # Data in memory, which returns no more than it holds without
        # allocating more, or a small block of any stream: read at once
        data = stream_obj.read(size)
    else:
        # A large block of a stream whose size is unknown (gzip, archive
        # members, buffers around other streams): read in pieces, so that
        # memory grows only with the data the stream actually holds
        pieces = []
        nb_left = size
        while nb_left > 0:
            piece = stream_obj.read(min(nb_left, _PIECE_SIZE))
            if not piece:
                break
            pieces.append(piece)
            nb_left -= len(piece)
        data = b"".join(pieces)
    if len(data) < size:
        raise CorruptFile(
            f"The file ended after {len(data)} of {size} bytes of a data block; it is "
            f"probably truncated."
        )
    return data


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


def decode(stream_obj, structure_format, byte_order='@', return_size=False, context={}):
    """
    Decode a binary stream given the sequence of binary entries. Scalar
    NaN values are stored as None.

    Parameters
    ----------
    stream_obj : stream-like object
        Binary stream to decode.
    structure_format : list of tuples
        List of tuples describing the sequence of entries in the binary
        stream. Each tuple consists of two entries
            (name, format)
        that give the name of the entry and the format. We support the format
        defined in the `struct` module, with the following exceptions and
        extensions: 'b' denotes raw bytes (e.g. '4b' are four bytes returned
        as a `bytes` object, not signed chars), 's' is a latin-1 string,
        'u' a UTF-8 string, 'U' a UTF-16 string (the count is the number
        of 16-bit code units), 't' a Pascal string with 16-bit length and
        'T' a Pascal string with 32-bit length (ASCII; the length uses the
        structure's byte order). 's', 'u' and 'U' strings are stripped of
        leading and trailing NUL characters, then of leading and trailing
        spaces; Pascal strings only of NUL characters. A '<' or '>'
        prefix sets the byte order of an individual entry. Further entries
        of the tuple are hooks (`Validate`, `Convert` or expressions)
        applied in order to the decoded value; a name of None discards the
        value after the hooks ran.
    byte_order : str, optional
        Byte order (see `struct.unpack`). (Default: '@')
    return_size : bool, optional
        Return the total size the structure in addition to the decoded data.
        (Default: False)
    context : dict, optional
        Context dictionary passed to validation and converter functions.
        (Default: {})

    Returns
    -------
    data : dict
        Dictionary with decoded data entries.
    size : int
        Size of the structure in the native binary form. (Only returned
        if `return_size` is True.)
    """

    def mogrify_format(format):
        """Convert format string into something that struct.unpack can parse"""
        if format.endswith('b'):  # bytes
            return format[:-1] + 's'
        elif format.endswith('u'):  # UTF-8
            return format[:-1] + 's'
        elif format.endswith('U'):  # UTF-16
            return str(2 * int(format[:-1])) + 's'
        else:
            if format.startswith('>') or format.startswith('<'):
                return format
            else:
                return byte_order + format

    def decode_data(data, format):
        """Perform additional decoding step on top of struct.unpack"""
        if len(data) == 1:
            # Data is always a tuple or list
            data, = data
        if format.endswith('s'):
            return data.decode('latin1').strip('\x00').strip(' ')
        elif format.endswith('u'):
            return data.decode('utf-8').strip('\x00').strip(' ')
        elif format.endswith('U'):
            return data.decode('utf-16').strip('\x00').strip(' ')
        else:
            # We need to sanitize NaNs. This is because NaN == NaN returns
            # false. If NaNs show up in our metadata dictionaries, then
            # equality tests for those dictionaries will *always fail*. We
            # sanitize NaNs to Python `None`, which translates to `null` in
            # JSON.
            if type(data) is tuple or type(data) is list:
                return [None if isinstance(x, numbers.Number) and math.isnan(x) else x for x in data]
            else:
                return None if isinstance(data, numbers.Number) and math.isnan(data) else data

    local_context = AttrDict()
    total_size = 0
    for entry in structure_format:
        # Check if entry is a layout class (has from_stream method)
        if hasattr(entry, 'from_stream'):
            start_pos = stream_obj.tell()
            result = entry.from_stream(stream_obj, AttrDict({**local_context, **context}))
            total_size += stream_obj.tell() - start_pos
            if isinstance(result, dict):
                local_context.update(result)
            continue

        entry = list(entry)
        name, format = entry[:2]

        # Special formats
        if format == 't':
            strlen, = unpack(byte_order + 'H', _read_exactly(stream_obj, 2))
            data = _read_exactly(stream_obj, strlen).decode('ascii').strip('\x00')
            size = strlen + 2
        elif format == 'T':
            strlen, = unpack(byte_order + 'I', _read_exactly(stream_obj, 4))
            data = _read_exactly(stream_obj, strlen).decode('ascii').strip('\x00')
            size = strlen + 4
        else:
            native_format = mogrify_format(format)
            size = calcsize(native_format)
            data = decode_data(unpack(native_format, _read_exactly(stream_obj, size)), format)

        # Track size of data structure
        total_size += size

        for converter in entry[2:]:
            data = converter(data, AttrDict({**local_context, **context}), name=name,
                             file_offset=stream_obj.tell() - size)

        if name is not None:
            local_context[name] = data

    if return_size:
        return local_context, total_size
    else:
        return local_context


class Convert:
    """
    Field hook of a `BinaryStructure` that converts the decoded value.

    Parameters
    ----------
    fun : callable
        Called with the decoded value; returns the converted value.
    exception : Exception, optional
        If given, a failing conversion raises this exception class.
        (Default: None, the original exception propagates)
    """

    def __init__(self, fun, exception=None):
        self._fun = fun
        self._exception = exception

    def __call__(self, data, context, **kwargs):
        if self._exception is None:
            return self._fun(data)
        else:
            try:
                return self._fun(data)
            except Exception as exc:
                raise self._exception(f"Conversion of entry `{kwargs['name']}` at file offset {kwargs['file_offset']} "
                                      f"failed.") from exc


class Validate:
    """
    Field hook of a `BinaryStructure` that validates the decoded value.

    Parameters
    ----------
    value : object, callable or expression
        Expected value (equality check), or a callable/expression taking
        `(value, context)` that returns whether the value is valid. None
        disables the check.
    exception : Exception, optional
        Exception class raised on failure. (Default: ValidationError)
    """

    def __init__(self, value, exception=ValidationError):
        self._value = value
        self._exception = exception

    def __call__(self, data, context, **kwargs):
        if self._value is not None:
            # If a validator is given, then check the validity of this entry
            if callable(self._value):
                if not self._value(data, context):
                    raise self._exception(f"Structure entry `{kwargs['name']}` has invalid value '{data}' at file "
                                          f"offset {kwargs['file_offset']}.")
            else:
                if data != self._value:
                    raise self._exception(f"Structure entry `{kwargs['name']}` has invalid value '{data}' at file "
                                          f"offset {kwargs['file_offset']}. The expected value is '{self._value}'.")

        return data


class DebugOutput:
    """Field hook that prints the decoded value (for debugging layouts)."""

    def __init__(self, prefix='', context=False):
        self._prefix = prefix
        self._context = context

    def __call__(self, data, context, **kwargs):
        if self._context:
            print(f'{kwargs["file_offset"]}: {self._prefix}{kwargs["name"]} = {data}; context = {context}')
        else:
            print(f'{kwargs["file_offset"]}: {self._prefix}{kwargs["name"]} = {data}')
        return data


class LayoutWithNameBase:
    """Base class for file layout classes"""

    _name = None

    def name(self, context):
        if callable(self._name):
            return self._name(context)
        else:
            return self._name

    def to_dict(self):
        """
        Serialize this layout to the JSON representation defined by the
        format description contract (see
        `SurfaceTopography.IO.description`).
        """
        from .description import layout_to_dict
        return layout_to_dict(self)


class BinaryStructure(LayoutWithNameBase):
    def __init__(self, structure_format, byte_order='@', name=None):
        """
        Define a sequence of scalar fields in a binary stream.

        Parameters
        ----------
        structure_format : list of tuples
            List of tuples describing the sequence of entries in the binary
            stream. Each tuple consists of two entries
                (name, format)
            that give the name of the entry and the format, optionally
            followed by hooks (`Validate`, `Convert` or expressions). See
            :func:`decode` for the supported formats.
        byte_order : str, optional
            Byte order (see `struct.unpack`). Fields are unpacked
            individually, so '@' never inserts alignment padding.
            (Default: '@')
        name : str, optional
            Name of this structure. If None, the fields are merged into the
            enclosing context. (Default: None)
        """
        self._structure_format = structure_format
        self._byte_order = byte_order
        self._name = name

    def from_stream(self, stream_obj, context):
        """
        Decode stream into dictionary.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        decoded_data : dict
            Dictionary with decoded data entries.
        """
        local_context = decode(stream_obj, self._structure_format, byte_order=self._byte_order, context=context)
        name = self.name(context)
        if name is None:
            return local_context
        else:
            return {name: local_context}


def _array_size(shape, dtype):
    """
    Size in bytes of an array of the declared shape. Multiplies Python
    integers, which cannot overflow as NumPy's can; negative dimensions
    raise `CorruptFile`.
    """
    shape = [int(n) for n in np.atleast_1d(shape)]
    if any(n < 0 for n in shape):
        raise CorruptFile(f"An array declares a negative dimension: {shape}.")
    return math.prod(shape) * dtype.itemsize


class BinaryArray:
    def __init__(self, name, shape, dtype, conversion_fun=_identity, mask_fun=None):
        """
        Defines flat binary data to be read into a numpy array. Parsing the
        layout only records the position of the data and skips over it;
        the result is a lazy reader that reads the array when called with
        the stream.

        Parameters
        ----------
        name : str
            Name of the array.
        shape : tuple, callable or expression
            Shape of the array, or a callable/expression that takes the
            current context and returns it.
        dtype : numpy.dtype, callable or expression
            Data type of the array, or a callable/expression that takes the
            current context and returns it.
        conversion_fun : callable or expression, optional
            Converts the array after reading. This can be useful for example
            to change the data format or transpose the array. A callable
            receives the array as its first argument and can optionally
            accept the context dictionary as a second argument; an
            expression sees the array as `V` and the context as `C`.
            (Default: identity)
        mask_fun : callable, optional
            Called as `mask_fun(array, context)` before the conversion;
            returns a boolean mask that is true for undefined data points.
            (Default: None)
        """
        self._name = name
        self._shape = shape
        self._dtype = dtype
        self._conversion_fun = conversion_fun
        self._mask_fun = mask_fun

    def name(self, context):
        return self._name

    def from_stream(self, stream_obj, context):
        """
        Skip over data block and return reader for block.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        context : dict
            Context dictionary with file reader.
        """

        class ReaderProxy:
            def __init__(self, binary_array, data, file_pos):
                self._binary_array = binary_array
                self._data = data
                self._file_pos = file_pos

            def __call__(self, stream_obj):
                stream_obj.seek(self._file_pos)
                return self._binary_array.read(stream_obj, self._data)

        if callable(self._shape):
            shape = self._shape(context)
        else:
            shape = self._shape
        if callable(self._dtype):
            dtype = self._dtype(context)
        else:
            dtype = self._dtype

        file_pos = stream_obj.tell()

        nb_bytes = _array_size(shape, dtype)
        file_size = _file_size(stream_obj)
        if file_size is not None:
            check_stream_size(stream_obj, file_pos + nb_bytes, size=file_size)
        stream_obj.seek(nb_bytes, os.SEEK_CUR)

        return {self.name(context): ReaderProxy(self, context, file_pos)}

    def read(self, stream_obj, context):
        """
        Read data block into numpy array.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        data : numpy.ndarray
            Numpy array containing the data from the file.
        """
        if callable(self._shape):
            shape = self._shape(context)
        else:
            shape = self._shape
        if callable(self._dtype):
            dtype = self._dtype(context)
        else:
            dtype = self._dtype

        buffer = _read_exactly(stream_obj, _array_size(shape, dtype))
        arr = np.frombuffer(buffer, dtype=dtype).reshape(shape)
        if self._mask_fun is not None:
            arr = np.ma.masked_array(arr, mask=self._mask_fun(arr, context))
        if isinstance(self._conversion_fun, Expr):
            # Expressions always receive the parser context. Do not fall
            # through to the signature introspection below: operator
            # overloading on expression objects defeats `inspect.signature`
            # (its internals compare the object against `type`/`object`,
            # which builds an expression whose truth value raises), and the
            # resulting fallback would silently drop the context.
            return self._conversion_fun.evaluate(context, arr)
        try:
            nb_params = len(inspect.signature(self._conversion_fun).parameters)
        except (TypeError, ValueError):
            nb_params = 1
        if nb_params >= 2:
            return self._conversion_fun(arr, context)
        else:
            return self._conversion_fun(arr)


class RawBuffer:
    def __init__(self, name, size=None, lazy=True):
        """
        Defines a raw binary data block.

        Parameters
        ----------
        name : str
            Name of the data block.
        size : int, callable, or None
            Size of the data block in bytes. Can be:
            - An integer for fixed size
            - A callable that takes context and returns size
            - None to read size from context['_block_size'] (for TLV parsing)
        lazy : bool, optional
            If True, skip the data and return a lazy reader for deferred
            reading. If False, read the data immediately and store it as
            `{'_raw': <bytes>, '_size': <size>}`. (Default: True)
        """
        self._name = name
        self._size = size
        self._lazy = lazy

    def name(self, context):
        return self._name

    def _get_size(self, context):
        """Get the size from the configured source."""
        if self._size is None:
            return context.get('_block_size', 0)
        elif callable(self._size):
            return self._size(context)
        else:
            return self._size

    def from_stream(self, stream_obj, context):
        """
        Read or skip over data block.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        dict
            Dictionary with the data or a reader proxy.
        """
        size = self._get_size(context)
        name = self.name(context)

        if self._lazy:
            # Lazy loading - skip data and return proxy
            class ReaderProxy:
                def __init__(self, raw_buffer, data, file_pos):
                    self._raw_buffer = raw_buffer
                    self._data = data
                    self._file_pos = file_pos

                def __call__(self, stream_obj):
                    stream_obj.seek(self._file_pos)
                    return self._raw_buffer.read(stream_obj, self._data)

            file_pos = stream_obj.tell()
            stream_obj.seek(size, os.SEEK_CUR)
            return {name: ReaderProxy(self, context, file_pos)}
        else:
            # Immediate loading - read data now
            data = _read_exactly(stream_obj, size)
            return {name: {'_raw': data, '_size': size}}

    def read(self, stream_obj, context):
        """
        Read data block.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        buffer : bytes
            Buffer containing the raw data.
        """
        size = self._get_size(context)
        return _read_exactly(stream_obj, size)


class TextBuffer(LayoutWithNameBase):
    """
    Reads a text block from a binary stream.

    Parameters
    ----------
    name : str
        Name of the text entry.
    size : int, callable, or None
        Size of the text block in bytes. Can be:
        - An integer for fixed size
        - A callable that takes context and returns size
        - None to read size from context['_block_size'] (for TLV parsing)
    encoding : str, optional
        Text encoding. Undecodable bytes are replaced; leading and trailing
        NUL characters are stripped. (Default: 'ascii')
    """

    def __init__(self, name, size=None, encoding='ascii'):
        self._name = name
        self._size = size
        self._encoding = encoding

    def name(self, context):
        return self._name

    def _get_size(self, context):
        """Get the size from the configured source."""
        if self._size is None:
            return context.get('_block_size', 0)
        elif callable(self._size):
            return self._size(context)
        else:
            return self._size

    def from_stream(self, stream_obj, context):
        size = self._get_size(context)
        data = stream_obj.read(size)
        text = data.decode(self._encoding, errors='replace').strip('\x00')
        return {self.name(context): text}


class TextLine(LayoutWithNameBase):
    """
    Reads a single text line from a binary stream and stores its stripped
    content.

    Parameters
    ----------
    name : str
        Name of the entry in the result dictionary.
    encoding : str, optional
        Text encoding of the line. (Default: 'latin-1')
    """

    def __init__(self, name, encoding="latin-1"):
        self._name = name
        self._encoding = encoding

    def from_stream(self, stream_obj, context):
        line = stream_obj.readline().decode(self._encoding, errors="replace")
        return {self.name(context): line.strip()}


class TextHeader(LayoutWithNameBase):
    """
    Parses a line-oriented text header of `key <separator> value` entries
    from a binary stream.

    The header region is delimited either by an exact byte count (`size`),
    a terminator line (`terminator`), a terminating key (`stop_key`), or
    the end of the stream. In line-delimited mode, the stream is left
    positioned directly after the last consumed line, so binary data
    following the header can be read by subsequent layout nodes. (Line
    mode requires an ASCII-compatible encoding of the newline character;
    use `size` for encodings like UTF-16.)

    Parameters
    ----------
    name : str, optional
        Name of this structure in the result dictionary. If None, the
        parsed entries are merged into the enclosing context.
        (Default: None)
    encoding : str, optional
        Text encoding. Undecodable bytes are replaced. (Default: 'latin-1')
    separator : str, optional
        Separator between key and value. Ignored if `key_width` is set.
        (Default: '=')
    key_width : int, optional
        If set, the key is a fixed-width column of this many characters
        and the value is the remainder of the line. (Default: None)
    comment_prefixes : tuple of str, optional
        Lines starting with one of these prefixes are skipped. The check
        runs on the unstripped line, so ' ' skips indented lines.
        (Default: ())
    sections : str, optional
        If 'ini', lines of the form `[Name]` start a named section and
        subsequent entries are stored in a nested dictionary under that
        name. (Default: None)
    section_key : str, optional
        If set, each occurrence of this key starts a new record;
        subsequent entries (including this key) are stored in the record,
        and the records form a list stored under `sections_name`.
        (Default: None)
    sections_name : str, optional
        Name of the record list for `section_key`.
        (Default: 'sections')
    terminator : str, optional
        Exact (stripped) line that ends the header. The line is consumed
        but not stored. (Default: None)
    stop_key : str, optional
        Key whose entry ends the header. The entry is stored at the top
        level and consumed. (Default: None)
    size : int, callable or expression, optional
        Exact size of the header region in bytes. The whole region is
        consumed and parsed; unparseable content is skipped.
        (Default: None)
    converters : dict, optional
        Maps keys to callables (or expressions) that convert the value,
        e.g. `{'headersize': F.int(V)}`. (Default: None)
    strict : bool, optional
        If True, a non-empty line that is neither a comment, a section
        marker nor a key-value pair raises `CorruptFile`; if False, such
        lines are skipped. (Default: False)
    """

    def __init__(self, name=None, encoding="latin-1", separator="=",
                 key_width=None, comment_prefixes=(), sections=None,
                 section_key=None, sections_name="sections",
                 terminator=None, stop_key=None, size=None,
                 converters=None, strict=False):
        self._name = name
        self._encoding = encoding
        self._separator = separator
        self._key_width = key_width
        self._comment_prefixes = tuple(comment_prefixes)
        self._sections = sections
        self._section_key = section_key
        self._sections_name = sections_name
        self._terminator = terminator
        self._stop_key = stop_key
        self._size = size
        self._converters = {} if converters is None else converters
        self._strict = strict

    def _iter_lines(self, stream_obj, context):
        if self._size is not None:
            size = self._size(context) if callable(self._size) else self._size
            text = stream_obj.read(size).decode(
                self._encoding, errors="replace"
            )
            yield from text.split("\n")
        else:
            while True:
                raw = stream_obj.readline()
                if not raw:
                    return
                yield raw.decode(self._encoding, errors="replace")

    def _convert(self, key, value):
        converter = self._converters.get(key)
        if converter is None:
            return value
        if isinstance(converter, Expr):
            return converter.evaluate({}, value)
        return converter(value)

    def from_stream(self, stream_obj, context):
        result = AttrDict()
        records = []
        current = result
        for raw_line in self._iter_lines(stream_obj, context):
            line = raw_line.rstrip("\r\n")
            if any(line.startswith(p) for p in self._comment_prefixes):
                continue
            stripped = line.strip()
            if not stripped:
                continue
            if self._terminator is not None and stripped == self._terminator:
                break
            if (
                self._sections == "ini"
                and stripped.startswith("[")
                and stripped.endswith("]")
            ):
                section = AttrDict()
                result[stripped[1:-1]] = section
                current = section
                continue
            if self._key_width is not None:
                key = line[: self._key_width].strip()
                value = line[self._key_width:].strip()
            else:
                if self._separator not in stripped:
                    if self._strict:
                        raise CorruptFile(
                            f"Header line `{stripped}` is not a key-value "
                            f"pair."
                        )
                    continue
                key, value = stripped.split(self._separator, 1)
                key = key.strip()
                value = value.strip()
            value = self._convert(key, value)
            if self._stop_key is not None and key == self._stop_key:
                result[key] = value
                break
            if self._section_key is not None and key == self._section_key:
                current = AttrDict()
                records.append(current)
            current[key] = value
        if self._section_key is not None:
            result[self._sections_name] = records
        name = self.name(context)
        if name is None:
            return result
        else:
            return {name: result}


class _StoredArrayProxy:
    """Reader proxy around data that was already parsed at layout time."""

    def __init__(self, data):
        self._data = data

    def __call__(self, stream_obj):
        return self._data


class TextMatrix(LayoutWithNameBase):
    """
    Reads a matrix of whitespace-separated numbers from a text region of a
    binary stream.

    Reads lines until the number of values given by `shape` has been
    consumed; the values are parsed into a float64 array. Unlike
    `BinaryArray`, the values are parsed when the layout is executed (a
    text region cannot be skipped without scanning it); the result
    dictionary nevertheless holds a lazy-style reader proxy for
    consistency.

    Parameters
    ----------
    name : str
        Name of the array.
    shape : tuple, callable or expression
        Shape of the resulting array.
    encoding : str, optional
        Text encoding. (Default: 'ascii')
    bad_markers : tuple of str, optional
        Tokens marking invalid values, parsed as NaN. (Default: ('BAD',))
    conversion_fun : function or expression, optional
        Conversion applied to the parsed array, e.g. a transposition.
        (Default: identity)
    """

    def __init__(self, name, shape, encoding="ascii", bad_markers=("BAD",),
                 conversion_fun=_identity):
        self._name = name
        self._shape = shape
        self._encoding = encoding
        self._bad_markers = tuple(bad_markers)
        self._conversion_fun = conversion_fun

    def from_stream(self, stream_obj, context):
        shape = self._shape(context) if callable(self._shape) else self._shape
        nb_values = int(np.prod(shape))
        tokens = []
        while len(tokens) < nb_values:
            raw = stream_obj.readline()
            if not raw:
                raise CorruptFile(
                    f"End of stream after reading {len(tokens)} of "
                    f"{nb_values} values."
                )
            tokens += raw.decode(self._encoding, errors="replace").split()
        if len(tokens) > nb_values:
            raise CorruptFile(
                f"Data region contains more than the expected "
                f"{nb_values} values."
            )
        try:
            values = np.array(
                [
                    np.nan if token in self._bad_markers else float(token)
                    for token in tokens
                ]
            )
        except ValueError as exc:
            raise CorruptFile(
                "Data region contains a token that is not a number."
            ) from exc
        arr = values.reshape(shape)
        if isinstance(self._conversion_fun, Expr):
            arr = self._conversion_fun.evaluate(context, arr)
        else:
            arr = self._conversion_fun(arr)
        return {self.name(context): _StoredArrayProxy(arr)}


class TLVContainer(LayoutWithNameBase):
    """
    Reads TLV (Tag-Length-Value) encoded blocks from a binary stream.

    TLV format:
    - Tag: identifies the block type (uint16 by default)
    - Length: size of the data section
    - Value: the actual data

    Parameters
    ----------
    tag_map : dict
        Maps tag IDs to layout classes. Each layout class must have a
        `from_stream(stream_obj, context)` method. Special values:
        - None or missing: store raw bytes (but see `default`)
        - 'text': decode as ASCII text (leading and trailing NUL
          characters stripped)
        - Layout class instance: use that layout to parse
        The context passed to each entry's layout contains the previously
        parsed *named* entries of this container, so later entries can
        reference earlier ones (like within a `CompoundLayout`), e.g. for
        data-dependent array shapes.
    default : layout, optional
        Layout used for tags that are missing from `tag_map`, e.g.
        `Skip()` to skip unknown blocks without reading them. If None,
        unmapped tags store their raw bytes. Default: None.
    hex_tag_keys : bool, optional
        If True, entries are stored under hexadecimal string keys (e.g.
        '0x66') instead of integer tags. Use this when the parsed
        entries end up in reported metadata, which must survive a JSON
        round trip (JSON has no integer object keys). Default: False.
    name : str, optional
        Name for this container in the result dict. Default: None.
    tag_format : str, optional
        Format for tag field. Default: '<H' (uint16 LE).
    size_format : str, optional
        Format for size field. Default: '<Q' (uint64 LE).
        Use '<I' for uint32.
    count : int or callable, optional
        Number of TLV entries to read. If None, reads until end of
        container (requires knowing the container size). Default: None.
    container_size : int or callable, optional
        Total size of the container in bytes. Used when count is None
        to determine when to stop reading. Default: None.
    store_by_name : bool, optional
        If True, also store entries by their layout's name (if available)
        in addition to by tag ID. Default: True.
    entry_prefix_format : str, optional
        Format for a prefix field before each TLV entry. If set, this
        many bytes are read and skipped before each entry. Used for
        structures where each TLV entry is preceded by a size hint.
        Default: None (no prefix).
    """

    def __init__(self, tag_map, name=None, tag_format='<H', size_format='<Q',
                 count=None, container_size=None, store_by_name=True,
                 entry_prefix_format=None, default=None, hex_tag_keys=False):
        self._tag_map = tag_map
        self._name = name
        self._tag_format = tag_format
        self._size_format = size_format
        self._count = count
        self._container_size = container_size
        self._store_by_name = store_by_name
        self._entry_prefix_format = entry_prefix_format
        self._default = default
        self._hex_tag_keys = hex_tag_keys

    def name(self, context):
        return self._name

    def _read_header(self, stream_obj):
        """Read TLV header (tag + size) from stream."""
        tag_size = calcsize(self._tag_format)
        tag_data = stream_obj.read(tag_size)
        if len(tag_data) < tag_size:
            return None, None
        tag = unpack(self._tag_format, tag_data)[0]

        size_size = calcsize(self._size_format)
        size_data = stream_obj.read(size_size)
        if len(size_data) < size_size:
            return None, None
        size = unpack(self._size_format, size_data)[0]

        return tag, size

    def _parse_entry(self, stream_obj, tag, size, context):
        """Parse a single TLV entry based on its tag."""
        layout = self._tag_map.get(tag, self._default)

        if layout is None:
            # Unknown tag - store raw bytes
            return {'_raw': _read_exactly(stream_obj, size), '_size': size}, None

        if layout == 'text':
            # Text block shorthand
            data = _read_exactly(stream_obj, size)
            text = data.decode('ascii', errors='replace').strip('\x00')
            return text, None

        if isinstance(layout, TLVContainer):
            # Nested container - create context with size info
            nested_context = AttrDict({**context, '_container_size': size})
            # Override container_size for nested parsing
            old_size = layout._container_size
            layout._container_size = size
            result = layout.from_stream(stream_obj, nested_context)
            layout._container_size = old_size
            # Extract the inner dict if it was wrapped with a name
            layout_name = layout.name(context)
            if layout_name and layout_name in result:
                return result[layout_name], layout_name
            return result, layout_name

        if hasattr(layout, 'from_stream'):
            # Layout class with from_stream method
            # Create a sub-context with size information
            sub_context = AttrDict({**context, '_block_size': size})
            result = layout.from_stream(stream_obj, sub_context)
            layout_name = layout.name(context) if hasattr(layout, 'name') else None
            # Handle layouts that return {name: value}
            if layout_name and isinstance(result, dict) and layout_name in result:
                return result[layout_name], layout_name
            return result, layout_name

        # Fallback - store raw bytes
        return {'_raw': stream_obj.read(size), '_size': size}, None

    def from_stream(self, stream_obj, context):
        """
        Parse TLV entries from stream.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        dict
            Dictionary with parsed entries keyed by tag ID.
        """
        entries = {}
        # Previously parsed named entries, made visible to the layouts of
        # subsequent entries (like within a `CompoundLayout`)
        named_entries = AttrDict()
        start_pos = stream_obj.tell()

        # Determine how many entries to read
        count = self._count(context) if callable(self._count) else self._count
        container_size = (self._container_size(context)
                          if callable(self._container_size)
                          else self._container_size)

        entries_read = 0
        while True:
            # Check termination conditions
            if count is not None and entries_read >= count:
                break
            if container_size is not None:
                if stream_obj.tell() - start_pos >= container_size:
                    break

            # Skip entry prefix if configured (e.g., look-ahead size field)
            if self._entry_prefix_format is not None:
                prefix_size = calcsize(self._entry_prefix_format)
                stream_obj.seek(prefix_size, os.SEEK_CUR)

            # Read header
            tag, size = self._read_header(stream_obj)
            if tag is None or size is None:
                break

            # Bounds check for container
            if container_size is not None:
                if stream_obj.tell() + size > start_pos + container_size:
                    break

            # Parse entry
            entry, layout_name = self._parse_entry(
                stream_obj, tag, size, AttrDict({**context, **named_entries})
            )
            if layout_name:
                named_entries[layout_name] = entry

            # Store by tag ID
            tag_key = hex(tag) if self._hex_tag_keys else tag
            if tag_key in entries:
                if not isinstance(entries[tag_key], list):
                    entries[tag_key] = [entries[tag_key]]
                entries[tag_key].append(entry)
            else:
                entries[tag_key] = entry

            # Also store by name if available and enabled
            if self._store_by_name and layout_name:
                if layout_name in entries:
                    if not isinstance(entries[layout_name], list):
                        entries[layout_name] = [entries[layout_name]]
                    entries[layout_name].append(entry)
                else:
                    entries[layout_name] = entry

            entries_read += 1

        # Wrap in name if provided
        name = self.name(context)
        if name is not None:
            return {name: entries}
        return entries


class LayoutWithTrailingData(LayoutWithNameBase):
    """
    Layout that parses structured fields then stores remaining bytes as raw data.

    This is useful for TLV blocks that have a known header structure followed
    by variable-length data (e.g., compressed data blocks).

    Parameters
    ----------
    name : str
        Name for this block in the result dict.
    fields : list
        Field definitions for the header. Can include:
        - Tuples: (name, format) following struct module conventions
        - Layout classes: Objects with from_stream() method (like For)
    """

    def __init__(self, name, fields):
        self._name = name
        self._fields = fields

    def from_stream(self, stream_obj, context):
        block_size = context.get('_block_size', 0)

        # Parse fields (decode handles layout classes in fields)
        result, fields_size = decode(
            stream_obj, self._fields, byte_order='<', return_size=True,
            context=context
        )

        # Store remaining bytes as raw data
        remaining = block_size - fields_size
        if remaining > 0:
            result['_raw'] = stream_obj.read(remaining)

        name = self.name(context)
        if name:
            return {name: result}
        return result


class XMLStructure(LayoutWithNameBase):
    """
    Parses an XML document from a stream into a nested dictionary.

    Elements with children become attribute-accessible dictionaries keyed by
    tag name; leaf elements are reported as their text content.

    Parameters
    ----------
    name : str, optional
        Name of this structure in the result dictionary. If None, the parsed
        dictionary is merged into the enclosing context. (Default: None)
    converters : dict, optional
        Maps leaf tag names to callables or expressions (with the text as
        `V`) that convert the element's text content, e.g.
        `{'MeterPerPixel': F.float(V)}`. Attributes are ignored.
        (Default: None)
    """

    def __init__(self, name=None, converters=None):
        self._name = name
        self._converters = {} if converters is None else converters

    def _element_to_dict(self, element):
        if len(element) == 0:
            converter = self._converters.get(element.tag)
            if converter is not None:
                if isinstance(converter, Expr):
                    # Explicit dispatch: expressions receive the element
                    # text as the value, never as a (dict-typed) context
                    return converter.evaluate({}, element.text)
                return converter(element.text)
            return element.text
        return AttrDict(
            {child.tag: self._element_to_dict(child) for child in element}
        )

    def from_stream(self, stream_obj, context):
        root = ElementTree.parse(stream_obj).getroot()
        result = self._element_to_dict(root)
        name = self.name(context)
        if name is None:
            return result
        else:
            return {name: result}


class _ZipMemberProxy:
    """
    Wraps a lazy reader (e.g. a `BinaryArray` proxy) returned by a member
    layout of a `ZipContainer` such that calling it with the outer file
    stream transparently reopens the archive member.
    """

    def __init__(self, container, member_name, reader, context):
        self._container = container
        self._member_name = member_name
        self._reader = reader
        self._context = context

    def __call__(self, stream_obj):
        with open_zip(stream_obj) as zip_file:
            member_stream = self._container._open_member(
                zip_file, self._member_name, self._context
            )
            try:
                return self._reader(member_stream)
            finally:
                member_stream.close()


class ZipMemberLoop:
    """
    Entry of a `ZipContainer` that parses one archive member per element
    of a list, e.g. per-layer data files whose names come from previously
    parsed metadata. The member-name expression and the layout see the
    current element as `item` and its index as `item_index` in their
    context; the per-element results are collected into a list.

    Parameters
    ----------
    items : callable or expression
        Evaluated against the context (which contains the previously
        parsed members); must yield a list.
    member_name : callable or expression
        Name of the archive member to parse for the current element.
    structure : layout
        Layout used to parse each member.
    name : str
        Context name of the list of results.
    """

    def __init__(self, items, member_name, structure, name):
        self._items = items
        self._member_name = member_name
        self._structure = structure
        self._name = name


class ZipContainer(LayoutWithNameBase):
    """
    Interprets the stream as a ZIP archive and parses selected members of the
    archive, each with its own layout.

    Only members that are named in the layout are parsed; all other members
    of the archive are ignored. Lazy readers (e.g. `BinaryArray` proxies)
    returned by member layouts are wrapped such that calling them with the
    outer file stream transparently reopens the archive member. Note that the
    position of the stream is undefined after this container has been parsed.

    Parameters
    ----------
    members : list
        List describing the archive members to parse, processed in order.
        Each entry is one of

        - a tuple of two or three entries
              (member_name, layout[, optional])
          where `member_name` is the name of the file within the archive
          (a string, or an expression evaluated against the previously
          parsed members), `layout` is a layout class instance used to
          parse it, and `optional` indicates whether the member may be
          missing from the archive (or the name expression may evaluate
          to None). (Default for `optional`: False)
        - a `ZipMemberLoop`, parsing one member per element of a list
        - a layout node that does not read from the stream (e.g. `Check`
          or `Let`), executed against the previously parsed members
    name : str, optional
        Name of this structure in the result dictionary. If None, the
        parsed members are merged into the enclosing context.
        (Default: None)
    stream_filter : callable or expression, optional
        Callable with signature `stream_filter(stream_obj, context)` (or
        expression with the stream as `V`) that wraps the raw member
        stream, e.g. `F.zstd_reader(V)` for decompression. Note that the
        returned stream only needs to support reading and forward seeking.
        (Default: None)
    mismatch_error : Exception, optional
        Exception raised when the stream is not a ZIP archive or a
        required member is missing. Use `FileFormatMismatch` when the
        member is what identifies the format (e.g. `main.xml` of an
        X3P). (Default: CorruptFile)
    """

    def __init__(self, members, name=None, stream_filter=None,
                 mismatch_error=CorruptFile):
        self._members = members
        self._name = name
        self._stream_filter = stream_filter
        self._mismatch_error = mismatch_error

    def _open_member(self, zip_file, member_name, context):
        stream = zip_file.open(member_name, "r")
        if self._stream_filter is not None:
            stream = self._stream_filter(stream, context)
        return stream

    def _wrap_lazy_readers(self, value, member_name, context):
        if isinstance(value, dict):
            return type(value)(
                {
                    key: self._wrap_lazy_readers(v, member_name, context)
                    for key, v in value.items()
                }
            )
        elif isinstance(value, list):
            return [self._wrap_lazy_readers(v, member_name, context) for v in value]
        elif callable(value):
            return _ZipMemberProxy(self, member_name, value, context)
        else:
            return value

    def _parse_member(self, zip_file, member_names, member_name, layout,
                      member_context, outer_context):
        if member_name not in member_names:
            return None
        member_stream = self._open_member(zip_file, member_name, outer_context)
        try:
            result = layout.from_stream(member_stream, member_context)
        finally:
            member_stream.close()
        return self._wrap_lazy_readers(result, member_name, outer_context)

    def from_stream(self, stream_obj, context):
        local_context = AttrDict()

        def entry_context(**extra):
            return AttrDict(
                {**local_context, **extra, "__parent__": context}
            )

        try:
            with open_zip(stream_obj) as zip_file:
                member_names = set(zip_file.namelist())
                for entry in self._members:
                    if isinstance(entry, ZipMemberLoop):
                        # One member per element of a list
                        if callable(entry._items):
                            items = entry._items(entry_context())
                        else:
                            items = entry._items
                        results = []
                        for index, item in enumerate(items):
                            item_context = entry_context(
                                item=item, item_index=index
                            )
                            if callable(entry._member_name):
                                member_name = entry._member_name(item_context)
                            else:
                                member_name = entry._member_name
                            result = self._parse_member(
                                zip_file, member_names, member_name,
                                entry._structure, item_context, context,
                            )
                            if result is None:
                                raise CorruptFile(
                                    f"Archive member `{member_name}` is "
                                    f"missing."
                                )
                            results.append(result)
                        local_context[entry._name] = results
                        continue
                    elif hasattr(entry, "from_stream"):
                        # A layout node that does not read from the
                        # stream, e.g. `Check` or `Let`
                        local_context.update(
                            entry.from_stream(None, entry_context())
                        )
                        continue
                    member_name, layout = entry[:2]
                    optional = entry[2] if len(entry) > 2 else False
                    if callable(member_name):
                        member_name = member_name(entry_context())
                    if member_name is None:
                        # E.g. an absent optional link in the metadata
                        if optional:
                            continue
                        raise self._mismatch_error(
                            "The name of a required archive member is "
                            "undefined."
                        )
                    result = self._parse_member(
                        zip_file, member_names, member_name, layout,
                        entry_context(), context,
                    )
                    if result is None:
                        if optional:
                            continue
                        raise self._mismatch_error(
                            f"Archive member `{member_name}` is missing."
                        )
                    local_context.update(result)
        except BadZipFile as exc:
            raise self._mismatch_error(
                "Stream is not a valid ZIP archive."
            ) from exc
        name = self.name(context)
        if name is None:
            return local_context
        else:
            return {name: local_context}


def _sanitize_tag_value(value):
    """
    Map a TIFF tag value to the JSON-compatible value model of the format
    description contract. Returns None for values that must not surface
    into reported metadata (bulk byte blobs, arrays); enum values become
    `[name, value]` pairs.
    """
    import enum

    if isinstance(value, enum.Enum):
        return [value.name, value.value]
    elif isinstance(value, (bool, int, float, str)) or value is None:
        return value
    elif isinstance(value, (tuple, list)):
        sanitized = [_sanitize_tag_value(v) for v in value]
        return [v for v in sanitized if v is not None]
    elif isinstance(value, dict):
        # E.g. a parsed Exif IFD
        return {
            str(key): sanitized
            for key, sanitized in (
                (key, _sanitize_tag_value(v)) for key, v in value.items()
            )
            if sanitized is not None
        }
    else:
        # Bulk data (bytes, arrays) and unknown objects are not metadata
        return None


class _TIFFPageProxy:
    """Lazy reader materializing the raster image of a TIFF page."""

    def __init__(self, page_index, conversion_fun, context):
        self._page_index = page_index
        self._conversion_fun = conversion_fun
        self._context = context

    def __call__(self, stream_obj):
        from tifffile import TiffFile

        with TiffFile(stream_obj) as tiff_file:
            page = tiff_file.pages[self._page_index]
            # tifffile raises a generic ValueError if the image data lies
            # (partly) beyond the end of a truncated file
            end_of_data = max((offset + count for offset, count in zip(page.dataoffsets, page.databytecounts)),
                              default=0)
            check_stream_size(stream_obj, end_of_data)
            arr = page.asarray()
        if isinstance(self._conversion_fun, Expr):
            return self._conversion_fun.evaluate(self._context, arr)
        return self._conversion_fun(arr)


class _TIFFTagProxy:
    """
    Wraps a lazy reader returned by a tag layout of a `TIFFContainer`
    such that calling it with the outer file stream transparently
    re-reads the tag's byte value.
    """

    def __init__(self, page_index, tag_code, reader):
        self._page_index = page_index
        self._tag_code = tag_code
        self._reader = reader

    def __call__(self, stream_obj):
        import io

        from tifffile import TiffFile

        with TiffFile(stream_obj) as tiff_file:
            value = (
                tiff_file.pages[self._page_index].tags[self._tag_code].value
            )
        return self._reader(io.BytesIO(value))


class TIFFContainer(LayoutWithNameBase):
    """
    Interprets the stream as a TIFF file and reports its pages.

    The result contains a list `pages`; each page is a record with

    - `index`: the page index,
    - `shape`: the shape of the page's raster image,
    - `tags`: the page's tag values, keyed by the standard tag name, by
      the name from `tag_names`, or by the hexadecimal tag code (e.g.
      '0x8050') for unknown private tags. Values follow the contract's
      value model (enums become `[name, value]` pairs; byte blobs and
      arrays are omitted),
    - `image`: a lazy reader materializing the page's raster image,
    - one list per `tag_groups` entry (see below), and
    - the results of `tag_layouts` (see below).

    Parameters
    ----------
    name : str, optional
        Name of this structure in the result dictionary. If None, the
        `pages` list is merged into the enclosing context.
        (Default: None)
    tag_names : dict, optional
        Maps numeric tag codes of private tags to names, e.g.
        `{0x8000: 'FileFormatVersion'}`. (Default: None)
    tag_groups : dict, optional
        Repeating private-tag blocks, mapping a group name to
        `{'first': <code>, 'stride': <code stride>, 'names': {<offset>:
        <name>}}`. Tags with code `first + i * stride + offset` are
        collected into the i-th record of the group's list.
        (Default: None)
    tag_layouts : dict, optional
        Maps numeric tag codes to layouts that parse the tag's byte
        value, in declaration order; the results are merged into the
        page record, and lazy readers within them re-read the tag on
        demand. Use this for vendor headers and rasters stored in
        private tags. (Default: None)
    image_conversion : function or expression, optional
        Conversion applied to page raster images, e.g. a transposition.
        (Default: identity)
    """

    def __init__(self, name=None, tag_names=None, tag_groups=None,
                 tag_layouts=None, image_conversion=_identity):
        self._name = name
        self._tag_names = {} if tag_names is None else tag_names
        self._tag_groups = {} if tag_groups is None else tag_groups
        self._tag_layouts = {} if tag_layouts is None else tag_layouts
        self._image_conversion = image_conversion

    def _wrap_lazy_readers(self, value, page_index, tag_code):
        if isinstance(value, dict):
            return type(value)(
                {
                    key: self._wrap_lazy_readers(v, page_index, tag_code)
                    for key, v in value.items()
                }
            )
        elif isinstance(value, list):
            return [
                self._wrap_lazy_readers(v, page_index, tag_code)
                for v in value
            ]
        elif callable(value):
            return _TIFFTagProxy(page_index, tag_code, value)
        else:
            return value

    def _assign_tag(self, record, groups, code, tag):
        """Store a tag value into the page record or a tag group."""
        value = _sanitize_tag_value(tag.value)
        if value is None:
            return
        if code in self._tag_names:
            record.tags[self._tag_names[code]] = value
            return
        for group_name, group in self._tag_groups.items():
            offset = code - group["first"]
            if offset >= 0 and offset % group["stride"] in group["names"]:
                index = offset // group["stride"]
                records = groups[group_name]
                while len(records) <= index:
                    records.append(AttrDict())
                records[index][
                    group["names"][offset % group["stride"]]
                ] = value
                return
        if tag.name != str(code):
            # A standard tag known to the TIFF library
            record.tags[tag.name] = value
        else:
            record.tags[hex(code)] = value

    def _parse_page(self, page_index, page, context):
        import io

        record = AttrDict(
            {
                "index": page_index,
                "shape": list(page.shape),
                "tags": AttrDict(),
            }
        )
        groups = {group_name: [] for group_name in self._tag_groups}
        for code, tag in page.tags.items():
            self._assign_tag(record, groups, code, tag)
        record.update(groups)
        record["image"] = _TIFFPageProxy(
            page_index,
            self._image_conversion,
            AttrDict({**record, "__parent__": context}),
        )
        for code, layout in self._tag_layouts.items():
            if code not in page.tags:
                continue
            result = layout.from_stream(
                io.BytesIO(page.tags[code].value),
                AttrDict({**record, "__parent__": context}),
            )
            record.update(
                self._wrap_lazy_readers(result, page_index, code)
            )
        return record

    def from_stream(self, stream_obj, context):
        from tifffile import TiffFile, TiffFileError

        try:
            with TiffFile(stream_obj) as tiff_file:
                pages = [
                    self._parse_page(page_index, page, context)
                    for page_index, page in enumerate(tiff_file.pages)
                ]
        except TiffFileError as exc:
            raise FileFormatMismatch("This is not a TIFF file.") from exc
        local_context = AttrDict({"pages": pages})
        name = self.name(context)
        if name is None:
            return local_context
        else:
            return {name: local_context}


class ZlibBlockChain(LayoutWithNameBase):
    """
    Reads a chain of sequential zlib-compressed blocks from a binary stream.

    This class is designed for file formats that store height data as a
    series of zlib-compressed blocks with a fixed prefix structure. The
    blocks are stored sequentially in the file and can be chained together
    using the compressed_size field in each prefix. The blocks are
    decompressed when the layout is parsed (not lazily).

    Block structure:
    ```
    [prefix][zlib data][prefix][zlib data]...
    ```

    Default prefix format (16 bytes):
    - Bytes 0-7:  uint64 LE - element_offset (for logical ordering)
    - Bytes 8-11: uint32 LE - elements_per_block
    - Bytes 12-15: uint32 LE - compressed_size

    The class scans for the first zlib block by looking for the zlib magic
    byte (0x78), then chains through all subsequent blocks using the
    compressed_size field.

    Parameters
    ----------
    name : str
        Name for the parsed result in the context dictionary.
    prefix_format : str, optional
        Struct format for the block prefix. Default: '<QII' (uint64 + 2*uint32).
        The last field must be the compressed_size.
    min_decompressed_size : int, optional
        Minimum decompressed size to consider a valid block. This filters
        out false positive zlib matches. Default: 1000.

    Examples
    --------
    >>> layout = ZlibBlockChain('height_blocks')
    >>> result = layout.from_stream(stream, {})
    >>> blocks = result['height_blocks']
    >>> for block in blocks:
    ...     elem_offset = block['elem_offset']
    ...     data = block['data']  # decompressed bytes
    """

    # Valid zlib compression level markers
    ZLIB_COMPRESSION_LEVELS = [0x01, 0x5E, 0x9C, 0xDA]

    def __init__(self, name, prefix_format='<QII', min_decompressed_size=1000):
        self._name = name
        self._prefix_format = prefix_format
        self._prefix_size = struct.calcsize(prefix_format)
        self._min_decompressed_size = min_decompressed_size

    def from_stream(self, stream_obj, context):
        """
        Parse zlib-compressed blocks from stream.

        Parameters
        ----------
        stream_obj : stream-like object
            Binary stream to decode.
        context : dict
            Dictionary with data that has been decoded at this point.

        Returns
        -------
        dict
            Dictionary with {name: list of block dicts}, where each block
            dict contains 'elem_offset', 'elem_per_block', and 'data' keys.
        """
        data = stream_obj.read()
        blocks = self._find_and_chain_blocks(data)
        return {self._name: blocks}

    def _find_first_zlib(self, data):
        """
        Scan for the first valid zlib block.

        Parameters
        ----------
        data : bytes
            Raw data to search.

        Returns
        -------
        int or None
            Position of the first zlib stream, or None if not found.
        """
        # Need at least prefix + 2 bytes for zlib header
        for i in range(self._prefix_size, len(data) - 2):
            # Check for zlib magic byte (0x78)
            if data[i] == 0x78 and data[i + 1] in self.ZLIB_COMPRESSION_LEVELS:
                # Verify there's a valid prefix before this position
                prefix = data[i - self._prefix_size:i]
                prefix_values = struct.unpack(self._prefix_format, prefix)
                comp_size = prefix_values[-1]  # Last field is compressed_size

                # Sanity check on compressed size
                if 0 < comp_size < 10000000:
                    try:
                        decompressed = zlib_decompress(
                            data[i:i + comp_size], max_decompressed_size()
                        )
                        if len(decompressed) >= self._min_decompressed_size:
                            return i
                    except zlib.error:
                        pass
        return None

    def _find_and_chain_blocks(self, data):
        """
        Find the first zlib block, then chain through all blocks.

        Parameters
        ----------
        data : bytes
            Raw data containing the blocks.

        Returns
        -------
        list of dict
            List of block dictionaries, each containing:
            - 'elem_offset': element offset for logical ordering
            - 'elem_per_block': number of elements in this block
            - 'data': decompressed data bytes
        """
        first_zlib = self._find_first_zlib(data)
        if first_zlib is None:
            return []

        # All blocks together may decompress to at most this many bytes
        remaining = max_decompressed_size()
        blocks = []
        pos = first_zlib - self._prefix_size  # Start at first prefix

        while pos < len(data) - self._prefix_size:
            # Read prefix
            prefix = data[pos:pos + self._prefix_size]
            prefix_values = struct.unpack(self._prefix_format, prefix)

            # Default prefix format is <QII: elem_offset, elem_per_block, comp_size
            elem_offset = prefix_values[0]
            elem_per_block = prefix_values[1] if len(prefix_values) > 2 else 0
            comp_size = prefix_values[-1]

            # Check for end of blocks
            if comp_size == 0 or pos + self._prefix_size + comp_size > len(data):
                break

            # Decompress block
            zlib_start = pos + self._prefix_size
            try:
                decompressed = zlib_decompress(
                    data[zlib_start:zlib_start + comp_size], remaining
                )
                remaining -= len(decompressed)
                blocks.append({
                    'elem_offset': elem_offset,
                    'elem_per_block': elem_per_block,
                    'data': decompressed
                })
            except zlib.error:
                break

            # Move to next prefix
            pos = zlib_start + comp_size

        return blocks
