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
XML in measurement files must not have a document type declaration (DTD),
whose entity and attribute-list declarations could expand to huge documents
or read other files: every XML parser of the readers refuses it with
`ForbiddenXMLFeature`, without expanding or reading anything, and format
detection reports it instead of trying other readers.

There are two kinds of tests:

- Parser tests call the three XML helpers, or the part of a reader that
  parses XML, directly, with every document below.
- Whole-file tests open an example file whose XML is replaced, with the
  reader and through format detection, to show that the refusal reaches
  the caller. There is one for each route by which readers reach a parser:
  X3P (`XMLStructure` in declarative descriptions), ZAG (a container
  reader), Mitutoyo (openpyxl, after `refuse_dtd` checks every part of the
  workbook), OIR (xmltodict in a hand-written reader) and LEXT
  (`parse_xml` in declarative descriptions). MNT is tested at the parser
  level only.
"""

import io
import re
import struct
import tracemalloc
import zipfile

import pytest

from SurfaceTopography.Container.IO import ZAGReader, read_container
from SurfaceTopography.Exceptions import ForbiddenXMLFeature
from SurfaceTopography.IO import (LEXTReader, MitutoyoReader, MNTReader, OIRReader,
                                  X3PReader, open_topography)
from SurfaceTopography.IO.binary import XMLStructure
from SurfaceTopography.IO.common import parse_xml_dict, parse_xml_element, refuse_dtd
from SurfaceTopography.IO.expr import _FUNCTIONS
from SurfaceTopography.IO.OIR import XML as OIR_XML

# Nine levels of ten references each: 10^9 characters if expanded
ENTITY_EXPANSION = (
    '<?xml version="1.0"?><!DOCTYPE l [<!ENTITY a "aaaaaaaaaa">'
    + "".join(f'<!ENTITY {n} "{("&" + p + ";") * 10}">'
              for p, n in zip("abcdefgh", "bcdefghi"))
    + "]><l>&i;</l>"
)
# An entity whose value is read from a file
EXTERNAL_ENTITY = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE l [<!ENTITY x SYSTEM "file:///etc/hostname">]><l>&x;</l>'
)
# No entity, but every <e/> gets a copy of a 20 kB attribute default:
# 40 MB from 28 kB
ATTRIBUTE_DEFAULTS = (
    '<?xml version="1.0"?>'
    f'<!DOCTYPE l [<!ATTLIST e a CDATA "{"z" * 20000}">]>'
    "<l>" + "<e/>" * 2000 + "</l>"
)
# An entity defined only in an external DTD (not fetched)
EXTERNAL_DTD = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE l SYSTEM "http://127.0.0.1:9/x.dtd"><l>&y;</l>'
)
# A document type declaration without declarations
BARE_DOCTYPE = '<?xml version="1.0"?><!DOCTYPE l><l>text</l>'
DOCUMENTS = pytest.mark.parametrize(
    "document",
    [ENTITY_EXPANSION, EXTERNAL_ENTITY, ATTRIBUTE_DEFAULTS, EXTERNAL_DTD,
     BARE_DOCTYPE],
    ids=["entity expansion", "external entity", "attribute defaults",
         "external DTD", "bare DOCTYPE"])


def _refuses(function, limit=16 * 1024**2):
    """Assert that `function` raises `ForbiddenXMLFeature` while allocating
    less than `limit` bytes (an expanded document would take about 1 GB)."""
    tracemalloc.start()
    try:
        with pytest.raises(ForbiddenXMLFeature):
            function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < limit


# Parser tests


@DOCUMENTS
def test_xml_structure(document):
    _refuses(lambda: XMLStructure(name="x").from_stream(
        io.BytesIO(document.encode()), {}))


@DOCUMENTS
def test_oir_xml(document):
    _refuses(lambda: OIR_XML(document, {}, name="x", file_offset=0))


@DOCUMENTS
def test_parse_xml_expression(document):
    _refuses(lambda: _FUNCTIONS["parse_xml"](document))


@DOCUMENTS
def test_mnt_software_metadata(document):
    # MFC string: Unicode marker, length as 0xFF + uint16, UTF-16 text
    text = document.encode("utf-16-le")
    header = b"\xff\xfe\xff\xff" + struct.pack("<H", len(document)) + text
    _refuses(lambda: MNTReader._software_metadata({}, header))


@DOCUMENTS
def test_refuse_dtd(document):
    _refuses(lambda: refuse_dtd(io.BytesIO(document.encode())))


def test_refuse_dtd_accepts_xml_without_one():
    # A valid document without a DTD: a root element holding 1 MB of text.
    # It is accepted after reading, in 64-byte pieces, only up to the root
    # element's start tag, since a DTD can only come before it
    document = io.BytesIO(b'<?xml version="1.0"?><l>' + b"x" * 10**6 + b"</l>")
    refuse_dtd(document, chunk_size=64)
    assert document.tell() < 1000


def test_refuse_dtd_ignores_data_that_is_not_xml():
    # The first bytes of a PNG image, like a picture inside a workbook: not
    # XML, so left to whatever reads it
    refuse_dtd(io.BytesIO(b"\x89PNG\r\n\x1a\n"))


def test_escapes_without_a_dtd_still_parse():
    # Predefined and numeric character references need no DTD
    document = '<?xml version="1.0"?><l a="&amp;&quot;">&lt;&#65;&#x42;</l>'
    root = parse_xml_element(document)
    assert root.get("a") == '&"'
    assert root.text == "<AB"
    assert parse_xml_dict(document) == {"l": {"@a": '&"', "#text": "<AB"}}


# Whole-file tests


def _x3p(file_format_examples, tmp_path, document):
    """The X3P example with its main.xml replaced by `document`."""
    source = zipfile.ZipFile(f"{file_format_examples}/x3p-1.x3p")
    path = tmp_path / "entities.x3p"
    with zipfile.ZipFile(path, "w") as z:
        for info in source.infolist():
            data = source.read(info.filename)
            z.writestr(info, document.encode()
                       if info.filename == "main.xml" else data)
    return str(path)


@DOCUMENTS
def test_x3p(file_format_examples, tmp_path, document):
    path = _x3p(file_format_examples, tmp_path, document)
    _refuses(lambda: X3PReader(path))


@DOCUMENTS
def test_format_detection_reports_it(file_format_examples, tmp_path,
                                     document):
    path = _x3p(file_format_examples, tmp_path, document)
    _refuses(lambda: open_topography(path))


def test_parallel_format_detection_reports_it(file_format_examples, tmp_path):
    # With more than one process, readers without parallel reading (X3P)
    # are skipped, then tried once more only to name the format
    class Communicator:
        size = 2

    path = _x3p(file_format_examples, tmp_path, BARE_DOCTYPE)
    _refuses(lambda: open_topography(path, communicator=Communicator()))


def _zag(tmp_path, document):
    """A ZAG container whose inventory is `document`."""
    buf = io.BytesIO()
    thumbnail = b"BM" + bytes(62)
    buf.write(b"KPK0" + struct.pack("<L", len(thumbnail)) + thumbnail)
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(ZAGReader._INVENTORY_UUID, document)
    path = tmp_path / "entities.zag"
    path.write_bytes(buf.getvalue())
    return str(path)


@DOCUMENTS
def test_zag(tmp_path, document):
    path = _zag(tmp_path, document)
    _refuses(lambda: ZAGReader(path))


@DOCUMENTS
def test_container_detection_reports_it(tmp_path, document):
    path = _zag(tmp_path, document)
    _refuses(lambda: read_container(path))


def _xlsx(file_format_examples, tmp_path, document,
          part="xl/workbook.xml"):
    """The Mitutoyo example with `part` replaced by `document`."""
    path = tmp_path / "mitutoyo.xlsx"
    with zipfile.ZipFile(f"{file_format_examples}/mitutoyo_mock.xlsx") as source, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == part:
                data = document.encode()
            target.writestr(info.filename, data)
    return str(path)


# openpyxl parses xlsx files itself. With defusedxml it refuses entities, but
# not a DTD without them, such as attribute defaults; the reader refuses DTDs
# in every part before openpyxl parses it. The workbook and the styles are
# read whole, the worksheets streamed
PARTS = pytest.mark.parametrize(
    "part", ["xl/workbook.xml", "xl/styles.xml", "xl/worksheets/sheet2.xml"],
    ids=["workbook", "styles", "worksheet"])


@DOCUMENTS
@PARTS
def test_mitutoyo(file_format_examples, tmp_path, document, part):
    path = _xlsx(file_format_examples, tmp_path, document, part)
    _refuses(lambda: MitutoyoReader(path))


@DOCUMENTS
def test_mitutoyo_format_detection_reports_it(file_format_examples, tmp_path,
                                              document):
    path = _xlsx(file_format_examples, tmp_path, document)
    _refuses(lambda: open_topography(path))


def test_mitutoyo_needs_defusedxml(file_format_examples, monkeypatch):
    # openpyxl parses with the standard library if OPENPYXL_DEFUSEDXML=False
    import openpyxl

    monkeypatch.setattr(openpyxl, "DEFUSEDXML", False)
    with pytest.raises(RuntimeError, match="defusedxml"):
        MitutoyoReader(f"{file_format_examples}/mitutoyo_mock.xlsx")


def _replace_xml(file_format_examples, tmp_path, name, pattern, document):
    """The example `name` with every XML document matching `pattern`
    replaced by `document`, padded with spaces to the same length, so that
    no offset in the file changes."""
    data = bytearray(open(f"{file_format_examples}/{name}", "rb").read())
    matches = list(re.finditer(pattern, bytes(data), re.DOTALL))
    assert matches
    for match in matches:
        start, end = match.span()
        replacement = document.encode()
        assert len(replacement) <= end - start
        data[start:end] = replacement + b" " * (end - start - len(replacement))
    path = tmp_path / name
    path.write_bytes(bytes(data))
    return str(path)


# The two documents with entities, for the OIR and LEXT tests below
ENTITIES = pytest.mark.parametrize(
    "document", [ENTITY_EXPANSION, EXTERNAL_ENTITY],
    ids=["entity expansion", "external entity"])

# XML parsed with xmltodict, inside binary files
OIR_PROPERTIES = (rb'<\?xml version="1.0" encoding="ASCII"\?>\r\n'
                  rb"<lsmimage:imageProperties.*?</lsmimage:imageProperties>")
LEXT_TAGS = (rb'<\?xml version="1.0" encoding="utf-16"\?>\r\n'
             rb"<TiffTagDescData.*?</TiffTagDescData>")


@ENTITIES
def test_oir(file_format_examples, tmp_path, document):
    path = _replace_xml(file_format_examples, tmp_path, "oir-1.oir",
                        OIR_PROPERTIES, document)
    _refuses(lambda: OIRReader(path))
    _refuses(lambda: open_topography(path))


@ENTITIES
def test_lext(file_format_examples, tmp_path, document):
    # The reader recognises its metadata by the root element
    document = document.replace("<l>", "<TiffTagDescData>").replace(
        "</l>", "</TiffTagDescData>")
    path = _replace_xml(file_format_examples, tmp_path, "lext-1.lext",
                        LEXT_TAGS, document)
    _refuses(lambda: LEXTReader(path))
    # Format detection reads the TIFF pages with other readers first: 42 MiB
    # for the valid example
    _refuses(lambda: open_topography(path), limit=64 * 1024**2)
