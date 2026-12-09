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
Importing SurfaceTopography, and detecting a file's format, load the libraries
of a file format or analysis only when they are used.
"""

import json
import os
import subprocess
import sys

import pytest

from SurfaceTopography.IO import (
    IBWReader,
    MagicMatch,
    MatReader,
    MitutoyoReader,
    NMMReader,
)
from SurfaceTopography.IO import MAGIC_BUFFER_SIZE

# Loaded only by the readers, writers and analyses that need them
DEFERRED = [
    "pandas",
    "openpyxl",
    "h5py",
    "igor2",
    "requests",
    "matplotlib",
    "PIL",
    "scipy.integrate",
    "scipy.interpolate",
    "scipy.signal",
    "scipy.stats",
]


def _loaded_after(code):
    """Modules of `DEFERRED` that are loaded after running `code` in a fresh
    interpreter."""
    script = f"""
import json, sys
{code}
print(json.dumps([m for m in {DEFERRED!r} if m in sys.modules]))
"""
    out = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    ).stdout
    return json.loads(out.splitlines()[-1])


def test_import_loads_no_deferred_library():
    assert _loaded_after("import SurfaceTopography") == []


@pytest.mark.parametrize(
    "filename", ["di-1.di", "opdx-1.opdx", "sur-1.sur", "x3p-1.x3p", "mat-1.mat"]
)
def test_detection_loads_no_deferred_library(file_format_examples, filename):
    path = os.path.join(file_format_examples, filename)
    code = f"from SurfaceTopography.IO import detect_format; detect_format({path!r})"
    assert _loaded_after(code) == []


def _magic(file_format_examples, filename):
    with open(os.path.join(file_format_examples, filename), "rb") as f:
        return f.read(MAGIC_BUFFER_SIZE)


@pytest.mark.parametrize(
    "reader, own",
    [
        (MatReader, "mat-1.mat"),
        (MitutoyoReader, "mitutoyo_mock.xlsx"),
        (NMMReader, "nmm-1.zip"),
        (IBWReader, "ibw-1.ibw"),
    ],
)
def test_can_read(file_format_examples, reader, own):
    assert reader.can_read(_magic(file_format_examples, own)) != MagicMatch.NO
    # Files of other formats are ruled out from their first bytes (but not
    # other ZIP archives, such as X3P, by the readers of ZIP-based formats)
    for other in ["di-1.di", "opdx-1.opdx", "sur-1.sur"]:
        assert reader.can_read(_magic(file_format_examples, other)) == MagicMatch.NO, other


def test_can_read_short_buffer():
    for reader in [MatReader, MitutoyoReader, NMMReader, IBWReader]:
        assert reader.can_read(b"") == MagicMatch.MAYBE
