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

import os

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only
from numpy.testing import assert_allclose

from SurfaceTopography import open_topography, read_topography
from SurfaceTopography.Exceptions import MetadataAlreadyFixedByFile
from SurfaceTopography.NonuniformLineScan import NonuniformLineScan

from .test_io import binary_example_file_list, text_example_file_list

pytestmark = serial_only

_EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "file_format_examples")


@pytest.mark.parametrize("fn", text_example_file_list + binary_example_file_list)
def test_file_metadata_is_preferred_over_arguments(fn):
    """Every reader reports in its channels exactly the metadata `topography()`
    refuses as an argument, so the arguments are used where the file lacks
    them and dropped where it has them."""
    channel = open_topography(fn).default_channel
    topography = read_topography(
        fn,
        physical_sizes=(1.5,) * channel.dim,
        unit="mm",
        height_scale_factor=3.0,
        prefer_file_metadata=True,
    )
    if channel.physical_sizes is not None:
        assert_allclose(topography.physical_sizes, channel.physical_sizes)
    elif channel.is_uniform is not False:
        assert_allclose(topography.physical_sizes, (1.5,) * channel.dim)
    if channel.unit is None:
        assert topography.unit == "mm"
    else:
        assert topography.unit == channel.unit


def _write_matrix(tmp_path, heights):
    fn = os.path.join(tmp_path, "heights.txt")
    np.savetxt(fn, heights)
    return fn


def test_arguments_fill_in_a_file_without_metadata(tmp_path):
    fn = _write_matrix(tmp_path, np.arange(12.0).reshape(3, 4))
    assert open_topography(fn).default_channel.physical_sizes is None

    topography = read_topography(
        fn, physical_sizes=(4.0, 3.0), unit="um", height_scale_factor=2.0,
        prefer_file_metadata=True,
    )

    as_read = read_topography(
        fn, physical_sizes=(4.0, 3.0), unit="um", height_scale_factor=2.0
    )
    assert topography.physical_sizes == (4.0, 3.0)
    assert topography.unit == as_read.unit
    assert_allclose(topography.heights(), as_read.heights())


def test_missing_physical_sizes_still_raise(tmp_path):
    fn = _write_matrix(tmp_path, np.ones((3, 4)))
    with pytest.raises(ValueError, match="physical_sizes"):
        read_topography(fn, unit="um", prefer_file_metadata=True)


def test_without_the_option_file_metadata_still_raises():
    fn = os.path.join(_EXAMPLES, "datx-1.datx")
    assert open_topography(fn).default_channel.physical_sizes is not None
    with pytest.raises(MetadataAlreadyFixedByFile):
        read_topography(fn, physical_sizes=(1.0, 1.0))


def test_nonuniform_netcdf_ignores_physical_sizes(tmp_path):
    """The NetCDF reader reports no size for nonuniform data and refuses
    one."""
    fn = os.path.join(tmp_path, "line.nc")
    NonuniformLineScan([0.0, 0.5, 2.0], [1.0, 2.0, 0.0], unit="um").to_netcdf(fn)
    assert open_topography(fn).default_channel.physical_sizes is None

    topography = read_topography(
        fn, physical_sizes=(7.0,), unit="mm", prefer_file_metadata=True
    )

    assert not topography.is_uniform
    assert_allclose(topography.positions(), [0.0, 0.5, 2.0])
    assert topography.unit == "µm"


def test_reads_from_an_opened_reader_and_leaves_it_open(tmp_path):
    fn = _write_matrix(tmp_path, np.arange(12.0).reshape(3, 4))
    reader = open_topography(fn)

    first = read_topography(reader, physical_sizes=(4.0, 3.0))
    second = read_topography(reader, physical_sizes=(4.0, 3.0))

    assert_allclose(first.heights(), second.heights())
    assert_allclose(
        first.heights(), read_topography(fn, physical_sizes=(4.0, 3.0)).heights()
    )


@pytest.mark.parametrize("kwargs", [{"format": "asc"}, {"communicator": object()}])
def test_opening_arguments_are_refused_with_a_reader(tmp_path, kwargs):
    reader = open_topography(_write_matrix(tmp_path, np.ones((3, 4))))
    with pytest.raises(ValueError):
        read_topography(reader, physical_sizes=(1.0, 1.0), **kwargs)


@pytest.mark.parametrize("name", ["datx-1.datx", "ibw-1.ibw", "opdx-1.opdx"])
def test_given_instrument_replaces_the_files(name):
    fn = os.path.join(_EXAMPLES, name)
    assert "instrument" in read_topography(fn).info
    instrument = {
        "name": "AFM",
        "parameters": {"tip_radius": {"value": 10, "unit": "nm"}},
    }

    topography = read_topography(fn, info={"instrument": instrument})

    assert topography.info["instrument"] == instrument
