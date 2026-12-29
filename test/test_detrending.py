#
# Copyright 2016, 2018-2020, 2024 Lars Pastewka
#           2019 Antoine Sanner
#           2019 Michael Röttger
#           2015-2016 Till Junge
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
"""
Polynomial fits and detrending of topographies, which are computed block by
block
"""

import tracemalloc

import numpy as np
import pytest
from NuMPI import MPI

from SurfaceTopography import Topography
from SurfaceTopography.Uniform import Detrending

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1,
    reason="tests only serial functionalities, please execute with pytest",
)


def _topography(nb_grid_pts=(37, 53), masked=False, seed=1):
    rng = np.random.default_rng(seed)
    nx, ny = nb_grid_pts
    x, y = np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny, indexing="ij")
    heights = 3 + 5 * x - 2 * y + 4 * x * x - y * y + 7 * x * y + rng.standard_normal(nb_grid_pts)
    if masked:
        heights = np.ma.masked_array(heights, mask=rng.random(nb_grid_pts) < 0.2)
        # Rows without any defined point
        heights.mask[4:7] = True
    return Topography(heights, (2.0, 3.0), unit="um")


def _full_grid(topography, deg):
    """Terms of the polynomial on the full grid, in the order of the coefficients"""
    x, y = np.meshgrid(*(np.arange(n) / n for n in topography.nb_grid_pts), indexing="ij")
    terms = [np.ones_like(x), x, y]
    if deg == 2:
        terms += [x * x, y * y, x * y]
    return terms


@pytest.mark.parametrize("block_size", [1, 100, 2**16])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("deg", [1, 2])
def test_polyfit_solves_the_full_least_squares_problem(monkeypatch, deg, masked, block_size):
    monkeypatch.setattr(Detrending, "_BLOCK_SIZE", block_size)
    t = _topography(masked=masked)
    defined = ~np.ma.getmaskarray(t.heights())
    location_matrix = np.column_stack([term[defined] for term in _full_grid(t, deg)])
    offsets = np.ma.getdata(t.heights())[defined]
    expected = np.linalg.lstsq(location_matrix, offsets, rcond=None)[0]
    np.testing.assert_allclose(t.polyfit(deg), expected, rtol=1e-10)

    polyfit = Detrending.polyfit1_topography if deg == 1 else Detrending.polyfit2_topography
    coeffs, matrix = polyfit(t, full_output=True)
    np.testing.assert_allclose(coeffs, expected, rtol=1e-10)
    np.testing.assert_array_equal(matrix, location_matrix)


@pytest.mark.parametrize("block_size", [1, 100, 2**16])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("deg", [1, 2])
def test_detrended_heights_do_not_depend_on_blocks(monkeypatch, deg, masked, block_size):
    """The heights are, bit for bit, those of subtracting the polynomial from the array as a whole"""
    monkeypatch.setattr(Detrending, "_BLOCK_SIZE", block_size)
    t = _topography(masked=masked)
    coeffs = np.random.default_rng(2).standard_normal(3 if deg == 1 else 6)
    expected = t.heights()
    for coeff, term in zip(coeffs, _full_grid(t, deg)):
        expected = expected - coeff * term
    heights = t.detrend(coeffs=coeffs).heights()
    assert np.ma.isMaskedArray(heights) == masked
    np.testing.assert_array_equal(np.ma.getmaskarray(heights), np.ma.getmaskarray(expected))
    np.testing.assert_array_equal(np.ma.filled(heights, 0), np.ma.filled(expected, 0))
    # The result does not share its mask with the parent
    if masked:
        heights[0, 0] = np.ma.masked
        assert not t.heights().mask.all() and heights.mask is not t.heights().mask


def test_rank_deficient_fit(monkeypatch):
    """Heights defined on a single line do not determine the slope across it: the minimum-norm fit is returned"""
    monkeypatch.setattr(Detrending, "_BLOCK_SIZE", 100)
    heights = np.ma.masked_array(_topography().heights(), mask=True)
    heights.mask[:, 0] = False
    slope = Topography(heights, (2.0, 3.0)).polyfit(1)[2]
    np.testing.assert_allclose(slope, 0, atol=1e-10)


@pytest.mark.parametrize("block_size", [1, 2**16])
def test_masked_slopes_mask_the_heights(monkeypatch, block_size):
    """Without a defined derivative, the mean slopes are masked and so is all of the detrended map"""
    monkeypatch.setattr(Detrending, "_BLOCK_SIZE", block_size)
    heights = np.ma.masked_array(_topography((8, 9)).heights(), mask=True)
    heights.mask[3, 4] = False
    detrended = Topography(heights, (2.0, 3.0)).detrend("slope").heights()
    assert np.ma.getmaskarray(detrended).all()
    # A masked map with defined slopes keeps its own mask
    t = _topography(masked=True)
    np.testing.assert_array_equal(np.ma.getmaskarray(t.detrend("slope").heights()),
                                  np.ma.getmaskarray(t.heights()))


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_dtypes(dtype):
    heights = (100 * _topography().heights()).astype(dtype)
    t = Topography(heights, (2.0, 3.0))
    reference = Topography(heights.astype(float), (2.0, 3.0))
    np.testing.assert_allclose(t.polyfit(2), reference.polyfit(2), rtol=1e-10)
    detrended = t.detrend("curvature").heights()
    assert detrended.dtype == float
    np.testing.assert_allclose(detrended, reference.detrend("curvature").heights(), atol=1e-3)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("detrend_mode", ["height", "curvature"])
def test_memory(detrend_mode, masked):
    """The fit took 9 (tilt) to 20 (curvature) times the memory of the heights, evaluating
    the detrended heights another 5 to 8"""
    t = _topography((2000, 2000), masked=masked)
    nbytes = t.heights().nbytes
    tracemalloc.start()
    detrended = t.detrend(detrend_mode)
    _, fit = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    detrended.heights()
    _, evaluate = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert fit < 1.5 * nbytes, f"fit: peak of {fit / nbytes:.1f} times the heights"
    assert evaluate < 1.6 * nbytes, f"evaluation: peak of {evaluate / nbytes:.1f} times the heights"
