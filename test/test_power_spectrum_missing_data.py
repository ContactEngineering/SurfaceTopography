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
Power spectral densities of topographies with undefined (missing) data points
"""

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import Topography, UniformLineScan
from SurfaceTopography.Exceptions import UndefinedDataError
from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.Uniform.PowerSpectrum import (
    _power_spectrum_with_undefined_data, _wrap_lags)

pytestmark = serial_only


def _rough_map(nb_grid_pts, periodic, hurst=0.8, seed=1):
    np.random.seed(seed)
    heights = fourier_synthesis(nb_grid_pts, (2.0, 1.5), hurst, rms_height=1.0, periodic=periodic).heights()
    return heights - heights.mean()


def _random_mask(shape, fraction, seed=2):
    return np.random.default_rng(seed).random(shape) < fraction


def test_wrap_lags():
    # Lags 0, 1, 2 and -2, -1 of three points, in the layout of an FFT of 6 points
    correlation = np.array([10.0, 1.0, 2.0, 0.0, 20.0, 30.0])
    np.testing.assert_array_equal(_wrap_lags(correlation, 3, 0), [10.0, 21.0, 32.0])
    np.testing.assert_array_equal(_wrap_lags(correlation, 6, 0), correlation)
    # Along the second axis
    np.testing.assert_array_equal(_wrap_lags(np.array([correlation, correlation]), 3, 1), [[10.0, 21.0, 32.0]] * 2)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("nb_grid_pts", [(32, 24), (31, 17)])
def test_correlation_estimate_is_the_periodogram_without_undefined_data(periodic, nb_grid_pts):
    heights = _rough_map(nb_grid_pts, periodic) + 0.3
    plain = Topography(heights, (2.0, 1.5), periodic=periodic)
    # A mask that masks nothing is dropped by the topography, so call the estimator directly
    t = Topography(np.ma.masked_array(heights, mask=np.zeros_like(heights, dtype=bool)), (2.0, 1.5),
                   periodic=periodic)

    expected = np.abs(np.fft.fft2(plain.window(direction='radial').heights())) ** 2
    np.testing.assert_allclose(_power_spectrum_with_undefined_data(t, None, 'radial'), expected,
                               atol=1e-10 * expected.max())

    expected = (np.abs(np.fft.fft(plain.window(direction='x').heights(), axis=0)) ** 2).mean(axis=1)
    np.testing.assert_allclose(_power_spectrum_with_undefined_data(t, None, 'x'), expected,
                               atol=1e-10 * expected.max())


@pytest.mark.parametrize("periodic", [True, False])
def test_correlation_estimate_of_line_scan_without_undefined_data(periodic):
    heights = np.cumsum(np.random.default_rng(3).normal(size=45))
    plain = UniformLineScan(heights, 3.0, periodic=periodic)
    t = UniformLineScan(np.ma.masked_array(heights, mask=np.zeros_like(heights, dtype=bool)), 3.0, periodic=periodic)
    expected = np.abs(np.fft.fft(plain.window().heights())) ** 2
    np.testing.assert_allclose(_power_spectrum_with_undefined_data(t, None, 'x'), expected,
                               atol=1e-10 * expected.max())


def test_correlation_estimate_is_exact_for_periodic_rows_that_are_undefined():
    # If whole profiles are undefined, the remaining profiles are complete,
    # and the profile PSD is the mean over these profiles
    heights = _rough_map((64, 16), True)
    mask = np.zeros_like(heights, dtype=bool)
    mask[:, [3, 4, 11]] = True
    t = Topography(np.ma.masked_array(heights, mask=mask), (2.0, 1.5), periodic=True)
    q, C = t.power_spectrum_from_profile(resampling_method=None)
    defined = Topography(heights[:, ~mask[0]], (2.0, 1.5 * 13 / 16), periodic=True)
    q_expected, C_expected = defined.power_spectrum_from_profile(resampling_method=None)
    np.testing.assert_allclose(q, q_expected)
    np.testing.assert_allclose(C, C_expected, atol=1e-10 * C_expected.max())


def test_correlation_estimate_is_unbiased():
    # Average over many masks of the same heights: the deviation from the
    # PSD of the complete data vanishes with the number of masks
    heights = _rough_map((64, 64), True, hurst=0.3)
    complete = Topography(heights, (2.0, 1.5), periodic=True)
    q, C_complete = complete.power_spectrum_from_profile(resampling_method=None)
    estimates = []
    for seed in range(200):
        t = Topography(np.ma.masked_array(heights, mask=_random_mask(heights.shape, 0.2, seed)), (2.0, 1.5),
                       periodic=True)
        estimates += [t.power_spectrum_from_profile(resampling_method=None)[1]]
    estimates = np.array(estimates)
    error_of_mean = estimates.std(axis=0) / np.sqrt(len(estimates))
    assert np.all(np.abs(estimates.mean(axis=0) - C_complete) < 5 * error_of_mean)
    # A single estimate scatters much more than that
    assert np.median(np.abs(estimates[0] - C_complete) / error_of_mean) > 5


@pytest.mark.parametrize("periodic", [True, False])
def test_power_spectrum_with_few_undefined_points(periodic):
    heights = _rough_map((128, 96), periodic, hurst=0.5)
    complete = Topography(heights, (2.0, 1.5), periodic=periodic)
    mask = _random_mask(heights.shape, 0.02)
    # A patch of undefined points
    mask[40:48, 30:40] = True
    t = Topography(np.ma.masked_array(heights, mask=mask), (2.0, 1.5), periodic=periodic)
    for name in ['power_spectrum_from_profile', 'power_spectrum_from_area']:
        q_expected, C_expected = getattr(complete, name)(nb_points_per_decade=3)
        q, C = getattr(t, name)(nb_points_per_decade=3)
        np.testing.assert_allclose(q, q_expected)
        np.testing.assert_allclose(C, C_expected, rtol=0.3)


def test_line_scan_with_undefined_points():
    heights = np.sin(2 * np.pi * np.arange(128) / 16)
    t = UniformLineScan(np.ma.masked_array(heights, mask=np.arange(128) % 17 == 3), 128.0, periodic=True)
    q, C = t.power_spectrum_from_profile(resampling_method=None)
    # The peak of the sine is recovered
    assert np.argmax(C) == 8
    np.testing.assert_allclose(C[8], 128 / 4, rtol=0.05)


def test_window_with_negative_lobes():
    """The pair weights of a window that changes sign ('flattop') can be negative"""
    nx = 64
    complete = UniformLineScan(np.full(nx, 1.3), 2.0, periodic=True)
    mask = np.zeros(nx, dtype=bool)
    mask[20] = True
    t = UniformLineScan(np.ma.masked_array(complete.heights(), mask=mask), 2.0, periodic=True)
    # All lags have pairs and the heights are constant: the estimate is exact
    np.testing.assert_allclose(_power_spectrum_with_undefined_data(t, 'flattop', 'x'),
                               _power_spectrum_with_undefined_data(complete, 'flattop', 'x'),
                               atol=1e-9 * nx ** 2)
    np.testing.assert_allclose(_power_spectrum_with_undefined_data(complete, 'flattop', 'x'),
                               np.abs(np.fft.fft(complete.window('flattop').heights())) ** 2,
                               atol=1e-9 * nx ** 2)


def test_defined_points_where_the_window_is_small():
    """Lag zero keeps its weight, so that the weighted mean square is conserved"""
    nx = 512
    mask = np.ones(nx, dtype=bool)
    mask[1] = False
    t = UniformLineScan(np.ma.masked_array(np.ones(nx), mask=mask), 1.0, periodic=False)
    power = _power_spectrum_with_undefined_data(t, 'hann', 'x')
    # Parseval: The mean of the estimate is N times the weighted mean square of the heights, which is one
    np.testing.assert_allclose(power.mean(), nx)


def test_power_spectrum_map_with_undefined_data():
    heights = _rough_map((32, 24), True)
    t = Topography(np.ma.masked_array(heights, mask=_random_mask(heights.shape, 0.05)), (2.0, 1.5), periodic=True)
    q, C, C_map = t.power_spectrum_from_area(return_map=True)
    assert C_map.shape == (32, 24)
    # The map has the symmetry of the transform of real data
    np.testing.assert_allclose(C_map[1:, 1:], C_map[:0:-1, :0:-1], atol=1e-12 * C_map.max())
    # Parseval's theorem holds for the mean square of the defined heights
    np.testing.assert_allclose(C_map.sum() / (2.0 * 1.5), np.mean(t.heights().compressed() ** 2), rtol=1e-10)


def test_topography_without_defined_data():
    heights = np.ma.masked_array(np.zeros((8, 8)), mask=np.ones((8, 8), dtype=bool))
    t = Topography(heights, (1.0, 1.0), periodic=True)
    with pytest.raises(UndefinedDataError):
        t.power_spectrum_from_area()
