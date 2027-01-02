#
# Copyright 2018-2023 Lars Pastewka
#           2021 Michael Röttger
#           2019-2020 Antoine Sanner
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
Tests for power-spectral density analysis
"""

import os

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only
from numpy.testing import assert_allclose, assert_almost_equal
from scipy.interpolate import interp1d

from SurfaceTopography import (
    NonuniformLineScan,
    Topography,
    UniformLineScan,
    read_container,
    read_topography,
)
from SurfaceTopography.Exceptions import NoReliableDataError
from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.Nonuniform.PowerSpectrum import dsinc, sinc

pytestmark = serial_only


def test_uniform():
    for periodic in [True, False]:
        for L in [1.3, 10.6]:
            for k in [2, 4]:
                for n in [16, 128]:
                    x = np.arange(n) * L / n
                    h = np.sin(2 * np.pi * k * x / L)
                    t = UniformLineScan(h, physical_sizes=L, periodic=periodic)
                    q, C = t.power_spectrum_from_profile(resampling_method=None)

                    # The ms height of the sine is 1/2. The sum over the PSD
                    # (from -q to +q) is the ms height. Our PSD only contains
                    # *half* of the full PSD (on the +q branch, the -q branch
                    # is identical), therefore the sum over it is 1/4.
                    assert_almost_equal(C.sum() / L, 1 / 4)

                    if periodic:
                        # The value at the individual wavevector must also
                        # equal 1/4. This is only exactly true for the
                        # periodic case. In the nonperiodic, this is convolved
                        # with the Fourier transform of the window function.
                        C /= L
                        r = np.zeros_like(C)
                        r[k] = 1 / 4
                        assert_allclose(C, r, atol=1e-12)


def test_invariance():
    for a, b, c in [(2.3, 1.2, 1.7),
                    (1.5, 3.1, 3.1),
                    (0.5, 1.0, 1.0),
                    (0.5, -0.5, 0.5)]:
        q = np.linspace(0.0, 2 * np.pi / a, 101)

        x = np.array([-a, a])
        h = np.array([b, c])
        _, C1 = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            short_cutoff=None,
            window='None',
            reliable=False,
            resampling_method=None)

        x = np.array([-a, 0, a])
        h = np.array([b, (b + c) / 2, c])
        _, C2 = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            short_cutoff=None,
            window='None',
            reliable=False,
            resampling_method=None)

        x = np.array([-a, 0, a / 2, a])
        h = np.array([b, (b + c) / 2, (3 * c + b) / 4, c])
        _, C3 = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            short_cutoff=None,
            window='None',
            reliable=False,
            resampling_method=None)

        assert_allclose(C1, C2, atol=1e-12)
        assert_allclose(C2, C3, atol=1e-12)


def test_rectangle():
    for a, b in [(2.3, 1.45), (10.2, 0.1)]:
        x = np.array([-a, a])
        h = np.array([b, b])

        q = np.linspace(0.01, 8 * np.pi / a, 101)

        q, C = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            short_cutoff=None,
            window='None',
            reliable=False,
            resampling_method=None)

        C_ana = (2 * b * np.sin(a * q) / q) ** 2
        C_ana /= 2 * a

        assert_allclose(C, C_ana)


def test_triangle():
    for a, b in [(0.5, -0.5), (1, 1), (2.3, 1.45), (10.2, 0.1)]:
        x = np.array([-a, a])
        h = np.array([-b, b])

        q = np.linspace(0.01, 8 * np.pi / a, 101)

        _, C = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            short_cutoff=None,
            window='None',
            reliable=False,
            resampling_method=None)

        C_ana = (2 * b * (a * q * np.cos(a * q) - np.sin(a * q)) / (
                a * q ** 2)) ** 2
        C_ana /= 2 * a

        assert_allclose(C, C_ana)


def test_rectangle_and_triangle():
    for a, b, c, d in [(0.123, 1.45, 10.1, 9.3),
                       (-0.1, 5.4, -0.1, 3.43),
                       (-1, 1, 1, 1)]:
        x = np.array([a, b])
        h = np.array([c, d])

        q = np.linspace(0.01, 8 * np.pi / (b - a), 101)

        q, C = NonuniformLineScan(x, h).power_spectrum_from_profile(
            wavevectors=q,
            algorithm='brute-force',
            window='None',
            reliable=False,
            resampling_method=None)

        C_ana = np.exp(-1j * (a + b) * q) * (
                np.exp(1j * a * q) * (c - d + 1j * (a - b) * d * q) +
                np.exp(1j * b * q) * (d - c - 1j * (a - b) * c * q)
        ) / ((a - b) * q ** 2)
        C_ana = np.abs(C_ana) ** 2 / (b - a)

        assert_allclose(C, C_ana)


def test_dsinc():
    assert_almost_equal(dsinc(0), 0)
    assert_almost_equal(dsinc(np.pi) * np.pi, -1)
    assert_almost_equal(dsinc(2 * np.pi) * np.pi, 1 / 2)
    assert_almost_equal(dsinc(3 * np.pi) * np.pi, -1 / 3)
    assert_allclose(dsinc([0, np.pi]) * np.pi, [0, -1])
    assert_allclose(dsinc([0, 2 * np.pi]) * np.pi, [0, 1 / 2])
    assert_allclose(dsinc([0, 3 * np.pi]) * np.pi, [0, -1 / 3])

    dx = 1e-9
    for x in [0, 0.5e-6, 1e-6, 0.5, 1]:
        v1 = sinc(x + dx)
        v2 = sinc(x - dx)
        assert_almost_equal(dsinc(x), (v1 - v2) / (2 * dx), decimal=5)


def test_masked_values():
    """Test that bins without data are masked instead of NaN."""
    surf = fourier_synthesis([1024, 512], [2, 1], 0.8, rms_slope=0.1)
    q, C = surf.power_spectrum_from_area(nb_points=1000)
    # Result should be a masked array
    assert isinstance(C, np.ma.MaskedArray)
    # 390 bins have no data and should be masked
    assert C.mask.sum() == 390


def test_brute_force_vs_fft(file_format_examples):
    t = read_topography(os.path.join(file_format_examples, 'xy-1.txt'))
    q, A = t.detrend().power_spectrum_from_profile(window="None")
    q2, A2 = t.detrend().power_spectrum_from_profile(algorithm='brute-force',
                                                     wavevectors=q, nb_interpolate=5,
                                                     window="None",
                                                     reliable=False,
                                                     resampling_method=None)
    length = len(A2)
    x = A[1:length // 16] / A2[1:length // 16]
    assert np.all(np.logical_and(x > 0.90, x < 1.35))


def test_short_cutoff(file_format_examples):
    t = read_topography(os.path.join(file_format_examples, 'xy-1.txt'))
    q1, C1 = t.detrend().power_spectrum_from_profile(short_cutoff=np.mean, reliable=False, resampling_method=None)
    q2, C2 = t.detrend().power_spectrum_from_profile(short_cutoff=np.min, reliable=False, resampling_method=None)
    q3, C3 = t.detrend().power_spectrum_from_profile(short_cutoff=np.max, reliable=False, resampling_method=None)

    assert len(q3) < len(q1)
    assert len(q1) < len(q2)

    assert np.max(q3) < np.max(q1)
    assert np.max(q1) < np.max(q2)

    x, y = t.positions_and_heights()

    assert abs(np.max(q1) - 2 * np.pi / np.mean(np.diff(x))) < 0.01
    assert abs(np.max(q2) - 2 * np.pi / np.min(np.diff(x))) < 0.03
    assert abs(np.max(q3) - 2 * np.pi / np.max(np.diff(x))) < 0.02


@pytest.mark.skip(reason="just plotting")
def test_default_window_1D():
    x = np.linspace(0, 1, 200)
    heights = np.cos(2 * np.pi * x * 8.3)
    topography = UniformLineScan(heights,
                                 physical_sizes=1, periodic=True)

    if True:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot(*topography.power_spectrum_from_profile(), label="periodic=True")
        ax.set_xscale("log")
        ax.set_yscale("log")

    topography = UniformLineScan(heights,
                                 physical_sizes=1, periodic=False)

    if True:
        import matplotlib.pyplot as plt
        ax.plot(*topography.power_spectrum_from_profile(), label="periodic=False")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-6)
        ax.legend()
        plt.show(block=True)


@pytest.mark.skip(reason="just plotting")
def test_default_window_2D():
    x = np.linspace(0, 1, 200).reshape(-1, 1)

    heights = np.cos(2 * np.pi * x * 8.3) * np.ones((1, 200))
    topography = Topography(heights,
                            physical_sizes=(1, 1), periodic=True)

    if True:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot(*topography.power_spectrum_from_profile(), label="periodic=True")
        ax.plot(*topography.power_spectrum_from_area(nb_points=20),
                label="2D, periodic=True")
        ax.set_xscale("log")
        ax.set_yscale("log")

    topography = Topography(heights,
                            physical_sizes=(1, 1), periodic=False)

    if True:
        import matplotlib.pyplot as plt
        ax.plot(*topography.power_spectrum_from_profile(), label="periodic=False")
        ax.plot(*topography.power_spectrum_from_area(nb_points=20),
                label="2D, periodic=False")
        ax.set_xscale("log")
        ax.set_yscale("log")
        # ax.set_ylim(bottom=1e-6)
        ax.legend()
        plt.show(block=True)


def test_q0_1D():
    surf = fourier_synthesis([1024, 512], [2.3, 1.5], 0.8, rms_height=0.87)
    rms_height = surf.rms_height_from_profile()  # Need to measure it since it can fluctuate wildly
    q, C = surf.power_spectrum_from_profile(reliable=False, resampling_method=None)
    ratio = rms_height ** 2 / (np.trapezoid(C, q) / np.pi)
    assert ratio > 0.1
    assert ratio < 10


def test_q0_2D():
    surf = fourier_synthesis([1024, 512], [2.3, 1.5], 0.8, rms_height=0.87)
    rms_height = surf.rms_height_from_area()  # Need to measure it since it can fluctuate wildly
    q, C = surf.power_spectrum_from_area(nb_points=200, collocation='quadratic')
    # This is really not quantitative, it's just checking whether it's the right ballpark.
    # Any bug in normalization would show up here as an order of magnitude
    ratio = rms_height ** 2 / (np.trapezoid(q * C, q) / np.pi)
    assert ratio > 0.1
    assert ratio < 10


def test_reliability_cutoff():
    surf = fourier_synthesis([1024, 512], [2.3, 2.4], 0.8, rms_height=0.87, unit='um', info={
        'instrument': {
            'parameters': {
                'tip_radius': {
                    'value': 0.001,
                    'unit': 'um'
                }
            }
        }
    })

    # Reliability cutoff
    dois = set()
    surf.short_reliability_cutoff(dois=dois)
    assert dois == {'10.1016/j.apsadv.2021.100190', '10.1088/2051-672X/ac860a'}

    # 1D
    q1, C1 = surf.power_spectrum_from_profile(reliable=True)
    # Make sure additional calls don't contaminate our dois from the previous call
    assert dois == {'10.1016/j.apsadv.2021.100190', '10.1088/2051-672X/ac860a'}
    q2, C2 = surf.power_spectrum_from_profile(reliable=False)
    assert len(q1) < len(q2)
    assert np.nanmax(q1) < np.nanmax(q2)

    # 2D
    dois = set()
    q1, C1 = surf.power_spectrum_from_area(reliable=True, dois=dois)
    assert dois == {'10.1016/j.apsadv.2021.100190', '10.1088/2051-672X/aa51f8', '10.1088/2051-672X/ac860a'}
    q2, C2 = surf.power_spectrum_from_area(reliable=False)
    assert len(q1) < len(q2)
    assert np.nanmax(q1) < np.nanmax(q2)


@pytest.mark.parametrize('nb_grid_pts,physical_sizes', [((128,), (1.3,)), ((128, 128), (2.3, 3.1))])
def test_resampling(nb_grid_pts, physical_sizes, plot=False):
    H = 0.8
    slope = 0.1
    t = fourier_synthesis(nb_grid_pts, physical_sizes, H, rms_slope=slope, short_cutoff=np.mean(physical_sizes) / 20,
                          amplitude_distribution=lambda n: 1.0)
    q1, C1 = t.power_spectrum_from_profile(resampling_method=None)
    q2, C2 = t.power_spectrum_from_profile(resampling_method='bin-average')

    assert len(q1) == len(C1)
    assert len(q2) == len(C2)
    # assert len(q3) == len(C3)

    if plot:
        import matplotlib.pyplot as plt
        plt.loglog(q1, C1, 'x-', label='native')
        plt.loglog(q2, C2, 'o-', label='bin-average')
        plt.legend(loc='best')
        plt.show()

    f = interp1d(q1, C1)
    # C2 and q2 are masked arrays - use the mask to filter out bins without data
    valid = ~C2.mask
    assert_allclose(C2[valid].data, f(q2[valid].data), atol=1e-6)
    # assert_allclose(C3, f(q3), atol=1e-5)


def test_container_uniform(file_format_examples, plot=False):
    """This container has just topography maps"""
    c, = read_container(f'{file_format_examples}/container-1.zip')

    iterations = []
    d, s = c.power_spectrum(unit='um', nb_points_per_decade=2,
                            progress_callback=lambda i, n: iterations.append((i, n)))
    np.testing.assert_allclose(np.array(iterations),
                               np.transpose([np.arange(len(c) + 1), len(c) * np.ones(len(c) + 1)]))

    if plot:
        import matplotlib.pyplot as plt
        plt.loglog(d, s, 'o-')
        for t in c:
            plt.loglog(*t.to_unit('um').power_spectrum_from_profile(), 'x-')
        plt.show()

    # s is a masked array - check the mask and values
    assert isinstance(s, np.ma.MaskedArray)
    expected_mask = [True, False, False, False, False, False, False, False, False, False, False, True]
    np.testing.assert_array_equal(s.mask, expected_mask)
    expected_values = [1.5843575e-01, 3.735930e-02, 1.253602e-03, 1.136672e-04, 3.416895e-06, 4.659241e-07,
                       1.037949e-08, 1.470900e-09, 9.613602e-12, 4.532699e-21]
    assert_allclose(s.compressed(), expected_values, atol=1e-8)


# This test is just supposed to finish without an exception
def test_container_mixed(file_format_examples, plot=False):
    """This container has a mixture of maps and line scans"""
    c, = read_container(f'{file_format_examples}/container-2.zip')

    iterations = []
    d, s = c.power_spectrum(unit='um',
                            progress_callback=lambda i, n: iterations.append((i, n)))
    np.testing.assert_allclose(np.array(iterations),
                               np.transpose([np.arange(len(c) + 1), len(c) * np.ones(len(c) + 1)]))

    if plot:
        import matplotlib.pyplot as plt
        plt.loglog(d, s, 'o-')
        for t in c:
            plt.loglog(*t.to_unit('um').power_spectrum_from_profile(), 'x-')
        plt.show()


# This test is just supposed to finish without an exception
def test_container_mixed2(file_format_examples, plot=False):
    """This container has a mixture of maps, line scans.
    One of the maps has undefined data points."""
    c, = read_container(f'{file_format_examples}/container-3.zip')
    d, s = c.power_spectrum(unit='um')

    if plot:
        import matplotlib.pyplot as plt
        plt.loglog(d, s, 'o-')
        plt.show()


@pytest.mark.skip('Run this if you have a one of the big diamond containers downloaded from contact.engineering')
def test_large_container_mixed(plot=True):
    c, = read_container('/home/pastewka/Downloads/surface.zip')
    d, s = c.power_spectrum(unit='um')

    if plot:
        import matplotlib.pyplot as plt
        plt.loglog(d, s, 'kx-')
        plt.show()


@pytest.mark.parametrize('window', [None, 'hann', 'blackman'])
def test_profile_psd_of_map_is_average_of_line_scans(window):
    # The profile PSD of a map is the average of the PSDs of its profiles
    # along x; in particular, nonperiodic profiles are windowed along x only
    np.random.seed(7)
    nx, ny = 64, 48
    sx, sy = 2.0, 1.5
    heights = fourier_synthesis((nx, ny), (sx, sy), 0.8, rms_height=1., periodic=True).heights()
    topography = Topography(heights, (sx, sy), periodic=False)
    q, C = topography.power_spectrum_from_profile(window=window, resampling_method=None, reliable=False)
    C_ref = 0
    for j in range(ny):
        line_scan = UniformLineScan(heights[:, j], sx, periodic=False)
        q_ref, C_j = line_scan.power_spectrum_from_profile(window=window, resampling_method=None, reliable=False)
        C_ref = C_ref + C_j / ny
    assert_allclose(q, q_ref)
    assert_allclose(C, C_ref, rtol=1e-12)

    integral = topography.integrate_psd_from_profile(lambda qx: qx ** 2, window=window, reliable=False)
    integral_ref = np.mean([
        UniformLineScan(heights[:, j], sx, periodic=False).integrate_psd_from_profile(
            lambda qx: qx ** 2, window=window, reliable=False) for j in range(ny)])
    assert_allclose(integral, integral_ref, rtol=1e-12)


@pytest.mark.parametrize("resolution", [0.001, 0.05])
def test_area_psd_reliability_cutoff_does_not_exceed_nyquist(resolution):
    # A lateral resolution finer than the grid must not extend the radially
    # averaged PSD beyond the Nyquist wavevector; a coarser one limits it
    t = fourier_synthesis((64, 64), (1., 1.), 0.8, rms_height=1, rng=4, unit='m',
                          info={'instrument': {'parameters': {'resolution': {'value': resolution, 'unit': 'm'}}}})
    q_nyquist = np.pi * 64
    q_reliable, C_reliable = t.power_spectrum_from_area(reliable=True, nb_points_per_decade=20)
    q_all, C_all = t.power_spectrum_from_area(reliable=False, nb_points_per_decade=20)
    q_max = min(q_nyquist, 2 * np.pi / resolution)
    assert np.max(q_reliable.compressed() if np.ma.isMaskedArray(q_reliable) else q_reliable) <= q_max
    if resolution < 1 / 64:
        np.testing.assert_allclose(q_reliable, q_all)
        np.testing.assert_allclose(C_reliable, C_all)


@pytest.mark.parametrize('nx', [1, 2, 3])
def test_profile_psd_of_a_map_with_too_few_points_along_x(nx):
    """Up to three points along x leave q = 0 as the only wavevector: this is
    an analysis that cannot be performed, not an index error"""
    rng = np.random.default_rng(1)
    t = Topography(rng.standard_normal((nx, 64)), (1.0 * nx, 64.0), unit='nm')
    with pytest.raises(NoReliableDataError, match=f'at least four points; there are {nx}'):
        t.power_spectrum_from_profile(window=None)
    if nx > 1:
        with pytest.raises(NoReliableDataError, match='at least four points'):
            t.detrend('center').power_spectrum_from_profile()
    # Along y there are enough of them
    q, C = t.transpose().power_spectrum_from_profile(window=None)
    populated = np.ma.masked_invalid(C).compressed()
    assert len(q) > 0 and len(populated) > 0 and np.all(populated > 0)
    # Four points have one wavevector other than q = 0
    t = Topography(rng.standard_normal((4, 64)), (4.0, 64.0), unit='nm')
    q, C = t.power_spectrum_from_profile(window=None, reliable=False)
    assert len(q) >= 1


@pytest.mark.parametrize('nx', [2, 3])
def test_profile_psd_of_a_line_scan_with_too_few_points(nx):
    t = UniformLineScan(np.arange(nx, dtype=float) ** 2, 1.0 * nx, unit='nm')
    with pytest.raises(NoReliableDataError, match='at least four points'):
        t.power_spectrum_from_profile(window=None)
