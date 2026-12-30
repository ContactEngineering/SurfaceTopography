#
# Copyright 2020-2021 Lars Pastewka
#           2021 Antoine Sanner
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
Test derivatives
"""
import os
import tracemalloc

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import Topography, UniformLineScan, read_topography
from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.Uniform import Derivative
from SurfaceTopography.Uniform.Derivative import (
    DiscreteDerivative,
    first_central_2d,
    third_2d,
    trim_nonperiodic,
)

pytestmark = serial_only


def test_uniform_vs_nonuniform():
    t1 = fourier_synthesis([12], [6], 0.8, rms_slope=0.1, periodic=False)
    t2 = t1.to_nonuniform()

    d1 = t1.derivative(1)
    d2 = t2.derivative(1)

    np.testing.assert_allclose(d1, d2)


def test_analytic():
    nb_pts = 1488
    s = 4 * np.pi
    x = np.arange(nb_pts) * s / nb_pts
    h = np.sin(x)
    t1 = UniformLineScan(h, (s,))
    t2 = UniformLineScan(h, (s,), periodic=True)
    t3 = t1.to_nonuniform()

    d1 = t1.derivative(1)
    d2 = t2.derivative(1)
    d3 = t3.derivative(1)

    np.testing.assert_allclose(d1, np.cos(x[:-1] + (x[1] - x[0]) / 2), atol=1e-5)
    np.testing.assert_allclose(d2, np.cos(x + (x[1] - x[0]) / 2), atol=1e-5)
    np.testing.assert_allclose(d3, np.cos(x[:-1] + (x[1] - x[0]) / 2), atol=1e-5)

    d1 = t1.derivative(2)
    d2 = t2.derivative(2)
    d3 = t3.derivative(2)

    np.testing.assert_allclose(d1, -np.sin(x[:-2] + (x[1] - x[0])), atol=1e-5)
    np.testing.assert_allclose(d2, -np.sin(x), atol=1e-5)
    np.testing.assert_allclose(d3, -np.sin(x[:-2] + (x[1] - x[0])), atol=1e-5)


def test_fourier_derivative(plot=False):
    nx, ny = [256] * 2
    sx, sy = [1.0] * 2

    lc = 0.5
    topography = fourier_synthesis(
        (nx, ny), (sx, sy), 0.8, rms_height=1.0, short_cutoff=lc, long_cutoff=lc + 1e-9
    )
    topography = topography.scale(1 / topography.rms_height_from_area())

    # Fourier derivative
    dx, dy = topography.fourier_derivative()

    # Finite-differences. We use central differences because this produces the
    # derivative at the same point as the Fourier derivative
    dx_num, dy_num = topography.derivative(1, operator=first_central_2d)

    np.testing.assert_allclose(dx, dx_num, atol=topography.rms_gradient() * 1e-1)
    np.testing.assert_allclose(dy, dy_num, atol=topography.rms_gradient() * 1e-1)

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        x, y = topography.positions()

        ax.plot(x[:, 0], topography.heights()[:, 0])
        ax.plot(x[:, 0], dx[:, 0])
        ax.plot(x[:, 0], dx_num[:, 0])
        fig.show()

        fig, ax = plt.subplots()
        x, y = topography.positions()
        ax.plot(y[-1, :], topography.heights()[-1, :])
        ax.plot(y[-1, :], dy[-1, :])
        ax.plot(y[-1, :], dy_num[-1, :])
        fig.show()


def test_third_derivatives_fourier_vs_finite_differences(plot=False):
    nx, ny = [512] * 2
    sx, sy = [1.0] * 2

    lc = 0.5
    topography = fourier_synthesis(
        (nx, ny), (sx, sy), 0.8, rms_height=1.0, short_cutoff=lc, long_cutoff=lc + 1e-9
    )
    topography = topography.scale(1 / topography.rms_height_from_area())

    # Fourier derivative
    dx3_topography = topography.filter(lambda qx, qy: (1j * qx) ** 3, isotropic=False)
    dx3 = dx3_topography.heights()
    dy3 = topography.filter(lambda qx, qy: (1j * qy) ** 3, isotropic=False).heights()

    # Finite-differences. We use central differences because this produces the
    # derivative at the same point as the Fourier derivative
    dx3_num, dy3_num = topography.derivative(3, operator=third_2d)

    np.testing.assert_allclose(
        dx3, dx3_num, atol=dx3_topography.rms_height_from_area() * 1e-1
    )
    np.testing.assert_allclose(
        dy3, dy3_num, atol=dx3_topography.rms_height_from_area() * 1e-1
    )

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        x, y = topography.positions()

        ax.plot(x[:, 0], topography.heights()[:, 0], label="height")
        ax.plot(x[:, 0], dx3[:, 0], label="fourier der")
        ax.plot(x[:, 0], dx3_num[:, 0], label="FD")
        ax.set_title("x")
        ax.legend()

        fig.show()

        fig, ax = plt.subplots()
        ax.set_title("y")
        x, y = topography.positions()
        ax.plot(y[-1, :], topography.heights()[-1, :], label="height")
        ax.plot(y[-1, :], dy3[-1, :], label="fourier der")
        ax.plot(y[-1, :], dy3_num[-1, :], label="FD")
        ax.legend()

        fig.show()


@pytest.mark.parametrize("interpolation", ["disable", "linear", "fourier"])
def test_scale_factor(interpolation):
    nx = 8
    sx = 1

    topography = fourier_synthesis((nx,), (sx,), 0.8, rms_height=1.0, periodic=True)
    topography1 = UniformLineScan(topography.heights()[::2], sx, periodic=True)
    topography2 = UniformLineScan(topography.heights()[1::2], sx, periodic=True)

    d0 = topography.derivative(1, scale_factor=1, interpolation="disable")
    d1 = topography.derivative(1, scale_factor=1, interpolation=interpolation)

    np.testing.assert_allclose(d0, d1)

    d2 = topography.derivative(1, scale_factor=np.uint32(2), interpolation=interpolation)
    d3 = topography1.derivative(1, scale_factor=1, interpolation=interpolation)
    d4 = topography2.derivative(1, scale_factor=1, interpolation=interpolation)

    assert len(d2) == len(d1)
    np.testing.assert_allclose(d3, d2[::2])
    np.testing.assert_allclose(d4, d2[1::2])

    topography = fourier_synthesis((nx,), (sx,), 0.8, rms_height=1.0, periodic=False)
    topography1 = UniformLineScan(topography.heights()[::2], sx, periodic=False)
    topography2 = UniformLineScan(topography.heights()[1::2], sx, periodic=False)

    d1, d2 = topography.derivative(1, scale_factor=[1, 2], interpolation=interpolation)
    d3 = topography1.derivative(1, scale_factor=1, interpolation=interpolation)
    d4 = topography2.derivative(1, scale_factor=1, interpolation=interpolation)

    assert len(d2) == len(d1) - 1
    np.testing.assert_allclose(d3, d2[::2])
    np.testing.assert_allclose(d4, d2[1::2])

    ny = 10
    sy = 0.8
    topography = fourier_synthesis(
        (nx, ny), (sx, sy), 0.8, rms_height=1.0, periodic=False
    )

    dx, dy = topography.derivative(1, scale_factor=[1, 2, 4], interpolation=interpolation)
    dx1, dx2, dx4 = dx
    dy1, dy2, dy4 = dy

    assert dx1.shape[0] == nx - 1
    assert dx1.shape[1] == ny - 1
    assert dy1.shape[0] == nx - 1
    assert dy1.shape[1] == ny - 1
    assert dx2.shape[0] == nx - 2
    assert dx2.shape[1] == ny - 2
    assert dy2.shape[0] == nx - 2
    assert dy2.shape[1] == ny - 2
    assert dx4.shape[0] == nx - 4
    assert dx4.shape[1] == ny - 4
    assert dy4.shape[0] == nx - 4
    assert dy4.shape[1] == ny - 4

    dx, dy = topography.derivative(1, scale_factor=[(1, 4), (2, 1), (4, 2)], interpolation=interpolation)
    dxn1, dxn2, dxn4 = dx
    dyn4, dyn1, dyn2 = dy
    np.testing.assert_allclose(dxn1, dx1[:, :-3])
    np.testing.assert_allclose(dyn1, dy1[:-1, :])
    np.testing.assert_allclose(dxn2[:, :-1], dx2)
    np.testing.assert_allclose(dyn2, dy2[:-2, :])
    np.testing.assert_allclose(dxn4[:, :-2], dx4)
    np.testing.assert_allclose(dyn4[:-3, :], dy4)


def test_fractional_scale_factor_linear_1d():
    nx = 8
    sx = 1
    slope = 0.3

    topography = UniformLineScan(slope * np.arange(nx) * sx / nx, (sx,), periodic=False)

    d1 = topography.derivative(1, scale_factor=1)
    d2 = topography.derivative(1, scale_factor=1.5)
    d3 = topography.derivative(1, scale_factor=2.3)

    np.testing.assert_allclose(d1, slope)
    np.testing.assert_allclose(d2, slope)
    np.testing.assert_allclose(d3, slope)


def test_fractional_scale_factor_linear_2d():
    nx, ny = 8, 9
    sx, sy = 1.3, 2.7
    slopex = 0.3
    slopey = 0.4

    topography = Topography(
        slopex * np.arange(nx).reshape(nx, 1) * sx / nx
        + slopey * np.arange(ny).reshape(1, ny) * sy / ny,
        (sx, sy),
        periodic=False,
    )

    dx1, dy1 = topography.derivative(1, scale_factor=1)
    dx2, dy2 = topography.derivative(1, scale_factor=1.5)
    dx3, dy3 = topography.derivative(1, scale_factor=2.3)

    np.testing.assert_allclose(dx1, slopex)
    np.testing.assert_allclose(dy1, slopey)
    np.testing.assert_allclose(dx2, slopex)
    np.testing.assert_allclose(dy2, slopey)
    np.testing.assert_allclose(dx3, slopex)
    np.testing.assert_allclose(dy3, slopey)

    dx1, dy1 = topography.derivative(1, scale_factor=[(1, 1.3)])
    dx2, dy2 = topography.derivative(1, scale_factor=[(1.5, 2.3)])
    dx3, dy3 = topography.derivative(1, scale_factor=[(2.3, 5.0)])

    np.testing.assert_allclose(dx1, slopex)
    np.testing.assert_allclose(dy1, slopey)
    np.testing.assert_allclose(dx2, slopex)
    np.testing.assert_allclose(dy2, slopey)
    np.testing.assert_allclose(dx3, slopex)
    np.testing.assert_allclose(dy3, slopey)


def test_trim_nonperiodic_3x3_stencil():
    op = DiscreteDerivative([-1, -1], [[0, 1, 0], [0, -2, 0], [0, 1, 0]])
    nx, ny = 5, 7
    x_arr, y_arr = np.mgrid[:nx, :ny]
    tx_arr = trim_nonperiodic(x_arr, (1.0, 1.0), op)
    ty_arr = trim_nonperiodic(y_arr, (1.0, 1.0), op)
    assert tx_arr.shape == (3, 5)
    assert tx_arr.min() == 1
    assert tx_arr.max() == 3
    assert ty_arr.min() == 1
    assert ty_arr.max() == 5

    tx_arr = trim_nonperiodic(x_arr, (1.5, 1.5), op)
    ty_arr = trim_nonperiodic(y_arr, (1.5, 1.5), op)
    assert tx_arr.shape == (1, 3)
    assert tx_arr.min() == 2
    assert tx_arr.max() == 2
    assert ty_arr.min() == 2
    assert ty_arr.max() == 4

    tx_arr = trim_nonperiodic(x_arr, (2, 2), op)
    ty_arr = trim_nonperiodic(y_arr, (2, 2), op)
    assert tx_arr.shape == (1, 3)
    assert tx_arr.min() == 2
    assert tx_arr.max() == 2
    assert ty_arr.min() == 2
    assert ty_arr.max() == 4

    tx_arr = trim_nonperiodic(x_arr, (1.5, 1), op)
    ty_arr = trim_nonperiodic(y_arr, (1.5, 1), op)
    assert tx_arr.shape == (1, 5)
    assert tx_arr.min() == 2
    assert tx_arr.max() == 2
    assert ty_arr.min() == 1
    assert ty_arr.max() == 5


def test_trim_nonperiodic_3x2_stencil():
    # Stencil has shape 3, 2
    op = DiscreteDerivative([0, -1], [[1, 0], [-2, 0], [1, 0]])

    nx, ny = 5, 7
    x_arr, y_arr = np.mgrid[:nx, :ny]
    tx_arr = trim_nonperiodic(x_arr, (1.0, 1.0), op)
    ty_arr = trim_nonperiodic(y_arr, (1.0, 1.0), op)
    assert tx_arr.shape == (3, 6)
    assert tx_arr.min() == 0
    assert tx_arr.max() == 2
    assert ty_arr.min() == 1
    assert ty_arr.max() == 6

    tx_arr = trim_nonperiodic(x_arr, (1.5, 1.5), op)
    ty_arr = trim_nonperiodic(y_arr, (1.5, 1.5), op)
    assert tx_arr.shape == (2, 5)
    assert tx_arr.min() == 0
    assert tx_arr.max() == 1
    assert ty_arr.min() == 2
    assert ty_arr.max() == 6

    tx_arr = trim_nonperiodic(x_arr, (2, 2), op)
    ty_arr = trim_nonperiodic(y_arr, (2, 2), op)
    assert tx_arr.shape == (1, 5)
    assert tx_arr.min() == 0
    assert tx_arr.max() == 0
    assert ty_arr.min() == 2
    assert ty_arr.max() == 6

    tx_arr = trim_nonperiodic(x_arr, (1.5, 1), op)
    ty_arr = trim_nonperiodic(y_arr, (1.5, 1), op)
    assert tx_arr.shape == (2, 6)
    assert tx_arr.min() == 0
    assert tx_arr.max() == 1
    assert ty_arr.min() == 1
    assert ty_arr.max() == 6


def test_interpolation():
    nx = 16
    sx = 1
    uniform = fourier_synthesis((nx,), (sx,), 0.8, rms_height=1.0, periodic=False)
    nonuniform = uniform.to_nonuniform()

    x = np.linspace(0, sx - sx / nx, 101)
    funiform = uniform.interpolate_linear()
    fnonuniform = nonuniform.interpolate_linear()

    intuniform = funiform(x)
    intnonuniform = fnonuniform(x)

    np.testing.assert_allclose(uniform.positions(), nonuniform.positions())
    np.testing.assert_allclose(uniform.heights(), nonuniform.heights())
    np.testing.assert_allclose(intuniform, intnonuniform)


def test_line_scans():
    nx = 128
    sx = 1
    topography = fourier_synthesis((nx,), (sx,), 0.8, rms_height=1.0, periodic=False)

    d1 = topography.derivative(n=1, distance=sx / 12)
    d2 = topography.to_nonuniform().derivative(n=1, distance=sx / 12)
    np.testing.assert_almost_equal(d1[0], d2[0])
    # Note: Only the first derivative value are identical because the leftmost point of the stencil differs for the
    # the other derivative values.


def test_mufft_fourier_derivative_vs_manual():
    nx, ny = 128, 128
    sx, sy = 1, 1

    topography = fourier_synthesis([nx, ny], (sx, sy), 0.8, rms_height=1.0)

    qx = 2 * np.pi * np.fft.fftfreq(nx, sx / nx).reshape(-1, 1)
    qy = 2 * np.pi * np.fft.fftfreq(ny, sy / ny).reshape(1, -1)

    if nx % 2 == 0:
        qx[int(nx / 2), 0] = 0
    if ny % 2 == 0:
        qy[0, int(ny / 2)] = 0

    spectrum = np.fft.fft2(topography.heights())
    dx = np.fft.ifft2(spectrum * (1j * qx))
    dy = np.fft.ifft2(spectrum * (1j * qy))

    dx = dx.real
    dy = dy.real

    dx2, dy2 = topography.fourier_derivative()

    np.testing.assert_allclose(dx, dx2)
    np.testing.assert_allclose(dy, dy2)


def test_derivative_with_undefined_data(file_format_examples, plot=False):
    t = read_topography(os.path.join(file_format_examples, "opd-1.opd"))
    assert t.has_undefined_data
    h = t.heights()
    dx, dy = t.derivative(1, distance=[0.001])
    (dx,) = dx
    (dy,) = dy
    assert np.sum(np.isfinite(h)) < np.prod(h.shape)
    assert np.sum(np.isfinite(dx)) < np.prod(dx.shape)
    assert np.sum(np.isfinite(dy)) < np.prod(dy.shape)

    if plot:
        import matplotlib.pyplot as plt

        plt.pcolormesh(h)
        plt.show()
        plt.pcolormesh(dx)
        plt.show()


ALL_DISCRETE_DERIVATIVES = [
    name for name, op in vars(Derivative).items() if isinstance(op, DiscreteDerivative)
]


@pytest.mark.parametrize("name", ALL_DISCRETE_DERIVATIVES)
def test_discrete_derivative_fourier_matches_stencil(name):
    # Applying the Fourier multiplier must equal applying the stencil on a
    # periodic grid
    op = getattr(Derivative, name)
    dim = len(op.lbounds)
    nb_grid_pts = (11, 8)[:dim]
    h = np.random.default_rng(0).random(nb_grid_pts)

    # Stencil applied directly: sum_k stencil[k] * h(x + lbounds + k)
    expected = np.zeros(nb_grid_pts)
    for k, coefficient in np.ndenumerate(op.stencil):
        displacement = op.lbounds + np.array(k)
        expected += coefficient * np.roll(h, -displacement, axis=tuple(range(dim)))

    phase = np.array(np.meshgrid(*[np.fft.fftfreq(n) for n in nb_grid_pts], indexing="ij"))
    multiplier = op.fourier(phase)
    assert multiplier.shape == nb_grid_pts
    np.testing.assert_allclose(np.fft.ifftn(np.fft.fftn(h) * multiplier).real, expected, atol=1e-12)


@pytest.mark.parametrize("name", ALL_DISCRETE_DERIVATIVES)
def test_discrete_derivative_matches_mugrid(name):
    _muGrid = pytest.importorskip("muGrid._muGrid")
    op = getattr(Derivative, name)
    mugrid_op = _muGrid.ConvolutionOperator(list(op.lbounds), op.stencil)
    np.testing.assert_array_equal(op.lbounds, np.asarray(mugrid_op.offset))
    np.testing.assert_array_equal(op.shape, mugrid_op.stencil_shape)
    np.testing.assert_allclose(op.stencil, np.asarray(mugrid_op.coefficients).reshape(op.shape))
    phase = np.random.default_rng(1).random((len(op.lbounds), 5, 4))
    np.testing.assert_allclose(op.fourier(phase), mugrid_op.fourier(phase), atol=1e-12)


def test_discrete_derivative_validation():
    with pytest.raises(ValueError):
        DiscreteDerivative([0, 0], [-1, 1])
    op = DiscreteDerivative([0], [-1, 1])
    with pytest.raises(ValueError):
        op.fourier(np.zeros((2, 4)))
    # Operators are shared and must not be modified accidentally
    with pytest.raises(ValueError):
        op.stencil[0] = 2
    with pytest.raises(ValueError):
        op.lbounds[0] = 2


def _derivative_from_interpolation(topography, n, scale_factor, op):
    """Reference: evaluate the interpolated heights at every stencil point"""
    nb_grid_pts = np.array(topography.nb_grid_pts)
    interpolator = topography.interpolate_linear()
    indices = np.indices(nb_grid_pts)
    result = np.zeros(nb_grid_pts)
    for k, coefficient in np.ndenumerate(op.stencil):
        if coefficient != 0:
            positions = [
                (i + (lower + o) * s) * p
                for i, lower, o, s, p in zip(indices, op.lbounds, k, scale_factor, topography.pixel_size)
            ]
            result += coefficient * interpolator(*positions, periodic=True)
    if not topography.is_periodic:
        result = trim_nonperiodic(result, scale_factor, op)
    direction = Derivative._operator_direction(op)
    return result / (scale_factor[direction] * topography.pixel_size[direction]) ** n


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("scale_factor", [(1, 1), (2, 3), (1.3, 2.8), (0.4, 0.3), (7.5, 9)])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_scaled_derivative_matches_interpolated_heights(n, scale_factor, periodic):
    # Large enough for several blocks of rows
    h = np.random.default_rng(2).random((600, 500))
    t = Topography(h, (3.0, 2.0), periodic=periodic)
    derivatives = t.derivative(n, scale_factor=[scale_factor])
    for (d,), op in zip(derivatives, Derivative._get_default_derivative_operator(n, 2)):
        reference = _derivative_from_interpolation(t, n, scale_factor, op)
        np.testing.assert_allclose(d, reference, atol=1e-9 * np.abs(reference).max())

    line = UniformLineScan(h[:, 0], 3.0, periodic=periodic)
    (d,) = line.derivative(n, scale_factor=[scale_factor[0]])
    op = Derivative._get_default_derivative_operator(n, 1)
    reference = _derivative_from_interpolation(line, n, scale_factor[:1], op)
    np.testing.assert_allclose(d, reference, atol=1e-9 * np.abs(reference).max())


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("scale_factor", [0.25, 0.75, 1.6])
def test_stencil_points_inside_the_interpolation_triangles(scale_factor, periodic):
    # x-difference displaced along y: its points are inside the lower (0.25) and the upper (0.75) triangle
    op = Derivative.DiscreteDerivative([0, 1], [[-1], [1]])
    t = Topography(np.random.default_rng(4).random((40, 30)), (3.0, 2.0), periodic=periodic)
    d = t.derivative(1, scale_factor=scale_factor, operator=op)
    interpolator = t.interpolate_linear()
    i, j = np.indices(t.nb_grid_pts)
    px, py = t.pixel_size
    reference = (interpolator((i + scale_factor) * px, (j + scale_factor) * py, periodic=True)
                 - interpolator(i * px, (j + scale_factor) * py, periodic=True)) / (scale_factor * px)
    if not periodic:
        reference = trim_nonperiodic(reference, (scale_factor, scale_factor), op)
    np.testing.assert_allclose(d, reference, atol=1e-12)


def test_stencil_larger_than_the_data():
    t = Topography(np.random.default_rng(3).random((5, 6)), (5.0, 6.0), periodic=True)
    dx, dy = t.derivative(1, scale_factor=13)
    np.testing.assert_allclose(dx * 13, np.roll(t.heights(), -13, axis=0) - t.heights())
    np.testing.assert_allclose(dy * 13, np.roll(t.heights(), -13, axis=1) - t.heights(), atol=1e-12)

    t = Topography(t.heights(), (5.0, 6.0), periodic=False)
    dx, dy = t.derivative(1, scale_factor=13)
    # The stencils of both directions are stored on 2 x 2 points, which are trimmed in both directions
    assert dx.shape == dy.shape == (0, 0)


@pytest.mark.parametrize("interpolation", ["disable", "linear"])
@pytest.mark.parametrize("dtype", [float, np.int32])
def test_undefined_point_makes_its_derivatives_undefined(interpolation, dtype):
    h = (100 * np.random.default_rng(4).random((8, 8))).astype(dtype)
    mask = np.zeros_like(h, dtype=bool)
    mask[4, 5] = True
    # The value under the mask must not enter any derivative
    h[4, 5] = 10000
    t = Topography(np.ma.masked_array(h, mask=mask), (8.0, 8.0), periodic=True)
    dx, dy = t.derivative(1, scale_factor=2, interpolation=interpolation)
    # Exactly the derivatives that involve the undefined point are undefined
    expected = np.zeros_like(mask)
    expected[[4, 2], 5] = True
    np.testing.assert_array_equal(np.ma.getmaskarray(dx), expected)
    expected = np.zeros_like(mask)
    expected[4, [5, 3]] = True
    np.testing.assert_array_equal(np.ma.getmaskarray(dy), expected)
    h = h.astype(float)
    np.testing.assert_allclose(dx[6], (h[0] - h[6]) / 2)
    assert abs(dx).max() < 100 and abs(dy).max() < 100


def test_undefined_point_with_interpolated_heights():
    h = np.random.default_rng(4).random((8, 8))
    mask = np.zeros_like(h, dtype=bool)
    mask[4, 5] = True
    t = Topography(np.ma.masked_array(h, mask=mask), (8.0, 8.0), periodic=True)
    # dx is h(x + 1.5, y) - h(x, y); the heights at x + 1 and x + 2 are interpolated
    (dx,), (dy,) = t.derivative(1, scale_factor=[(1.5, 1)])
    expected = np.zeros_like(mask)
    expected[[4, 3, 2], 5] = True
    np.testing.assert_array_equal(np.ma.getmaskarray(dx), expected)


def test_memory_of_derivative():
    """The derivatives are the only arrays of the size of the heights"""
    t = Topography(np.random.default_rng(5).random((1024, 1024)), (1.0, 1.0), periodic=False)
    for scale_factor in [1, 2.3]:
        tracemalloc.start()
        try:
            t.derivative(1, scale_factor=scale_factor)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # Two directions, and temporary arrays of blocks and boolean flags
        assert peak < 2.6 * t.heights().nbytes


def _traced_peak(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("shape", [(1, 400000), (400000, 1), (3, 150000)])
def test_memory_of_derivative_of_map_with_large_aspect_ratio(shape):
    # Blocks are bounded in both directions
    t = Topography(np.random.default_rng(1).random(shape), (1.0, 1.0), periodic=True)
    peak = _traced_peak(lambda: t.derivative(1, scale_factor=1.5))
    assert peak < 2.9 * t.heights().nbytes


def test_memory_of_derivative_with_undefined_data():
    # The heights are not copied to mark undefined points
    h = np.ma.masked_array(np.random.default_rng(1).random((600, 700)))
    h[13, 17] = np.ma.masked
    t = Topography(h, (1.0, 1.0), periodic=True)
    t.heights()
    peak = _traced_peak(lambda: t.derivative(1, scale_factor=1.5))
    assert peak < 2.9 * h.data.nbytes
    dx, dy = t.derivative(1)
    assert np.ma.getmaskarray(dx).sum() == 2 and np.ma.getmaskarray(dy).sum() == 2


def test_values_stored_at_undefined_points_do_not_matter():
    rng = np.random.default_rng(2)
    data = rng.random((12, 11))
    mask = rng.random((12, 11)) < 0.1
    results = []
    for fill in [0.0, np.inf, 1e300]:
        t = Topography(np.ma.masked_array(np.where(mask, fill, data), mask=mask), (1.0, 1.0))
        results += [t.derivative(2, scale_factor=1.3)]
    for dx, dy in results[1:]:
        for d, d0 in zip([dx, dy], results[0]):
            np.testing.assert_array_equal(np.ma.getmaskarray(d), np.ma.getmaskarray(d0))
            np.testing.assert_array_equal(d.compressed(), d0.compressed())


@pytest.mark.parametrize("nb_block_pts", [1, 7, 30, 10000])
def test_apply_stencil_does_not_depend_on_block_size(nb_block_pts):
    from SurfaceTopography.Uniform.Derivative import _apply_stencil
    rng = np.random.default_rng(3)
    heights = rng.random((9, 14))
    undefined = rng.random((9, 14)) < 0.1
    terms = {(0, 1): 0.3, (-2, 0): -1.0, (5, -3): 0.7}
    region = (slice(1, 8), slice(None))
    expected = _apply_stencil(np.where(undefined, np.nan, heights), terms, region, nb_block_pts=10 ** 6)
    np.testing.assert_allclose(_apply_stencil(heights, terms, region, undefined=undefined, nb_block_pts=nb_block_pts),
                               expected, rtol=1e-14)


@pytest.mark.parametrize("scale_factor", [2 ** -55, 1e-8, 0.3, 1.5, 7])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_derivatives_of_constant_heights_vanish(scale_factor, n):
    # Also for heights that are large compared to the step of the derivative
    t = UniformLineScan(np.full(16, 1e6), 16.0, periodic=True)
    np.testing.assert_array_equal(t.derivative(n, scale_factor=scale_factor), 0)
    t = Topography(np.full((8, 9), 1e6), (8.0, 9.0), periodic=True)
    for d in t.derivative(n, scale_factor=scale_factor):
        np.testing.assert_array_equal(d, 0)


@pytest.mark.parametrize("scale_factor", [2 ** -55, 1e-8, 0.3, 0.5])
@pytest.mark.parametrize("operator", [Derivative.first_1d, Derivative.first_central_1d])
def test_slope_of_ramp_at_small_scale_factors(scale_factor, operator):
    # The interpolation weights differ from one and zero by less than the
    # rounding error of one
    t = UniformLineScan(1e3 + np.arange(16.0), 16.0)
    np.testing.assert_allclose(t.derivative(1, scale_factor=scale_factor, operator=operator), 1, rtol=1e-12)
    t = Topography(1e3 + np.arange(8.0).reshape(-1, 1) + 2 * np.arange(9.0).reshape(1, -1), (8.0, 9.0))
    dx, dy = t.derivative(1, scale_factor=scale_factor)
    np.testing.assert_allclose(dx, 1, rtol=1e-12)
    np.testing.assert_allclose(dy, 2, rtol=1e-12)


def test_height_whose_weights_cancel_does_not_mask_derivative():
    # Central difference at half the grid spacing: the weights of the central
    # height cancel
    h = np.ma.masked_array(np.arange(9.0) ** 2, mask=np.arange(9) == 4)
    d = UniformLineScan(h, 9.0).derivative(1, scale_factor=0.5, operator=Derivative.first_central_1d)
    # ...and only the derivatives at its two neighbors are undefined
    np.testing.assert_array_equal(np.ma.getmaskarray(d), [False, False, True, False, True, False, False])
    np.testing.assert_allclose(d.compressed(), [2, 4, 8, 12, 14])


def test_finite_derivatives_whose_sum_overflows_are_not_masked():
    d = UniformLineScan(np.array([-1e308, 0, 1e308]), 3.0).derivative(1)
    assert not isinstance(d, np.ma.MaskedArray)
    np.testing.assert_allclose(d, [1e308, 1e308])


def test_operator_of_wrong_dimension_is_rejected():
    t = UniformLineScan(np.arange(8.0), 8.0)
    with pytest.raises(ValueError):
        t.derivative(1, operator=Derivative.first_2d_x)


def test_undefined_point_does_not_wrap_in_nonperiodic_line_scan():
    h = np.ma.masked_array(np.arange(7.0) ** 2, mask=[True] + [False] * 6)
    d = UniformLineScan(h, 7.0).derivative(1)
    np.testing.assert_array_equal(np.ma.getmaskarray(d), [True] + [False] * 5)
    np.testing.assert_allclose(d[1:], [3, 5, 7, 9, 11])
