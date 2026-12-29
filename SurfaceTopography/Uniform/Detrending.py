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
# SOFTWARE.
#

r"""
Polynomial trends of uniform line scans and topographies and the `detrend`
pipeline step that removes them.

Trends are polynomials in the normalized coordinates :math:`\xi = x/L_x`
and :math:`\eta = y/L_y`, i.e. :math:`\xi_i = i/N_x` on the grid. The
coefficients therefore all carry the unit of the heights.
"""

import numpy as np

from SurfaceTopography.UniformLineScanAndTopography import (
    DecoratedUniformTopography, HeightsView, UniformTopographyInterface)


def polyfit_line_scan(self, deg):
    r"""
    Compute the polynomial that, if subtracted, minimizes the rms height of a
    uniform line scan.

    Solves the discrete least-squares problem

    .. math::

        \min_{\{a_k\}} \sum_i \left( h_i - \sum_{k=0}^n a_k \xi_i^k \right)^2

    with :math:`\xi_i = x_i / L` over all defined (unmasked) data points.

    Parameters
    ----------
    self : :obj:`UniformLineScan`
        Line scan container object.
    deg : int
        Degree :math:`n` of the polynomial.

    Returns
    -------
    a : np.ndarray
        Coefficients :math:`a_0, \dots, a_n` (lowest order first, in units
        of the heights).
    """
    x, h = self.positions_and_heights()
    x /= self.physical_sizes[0]
    # Exclude undefined (masked) data points from the fit; np.polyfit on a
    # masked array would silently fit the raw values under the mask
    mask = np.ma.getmaskarray(h)
    if mask.any():
        x = x[~mask]
        h = np.asarray(h[~mask])
    coeffs = np.polyfit(x, h, deg)
    return np.array(coeffs)[::-1]


#: Number of grid points of a topography that are fitted or detrended at a time
_BLOCK_SIZE = 2**16


def _row_blocks(shape):
    """
    Slices that split the first axis of a two-dimensional array of shape
    `shape` into blocks of about `_BLOCK_SIZE` values, at least one row each.
    """
    nx, ny = shape
    rows = max(1, _BLOCK_SIZE // max(1, ny))
    return [slice(i, min(i + rows, nx)) for i in range(0, nx, rows)]


def _normalized_coordinates(self):
    """
    Normalized coordinates :math:`x/L_x, y/L_y` of the grid points of the
    local subdomain, as two one-dimensional arrays.
    """
    if self.is_domain_decomposed:
        return [(s + np.arange(n)) / N
                for s, n, N in zip(self.subdomain_locations, self.nb_subdomain_grid_pts, self.nb_grid_pts)]
    # Pipeline steps that change the grid (e.g. downsampling) report the
    # subdomain of their parent; serial data spans the full grid
    return [np.arange(N) / N for N in self.nb_grid_pts]


def _design_matrix(x, y, deg, mask=None):
    """
    Design matrix of the polynomial of degree `deg` on the grid spanned by
    the one-dimensional arrays `x` and `y`: one row per grid point that is
    not masked, one column per coefficient, in the order of the coefficients.
    """
    x, y = np.meshgrid(x, y, indexing='ij')
    if mask is None:
        x, y = x.ravel(), y.ravel()
    else:
        x, y = x[~mask], y[~mask]
    columns = [np.ones_like(x), x, y]
    if deg == 2:
        columns += [x * x, y * y, x * y]
    return np.column_stack(columns)


def _polyfit_topography(self, deg, full_output=False):
    """
    Least-squares coefficients of the polynomial of degree `deg`.

    The design matrix of all data points takes several times the memory of
    the heights. The problem is therefore reduced block by block with a
    tall-skinny QR decomposition (TSQR): the triangular factor of the
    augmented matrix [A, b] of the points seen so far is stacked on the rows
    of the next block and factorized again. Domain-decomposed topographies
    combine the factors of all processes in the same way. The final factor is
    an isometric transformation of the global [A, b], so its least-squares
    problem has the same (minimum-norm) solution and the same conditioning as
    the global problem; the normal equations would square the condition
    number.
    """
    heights = self.heights()
    x, y = _normalized_coordinates(self)
    mask = np.ma.getmask(heights)
    mask = None if mask is np.ma.nomask else mask
    data = np.ma.getdata(heights)

    nb_coeffs = 3 if deg == 1 else 6
    factor = np.empty((0, nb_coeffs + 1))
    nb_points = 0
    for rows in _row_blocks(data.shape):
        block_mask = None if mask is None else mask[rows]
        location_matrix = _design_matrix(x[rows], y, deg, block_mask)
        offsets = data[rows].ravel() if mask is None else data[rows][~block_mask]
        nb_points += len(offsets)
        augmented = np.column_stack([location_matrix, offsets])
        factor = np.linalg.qr(np.concatenate([factor, augmented]), mode='r')
    if self.is_domain_decomposed:
        factor = np.concatenate(self.communicator.allgather(factor))
        nb_points = sum(self.communicator.allgather(nb_points))
    # Singular values are cut off relative to the number of data points, as
    # `lstsq` does by default for the full design matrix
    rcond = np.finfo(float).eps * max(nb_points, nb_coeffs)
    coeffs = np.linalg.lstsq(factor[:, :-1], factor[:, -1], rcond=rcond)[0]
    if full_output:
        return coeffs, _design_matrix(x, y, deg, mask)
    return coeffs


def polyfit1_topography(self, full_output=False):
    r"""
    Compute the tilt plane that, if subtracted, minimizes the rms height of
    the surface. The tilt plane is parameterized as

    .. math::

        p(\xi, \eta) = h_0 + m \xi + n \eta

    with normalized coordinates :math:`\xi = x/L_x`, :math:`\eta = y/L_y`.
    The coefficients solve the linear least-squares problem
    :math:`\min \sum_{ij} (h_{ij} - p(\xi_i, \eta_j))^2` over all defined
    (unmasked) data points.

    Parameters
    ----------
    self : :obj:`Topography`
        Height information.
    full_output : bool, optional
        If True, also return the design matrix of the least-squares
        problem. (Default: False)

    Returns
    -------
    coeffs : np.ndarray
        Coefficients :math:`h_0, m, n` (in this order and in units of the
        heights; the slopes are :math:`m/L_x` and :math:`n/L_y`).
    location_matrix : np.ndarray
        Design matrix, only returned if `full_output` is True.
    """
    return _polyfit_topography(self, 1, full_output=full_output)


def polyfit2_topography(self, full_output=False):
    r"""
    Compute the second-order polynomial that, if subtracted, minimizes the
    rms height of the surface,

    .. math::

        p(\xi, \eta) = a_0 + a_1 \xi + a_2 \eta + a_3 \xi^2 + a_4 \eta^2 + a_5 \xi \eta

    with normalized coordinates :math:`\xi = x/L_x`, :math:`\eta = y/L_y`.
    The coefficients solve the linear least-squares problem
    :math:`\min \sum_{ij} (h_{ij} - p(\xi_i, \eta_j))^2` over all defined
    (unmasked) data points.

    Parameters
    ----------
    self : :obj:`Topography`
        Height information.
    full_output : bool, optional
        If True, also return the design matrix of the least-squares
        problem. (Default: False)

    Returns
    -------
    coeffs : np.ndarray
        Coefficients :math:`a_0, \dots, a_5` in the order given above (in
        units of the heights).
    location_matrix : np.ndarray
        Design matrix, only returned if `full_output` is True.
    """
    return _polyfit_topography(self, 2, full_output=full_output)


def polyfit_topography(self, deg):
    """
    Compute the detrending polynomial that, if subtracted, minimizes the rms
    height of a topography. See `polyfit1_topography` and
    `polyfit2_topography`.

    Parameters
    ----------
    self : :obj:`Topography`
        Topography container object.
    deg : int
        Degree of the polynomial, 1 or 2.

    Returns
    -------
    coeffs : np.ndarray
        Three (`deg` = 1) or six (`deg` = 2) coefficients.
    """
    if deg == 1:
        return polyfit1_topography(self)
    elif deg == 2:
        return polyfit2_topography(self)
    else:
        raise NotImplementedError(
            f"Fitting detrending planes is only supported for polynomials of degree 1 and 2, not {deg}.")


def polyfit(self, deg):
    """
    Compute the polynomial that, if subtracted, minimizes the rms height of
    a uniform line scan or topography. Positions enter as the normalized
    coordinates :math:`x/L_x` (and :math:`y/L_y`).

    Parameters
    ----------
    self : :obj:`UniformLineScan` or :obj:`Topography`
        Container object.
    deg : int
        Degree of the polynomial. Arbitrary for line scans, 1 or 2 for
        topographies.

    Returns
    -------
    coeffs : np.ndarray
        Coefficients, lowest order first. For topographies see
        `polyfit1_topography` and `polyfit2_topography` for the order.
    """
    if self.dim == 1:
        return polyfit_line_scan(self, deg)
    elif self.dim == 2:
        return polyfit_topography(self, deg)
    else:
        raise RuntimeError(f'Unknown dimension {self.dim}.')


def _detrend_1d_slope_coeffs(self):
    """
    Coefficients [a0, a1] of the line whose slope is the mean finite
    difference slope (this minimizes the rms slope of the detrended line
    scan); a0 makes the mean of the detrended line scan zero.
    """
    sl = self.parent_topography.derivative(1, periodic=False).mean()
    n, = self.nb_grid_pts
    s, = self.physical_sizes
    grad = sl * s
    return [self.parent_topography.mean() - grad * (n - 1) / (2 * n), sl * s]


def _detrend_2d_slope_coeffs(self):
    """
    Coefficients [a0, a1x, a1y] of the plane whose slopes are the mean
    finite difference slopes in x and y (this minimizes the rms gradient of
    the detrended topography); a0 makes the mean of the result zero.
    """
    slx, sly = self.parent_topography.derivative(1, periodic=False)
    slx = slx.mean()
    sly = sly.mean()
    nx, ny = self.nb_grid_pts
    sx, sy = self.physical_sizes
    return [self.parent_topography.mean() - slx * sx * (nx - 1) / (2 * nx) - sly * sy * (ny - 1) / (2 * ny),
            slx * sx, sly * sy]


def _subtract_polynomial(block, x, y, coeffs):
    """
    The heights `block` at the normalized coordinates `x` (first axis) and
    `y` (second axis) minus the polynomial of degree zero, one or two with
    coefficients `coeffs`.
    """
    x = x.reshape((-1, 1))
    if len(coeffs) == 1:
        a0, = coeffs
        return block - a0
    elif len(coeffs) == 3:
        a0, a1x, a1y = coeffs
        return block - a0 - a1x * x - a1y * y
    elif len(coeffs) == 6:
        h0, m, n, mm, nn, mn = coeffs
        return block - h0 - m * x - n * y - mm * (x * x) - nn * (y * y) - mn * (x * y)
    raise RuntimeError('Unknown size of coefficients tuple for 2D topographies.')


class _DetrendedHeights(HeightsView):
    """Heights of a map minus a polynomial, see `HeightsView`"""

    def __init__(self, parent, coordinates, coeffs):
        super().__init__(parent)
        self._x, self._y = coordinates
        self._coeffs = coeffs

    @property
    def dtype(self):
        # That of a window: a constant may leave the type of the heights
        # as it is, the coordinates of a polynomial make it float
        # (An empty window, since masked heights are not promoted as plain
        # ones are.)
        block = self._parent[:0, :0]
        return _subtract_polynomial(block, self._x[:0], self._y[:0], self._coeffs).dtype

    def _evaluate(self, block, key):
        return _subtract_polynomial(block, self._x[key[0]], self._y[key[1]], self._coeffs)


class DetrendedUniformTopography(DecoratedUniformTopography):
    """
    Remove a polynomial trend from a uniform line scan or topography. The
    trend is a polynomial in the normalized coordinates :math:`x/L_x` (and
    :math:`y/L_y`) whose coefficients are determined according to
    `detrend_mode`; the result is the parent heights minus this polynomial.

    Note on periodicity: Detrended topographies are periodic if the parent
    is periodic and only a constant is subtracted ('mean', 'center',
    'median'); otherwise `is_periodic` is False.
    """

    _supports_domain_decomposition = True

    _detrend_functions = {
        'mean': lambda self: [self.parent_topography.mean()],
        # alias of 'mean'
        'center': lambda self: [self.parent_topography.mean()],
        'median': lambda self: [self.parent_topography.median()],
        'rms-tilt': lambda self: self.parent_topography.polyfit(1),
        # alias of 'rms-tilt'
        'height': lambda self: self.parent_topography.polyfit(1),
        'mad-tilt': lambda self: self.parent_topography.mad_polyfit(1),
        'slope': lambda self: _detrend_1d_slope_coeffs(self) if self.dim == 1 else _detrend_2d_slope_coeffs(self),
        'rms-curvature': lambda self: self.parent_topography.polyfit(2),
        # alias of 'rms-curvature'
        'curvature': lambda self: self.parent_topography.polyfit(2),
        'mad-curvature': lambda self: self.parent_topography.mad_polyfit(2),
    }

    @property
    def _processing_step_name(self):
        if len(self._coeffs) == 1:
            return "offset removal"
        if self._detrend_mode == "slope":
            return "tilt removal"
        if self.dim == 2 and len(self._coeffs) == 3:
            return "plane fit"
        return "polynomial levelling"

    def _processing_step_call(self):
        # The mode can be changed after the step was created. Coefficients
        # that were passed in, not fitted, are part of the call.
        kwargs = {"detrend_mode": self._detrend_mode}
        if self.__dict__.get("_coeffs_given", False):
            kwargs["coeffs"] = [float(c) for c in self._coeffs]
        return "detrend", (), kwargs

    def _processing_step_parameters(self):
        return {
            "detrend_mode": self._detrend_mode,
            "order": {1: 0, 2: 1, 3: 1 if self.dim == 2 else 2, 6: 2}.get(len(self._coeffs)),
            "coefficients": self._coeffs,
        }

    def __init__(self, topography, detrend_mode='height', coeffs=None, info={}):
        """
        Note on periodicity: Detrended topographies are periodic if the
        parent is periodic and only a constant is subtracted ('mean',
        'center', 'median'); otherwise `is_periodic` is False.

        Parameters
        ----------
        topography : :obj:`UniformLineScan` or :obj:`Topography`
            Topography to be detrended.
        detrend_mode : str, optional
            'mean' (alias 'center'): subtract the mean height, no tilt
            correction.
            'median': subtract the median height, no tilt correction.
            'rms-tilt' (alias 'height'): subtract the plane that minimizes the
            rms height.
            'mad-tilt': subtract the plane that minimizes the median absolute
            deviation of the heights.
            'slope': subtract the plane that minimizes the rms slope.
            'rms-curvature' (alias 'curvature'): subtract the second-order
            polynomial that minimizes the rms height.
            'mad-curvature': subtract the second-order polynomial that
            minimizes the median absolute deviation of the heights.
            (Default: 'height')
        coeffs : array_like, optional
            Coefficients of the detrending polynomial in normalized
            coordinates, in the order returned by `polyfit`. If given,
            `detrend_mode` is not used to compute them. (Default: None)
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """
        super().__init__(topography, info=info)
        self._detrend_mode = detrend_mode
        self._coeffs = coeffs
        self._coeffs_given = coeffs is not None
        if self._coeffs is None:
            self._detrend()

    def _detrend(self):
        try:
            self._coeffs = self._detrend_functions[self._detrend_mode](self)
        except KeyError:
            raise ValueError(f"Unsupported detrend mode '{self._detrend_mode}' for uniform line scans or topographies.")

    def __getstate__(self):
        """ is called and the returned object is pickled as the contents for
            the instance
        """
        state = super().__getstate__(), self._detrend_mode, self._coeffs, self._coeffs_given
        return state

    def __setstate__(self, state):
        """ Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        # (States pickled before version 1.33 do not say whether the
        # coefficients were passed in)
        superstate, self._detrend_mode, self._coeffs, *given = state
        self._coeffs_given = given[0] if given else False
        super().__setstate__(superstate)

    @property
    def coeffs(self):
        return self._coeffs

    @property
    def detrend_mode(self):
        return self._detrend_mode

    @detrend_mode.setter
    def detrend_mode(self, detrend_mode):
        self._detrend_mode = detrend_mode
        self._coeffs_given = False
        self._detrend()

    @property
    def is_periodic(self):
        """
        Subtracting a constant ('mean', 'center', 'median') preserves the
        periodicity of the parent; subtracting a tilt or curvature does not.
        """
        if len(self._coeffs) == 1:
            return self.parent_topography.is_periodic
        else:
            return False

    def heights(self):
        """ Computes the combined profile.
        """
        if len(self._coeffs) == 1:
            a0, = self._coeffs
            return self.parent_topography.heights() - a0
        elif self.dim == 1:
            nx, = self.nb_grid_pts
            x = np.arange(self.nb_grid_pts[0]) / nx
            if len(self._coeffs) == 2:
                a0, a1 = self._coeffs
                return self.parent_topography.heights() - a0 - a1 * x
            elif len(self._coeffs) == 3:
                a0, a1, a2 = self._coeffs
                return self.parent_topography.heights() - a0 - a1 * x - a2 * x * x
            else:
                raise RuntimeError('Unknown size of coefficients tuple for line scans.')
        else:  # self.dim == 2
            if len(self._coeffs) not in {3, 6}:
                raise RuntimeError('Unknown size of coefficients tuple for 2D topographies.')
            return self._subtract_polynomial(self.parent_topography.heights())

    def _subtract_polynomial(self, heights):
        """
        Two-dimensional array `heights` minus the detrending polynomial of
        degree one or two. Computed block by block, so that nothing but the
        result has the size of the heights.
        """
        x, y = _normalized_coordinates(self)
        result = np.empty(heights.shape, dtype=np.result_type(heights.dtype, float))
        # The mask of the result: that of the heights and, where a
        # coefficient is masked (slopes of a map without a defined
        # derivative), of the polynomial
        mask = None
        for rows in _row_blocks(heights.shape):
            block = _subtract_polynomial(heights[rows], x[rows], y, self._coeffs)
            result[rows] = np.ma.getdata(block)
            if np.ma.getmask(block) is not np.ma.nomask:
                if mask is None:
                    mask = np.zeros(heights.shape, dtype=bool)
                mask[rows] = np.ma.getmaskarray(block)
        if np.ma.isMaskedArray(heights) or mask is not None:
            result = np.ma.masked_array(result, mask=np.ma.nomask if mask is None else mask)
            if np.ma.isMaskedArray(heights):
                result.fill_value = heights.fill_value
        return result

    def heights_view(self):
        """
        The detrended heights as an array that is evaluated window by window,
        see :class:`HeightsView`: the polynomial is subtracted from the window
        asked for only.
        """
        if self.dim != 2 or getattr(type(self), "heights") is not DetrendedUniformTopography.heights:
            return super().heights_view()
        return _DetrendedHeights(self.parent_topography.heights_view(), _normalized_coordinates(self), self._coeffs)

    def stringify_plane(self, fmt=lambda x: str(x)):
        """
        Return a string giving the expression for the detrending polynomial.
        `x` and `y` in this expression are the normalized coordinates
        :math:`x/L_x` and :math:`y/L_y`.

        Parameters
        ----------
        fmt : callable, optional
            Function that converts a coefficient to a string.
            (Default: str)
        """

        str_coeffs = [fmt(x) for x in self._coeffs]
        if self.dim == 1:
            if len(self._coeffs) == 1:
                h0, = str_coeffs
                return h0
            elif len(self._coeffs) == 2:
                return '{0} + {1} x'.format(*str_coeffs)
            elif len(self._coeffs) == 3:
                return '{0} + {1} x + {2} x^2'.format(*str_coeffs)
            else:
                raise RuntimeError(
                    'Unknown physical_sizes of coefficients tuple.')
        else:
            if len(self._coeffs) == 1:
                h0, = str_coeffs
                return h0
            elif len(self._coeffs) == 3:
                return '{0} + {1} x + {2} y'.format(*str_coeffs)
            elif len(self._coeffs) == 6:
                return '{0} + {1} x + {2} y + {3} x^2 + {4} y^2 + {5} xy' \
                    .format(*str_coeffs)
            else:
                raise RuntimeError(
                    'Unknown physical_sizes of coefficients tuple.')

    @property
    def curvatures(self):
        r"""
        Curvature(s) of the detrending polynomial in physical units (inverse
        length).

        Returns
        -------
        curvatures : tuple
            :math:`(\rho,)` with :math:`\rho = 1 / R = \partial^2 p/\partial x^2` for
            line scans, :math:`(\rho_{xx}, \rho_{yy}, \rho_{xy})` for
            topographies. Zero for modes without second-order terms.
        """

        if self.dim == 1:
            if len(self._coeffs) == 3:
                sx, = self.physical_sizes
                return 2 * self._coeffs[2] / sx ** 2,
            elif len(self._coeffs) in {1, 2}:
                return 0,
            else:
                raise RuntimeError('Unknown size of coefficients tuple.')
        else:
            if len(self._coeffs) == 6:
                sx, sy = self.physical_sizes
                return 2 * self._coeffs[3] / sx ** 2, 2 * self._coeffs[4] / sy ** 2, 2 * self._coeffs[5] / (sx * sy)
            elif len(self._coeffs) in {1, 3}:
                return 0, 0, 0
            else:
                raise RuntimeError('Unknown size of coefficients tuple.')


UniformTopographyInterface.register_function('polyfit', polyfit, domain_decomposition=True)
UniformTopographyInterface.register_function('detrend', DetrendedUniformTopography)
