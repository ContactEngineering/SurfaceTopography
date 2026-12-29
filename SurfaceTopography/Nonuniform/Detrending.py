#
# Copyright 2018, 2020, 2024 Lars Pastewka
#           2019 Antoine Sanner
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
Polynomial trends of nonuniform line scans and the `detrend` pipeline step
that removes them. In contrast to uniform data, trends are polynomials in the
absolute position :math:`x`, and the fits treat the line scan as the
piecewise-linear interpolant of its data points.
"""

import numpy as np
from numpy.polynomial import polynomial as npoly

from SurfaceTopography.HeightContainer import NonuniformLineScanInterface
from SurfaceTopography.NonuniformLineScan import DecoratedNonuniformTopography


def polyfit(self, deg):
    r"""
    Compute the detrending plane that, if subtracted, minimizes the rms height
    of the surface. The detrending plane is parameterized as a polynomial:

    .. math::

        p(x) = \sum_{k=0}^n a_k x^k

    The values of :math:`a_k` are returned by this function.

    The rms height of the surface is given by (see `rms_height`)

    .. math::

        h_\text{rms}^2 = \frac{1}{3L} \sum_{i=0}^{N-2} \left( h_i^2 + h_{i+1}^2 + h_i h_{i+1} \right) \Delta x_i

    where :math:`N` is the total number of data points. Hence we need to solve the following minimization problem:

    .. math::

        \min_{\{a_k\}} \left\{ \frac{1}{3L} \sum_{i=0}^{N-2} \left[ (h_i - p(x_i))^2 + (h_{i+1} - p(x_{i+1}))^2 + (h_i - p(x_i))(h_{i+1} - p(x_{i+1})) \right] \Delta x_i \right\}

    This is the exact integral of the square of the piecewise-linear
    interpolant of the residual :math:`h_i - p(x_i)`; for :math:`n \le 1` it
    equals :math:`\int (h(x) - p(x))^2\,dx` of the piecewise-linear profile.
    Setting the derivatives with respect to :math:`a_k` to zero gives the
    system of linear equations (one for each :math:`k`)

    .. math::

        \sum_{i=0}^{N-2} \left( \left[ 2h_i + h_{i+1} \right] x_i^k + \left[ 2h_{i+1} + h_i \right] x_{i+1}^k \right) \Delta x_i = \sum_{l=0}^n a_l \sum_{i=0}^{N-2} \left( 2x_i^{k+l} + 2x_{i+1}^{k+l} + x_i^k x_{i+1}^l + x_{i+1}^k x_i^l \right) \Delta x_i

    The system is assembled and solved in coordinates centered on the scan,
    :math:`x - (x_0 + x_{N-1})/2`, and the coefficients are then transformed
    back to monomials of :math:`x`. Raw monomials make the system
    ill-conditioned when the scan is short compared to its distance from
    :math:`x = 0`.

    Parameters
    ----------
    self : :obj:`NonuniformLineScan`
        SurfaceTopography object containing height information.
    deg : int
        Degree of polynomial :math:`n`.

    Returns
    -------
    a : array
        Array with coefficients :math:`a_0, \dots, a_n` (lowest order
        first) of the polynomial in the absolute position :math:`x`.
    """  # noqa: E501
    x, h = self.positions_and_heights()
    # Solve the normal equations in coordinates centered on the scan:
    # raw monomials x^k make the system ill-conditioned when the scan
    # is short compared to its distance from x = 0. The coefficients
    # are transformed back to monomials of the absolute position below.
    x0 = (x[0] + x[-1]) / 2
    xs = x - x0
    dx = np.diff(xs)
    k = np.arange(deg + 1).reshape(-1, 1)
    b = np.sum(((2 * h[:-1] + h[1:]) * xs[:-1] ** k +
                (2 * h[1:] + h[:-1]) * xs[1:] ** k) * dx,
               axis=1)
    L = k.reshape(1, -1, 1)
    k = k.reshape(-1, 1, 1)
    A = np.sum((2 * xs[:-1] ** (k + L) + 2 * xs[1:] ** (k + L) +
                xs[:-1] ** k * xs[1:] ** L + xs[1:] ** k * xs[:-1] ** L) * dx,
               axis=2)
    a = np.linalg.solve(A, b)
    # Expand p(x) = sum_k a_k (x - x0)^k into monomial coefficients of x.
    # (numpy's polypow trims trailing zeros, hence the copy into a
    # fixed-size output array.)
    p = np.zeros(deg + 1)
    for n, a_n in enumerate(a):
        term = a_n * npoly.polypow([-x0, 1.0], n)
        p[:len(term)] += term
    return p


def _slope_detrend_coeffs(topography):
    """
    Compute the coefficients [a0, a1] that minimize the rms slope of the
    detrended profile and center it around zero.

    The constant slope that minimizes the rms slope is the length-weighted
    mean of the derivative, i.e. (h(x_max) - h(x_min)) / (x_max - x_min).
    (A plain mean over the per-segment slopes would weight each segment
    equally, irrespective of its length.) The offset a0 removes the mean of
    the tilt-corrected profile; note that the trend a0 + a1 x is evaluated
    at the absolute positions x, which do not necessarily start at zero.
    """
    x, h = topography.positions_and_heights()
    a1 = (h[-1] - h[0]) / (x[-1] - x[0])
    a0 = topography.mean() - a1 * (x[0] + x[-1]) / 2
    return [a0, a1]


class DetrendedNonuniformTopography(DecoratedNonuniformTopography):
    """
    Remove a polynomial trend from a nonuniform line scan. The trend is a
    polynomial in the absolute position :math:`x` whose coefficients are
    determined according to `detrend_mode`; the result is the parent heights
    minus this polynomial.

    Note on periodicity: Detrended line scans are periodic if the parent
    is periodic and only a constant is subtracted ('mean', 'center',
    'median'); otherwise `is_periodic` is False.
    """

    _detrend_functions = {
        'mean': lambda self: [self.parent_topography.mean()],
        # alias of 'mean'
        'center': lambda self: [self.parent_topography.mean()],
        'median': lambda self: [self.parent_topography.median()],
        'rms-tilt': lambda self: self.parent_topography.polyfit(1),
        # alias of 'rms-tilt'
        'height': lambda self: self.parent_topography.polyfit(1),
        'mad-tilt': lambda self: self.parent_topography.mad_polyfit(1),
        'slope': lambda self: _slope_detrend_coeffs(self.parent_topography),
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
        r"""
        Parameters
        ----------
        topography : :obj:`NonuniformLineScan`
            Line scan to be detrended.
        detrend_mode : str, optional
            'mean' (alias 'center'): center the line scan to its mean, no
            trend correction.
            'median': center the line scan to its median, no trend
            correction.
            'rms-tilt' (alias 'height'): adjust slope such that rms height is
            minimized.
            'mad-tilt': adjust slope such that the median absolute deviation
            of the heights is minimized.
            'slope': adjust slope such that rms slope is minimized.
            'rms-curvature' (alias 'curvature'): adjust slope and curvature
            such that rms height is minimized.
            'mad-curvature': adjust slope and curvature such that the median
            absolute deviation of the heights is minimized.
            (Default: 'height')
        coeffs : array-like, optional
            Coefficients :math:`a_0, a_1, \dots` of the detrending
            polynomial in the absolute position :math:`x`. If given,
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
            raise ValueError("Unsupported detrend mode '{}' for line scans.".format(self._detrend_mode))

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
    def coeffs(self, ):
        return self._coeffs

    @property
    def detrend_mode(self, ):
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

    @property
    def x_range(self):
        return self.parent_topography.x_range

    def positions(self):
        return self.parent_topography.positions()

    def heights(self):
        """ Computes the combined profile.
        """
        if len(self._coeffs) == 1:
            a0, = self._coeffs
            return self.parent_topography.heights() - a0
        x = self.positions()
        if len(self._coeffs) == 2:
            a0, a1 = self._coeffs
            return self.parent_topography.heights() - a0 - a1 * x
        elif len(self._coeffs) == 3:
            a0, a1, a2 = self._coeffs
            return self.parent_topography.heights() - a0 - a1 * x - a2 * x * x
        else:
            raise RuntimeError('Unknown physical_sizes of coefficients '
                               'tuple.')

    def stringify_plane(self, fmt=lambda x: str(x)):
        """
        Return a string giving the expression for the detrending polynomial
        in the absolute position `x`.

        Parameters
        ----------
        fmt : callable, optional
            Function that converts a coefficient to a string.
            (Default: str)
        """
        str_coeffs = [fmt(x) for x in self._coeffs]
        if len(self._coeffs) == 1:
            h0, = str_coeffs
            return h0
        elif len(self._coeffs) == 2:
            return '{0} + {1} x'.format(*str_coeffs)
        elif len(self._coeffs) == 3:
            return '{0} + {1} x + {2} x^2'.format(*str_coeffs)
        else:
            raise RuntimeError('Unknown physical_sizes of coefficients '
                               'tuple.')

    @property
    def curvatures(self):
        r"""
        Curvature :math:`(\rho,)`, :math:`\rho = \partial^2 p/\partial x^2`,
        of the detrending polynomial (inverse length); zero for modes
        without second-order term.
        """
        if len(self._coeffs) == 3:
            return 2 * self._coeffs[2],
        else:
            return 0,


NonuniformLineScanInterface.register_function('polyfit', polyfit)

NonuniformLineScanInterface.register_function('detrend', DetrendedNonuniformTopography)
