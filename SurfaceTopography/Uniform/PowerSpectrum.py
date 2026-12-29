#
# Copyright 2019, 2023 Antoine Sanner
#           2018-2021 Lars Pastewka
#           2019 Michael Röttger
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
Power-spectral density for uniform topographies.
"""

import numpy as np

from ..Exceptions import NoReliableDataError, UndefinedDataError
from ..HeightContainer import UniformTopographyInterface
from ..Support import doi, fold_fft_half
from ..Support.Regression import bin_average, make_grid, resample, resample_radial
from .common import check_profile_decomposition, mean_over_profiles

# Lags for which the pairs of defined points carry less than this fraction of
# the total weight of the window are treated as lags without data
_MIN_PAIR_WEIGHT = 1e-10


def _wrap_lags(correlation, nb_grid_pts, axis):
    r"""
    Turn a linear correlation, given for the lags :math:`-(N-1), \dots, N-1`
    in the layout of an FFT of at least :math:`2N-1` points, into the
    circular correlation of :math:`N` points: lag :math:`d-N` is added to
    lag :math:`d`.
    """
    nb_fft_pts = correlation.shape[axis]
    if nb_fft_pts == nb_grid_pts:
        return correlation

    def lags(start, stop):
        return (slice(None),) * axis + (slice(start, stop),)

    wrapped = correlation[lags(0, nb_grid_pts)].copy()
    wrapped[lags(1, nb_grid_pts)] += correlation[lags(nb_fft_pts - nb_grid_pts + 1, nb_fft_pts)]
    return wrapped


def _power_spectrum_with_undefined_data(self, window, direction):
    r"""
    Squared magnitude of the discrete Fourier transform of the (windowed)
    heights of a topography with undefined data points, i.e. the estimate of
    what :math:`|\mathrm{FFT}(w h)|^2` would be if all heights were known.

    The squared magnitude of the transform of the windowed heights
    :math:`g = wh` is the transform of their correlation,

    .. math::

        |\mathrm{FFT}(g)|^2 = \mathrm{FFT}\left[c_{gg}\right], \qquad
        c_{ab}(d) = \sum_x a(x)\, b(x + d),

    and each lag :math:`d` of that correlation estimates the height-height
    correlation :math:`\langle h(x) h(x+d)\rangle`, weighted with the
    correlation :math:`c_{ww}(d)` of the window. Undefined points remove
    pairs of points from the sum. With the mask :math:`m` (1 at defined and
    0 at undefined points), :math:`W = mw` and :math:`g = Wh`, the pairs
    that remain have the weight :math:`c_{WW}(d)`, and

    .. math::

        |\mathrm{FFT}(wh)|^2 \approx \mathrm{FFT}\left[
            \frac{c_{gg}(d)}{c_{WW}(d)}\, c_{ww}(d)\right]

    rescales every lag to the weight that it has without undefined points.
    Lags without pairs of defined points do not contribute. This is the
    estimator of Parzen (1963) for amplitude-modulated data, with the window
    of the periodogram as lag window. It equals the periodogram if no point
    is undefined. Unlike the periodogram, it can be (slightly) negative.

    Correlations are circular for periodic topographies. For nonperiodic
    topographies they are computed for all lags with zero padding and
    wrapped onto the grid after rescaling, since the wavevectors of the
    discrete Fourier transform sample the transform of the wrapped
    correlation.

    Parameters
    ----------
    self : :obj:`Topography` or :obj:`UniformLineScan`
        Container with height information.
    window : str
        Window, see `power_spectrum_from_profile`.
    direction : {'x', 'radial'}
        'x' correlates along the profiles (line scans, or all profiles of a
        map; the pairs of all profiles are pooled) and 'radial' in two
        dimensions.

    Returns
    -------
    power : np.ndarray
        Estimate of :math:`|\mathrm{FFT}(wh)|^2` in the layout of the FFT;
        for the profiles of a map, the average over the profiles.

    References
    ----------
    E. Parzen, Sankhya A 25, 383-392 (1963)
    """
    # Imported here to keep the import of this module fast
    import scipy.fft

    if self.is_domain_decomposed:
        raise UndefinedDataError('This topography has undefined data (missing data points). Power-spectrum cannot be '
                                 'computed for domain-decomposed topographies with missing data points.')

    heights = self.heights()
    defined = np.logical_not(np.ma.getmaskarray(heights))
    if not defined.any():
        raise UndefinedDataError('This topography has no defined data points.')
    heights = np.where(defined, np.ma.getdata(heights), 0.0)

    # The (normalized) window as an array of the shape of the heights
    window_data = self.window(window=window, direction=direction).window_data
    if window_data is None:
        window_data = np.ones(heights.shape)
    elif window_data.ndim < heights.ndim:
        window_data = np.broadcast_to(window_data.reshape(-1, 1), heights.shape)

    axes = (0,) if direction == 'x' else (0, 1)
    nb_grid_pts = tuple(heights.shape[axis] for axis in axes)
    if self.is_periodic:
        nb_fft_pts = nb_grid_pts
    else:
        # Zero padding to at least 2N - 1 points separates the periodic images
        nb_fft_pts = tuple(scipy.fft.next_fast_len(2 * n - 1, real=True) for n in nb_grid_pts)

    def correlate(values):
        """Correlation of `values` with itself; summed over the profiles for direction 'x'"""
        spectrum = np.abs(scipy.fft.rfftn(values, s=nb_fft_pts, axes=axes)) ** 2
        if spectrum.ndim > len(axes):
            spectrum = spectrum.sum(axis=1)
        return scipy.fft.irfftn(spectrum, s=nb_fft_pts, axes=axes)

    masked_window = np.where(defined, window_data, 0.0)
    correlation = correlate(masked_window * heights)
    masked_window_correlation = correlate(masked_window)
    del masked_window
    window_correlation = correlate(window_data)

    # Rescale each lag to the weight that it has without undefined points
    has_pairs = masked_window_correlation > _MIN_PAIR_WEIGHT * window_correlation.flat[0]
    correlation *= window_correlation
    np.divide(correlation, masked_window_correlation, out=correlation, where=has_pairs)
    correlation[np.logical_not(has_pairs)] = 0.0

    for axis, n in enumerate(nb_grid_pts):
        correlation = _wrap_lags(correlation, n, axis)
    power = scipy.fft.fftn(correlation).real
    if heights.ndim > len(axes):
        # Mean over the profiles
        power /= heights.shape[1]
    return power


def _treat_undefined_data(self, undefined_data):
    """
    Apply the treatment of undefined data points that the power spectrum was
    asked for: return a topography without undefined data for 'interpolate',
    the topography itself for 'correlate' and raise for 'raise'.
    """
    if undefined_data not in ('interpolate', 'correlate', 'raise'):
        raise ValueError(f"Unknown treatment of undefined data '{undefined_data}'.")
    if not self.has_undefined_data:
        return self
    if undefined_data == 'raise':
        raise UndefinedDataError('This topography has undefined data (missing data points). Pass '
                                 "`undefined_data='interpolate'` or `undefined_data='correlate'` to compute its "
                                 'power spectrum.')
    if undefined_data == 'interpolate':
        return self.interpolate_undefined_data()
    return self


@doi('10.1088/2051-672X/aa51f8')
def power_spectrum_from_profile(self, window=None, reliable=True, resampling_method='bin-average',
                                collocation='log', nb_points=None, nb_points_per_decade=10,
                                undefined_data='interpolate'):
    r"""
    Compute the one-dimensional power spectral density (PSD) of a line scan,
    or the average of the 1D PSDs of all profiles (along :math:`x`) of a
    topography map, from the FFT of the heights on a uniform grid.

    The PSD is

    .. math::

        C^\text{1D}(q_k) = \frac{1}{L}\,|\tilde h(q_k)|^2, \qquad
        \tilde h(q_k) = \Delta x \sum_{i=0}^{N-1} h_i e^{-i q_k x_i},

    with :math:`q_k = 2\pi k/L`. The values at :math:`+q_k` and
    :math:`-q_k` are averaged; wavevectors :math:`0 \le q_k < \pi/\Delta x`
    are returned. For topography maps, the PSDs of all profiles are averaged.

    Parameters
    ----------
    self : :obj:`Topography` or :obj:`UniformLineScan`
        Container with height information.
    window : str, optional
        Window for eliminating edge effects, see scipy.signal.get_window.
        The window is normalized such that the mean of its square is one.
        For line scans, it is applied along :math:`x`; for topography maps,
        the rotationally symmetric 2D window of
        :func:`SurfaceTopography.FFTTricks.get_window_2D` is applied.
        (Default: no window for periodic topographies, 'hann' window for
        nonperiodic topographies)
    reliable : bool, optional
        Only return data deemed reliable, i.e. wavevectors
        :math:`q < 2\pi/\lambda_c`, where :math:`\lambda_c` is the short
        reliability cutoff. (Default: True)
    resampling_method : {None, 'bin-average'}, optional
        None returns the PSD on the wavevectors of the FFT, 'bin-average'
        averages it within bins. (Default: 'bin-average')
    collocation : {'log', 'quadratic', 'linear', array_like}, optional
        Resampling grid. 'log' yields collocation points equally spaced on
        a log scale, 'quadratic' yields bins equally spaced in :math:`q^2`
        and 'linear' yields linear bins. An array specifies the bin edges
        explicitly. (Default: 'log')
    nb_points : int, optional
        Number of bins for averaging. For 'log' collocation, the number of
        bins is determined from `nb_points_per_decade` if set to None;
        'linear' and 'quadratic' collocation require this argument.
        (Default: None)
    nb_points_per_decade : int, optional
        Number of points per decade for log-spaced collocation points.
        (Default: 10)
    undefined_data : {'interpolate', 'correlate', 'raise'}, optional
        Treatment of undefined (missing) data points. 'interpolate' fills
        them with a harmonic function (see `interpolate_undefined_data`)
        and computes the PSD of the result. The PSD then is too small at
        large wavevectors, by about the fraction of undefined points.
        'correlate' estimates the PSD from the pairs of defined points, see
        the notes. This is unbiased, but noisy (and possibly negative)
        where the PSD is small compared to its largest values. 'raise'
        raises `UndefinedDataError`. (Default: 'interpolate')

    Returns
    -------
    q : np.ndarray or np.ma.MaskedArray
        Wavevectors. Bins without data are masked for 'bin-average'.
        (Units: 1/length)
    C : np.ndarray or np.ma.MaskedArray
        Power spectral density. (Units: length³)

    Notes
    -----
    With `undefined_data='correlate'`, the square of the Fourier transform
    is replaced by the transform of the correlation of the windowed
    heights, in which every distance is rescaled by the weight of the pairs
    of points that undefined data removed,

    .. math::

        |\tilde h(q_k)|^2 \to \Delta x^2\, \mathrm{FFT}\left[
            \frac{c_{gg}(d)}{c_{WW}(d)}\, c_{ww}(d)\right], \qquad
        c_{ab}(d) = \sum_i a_i b_{i+d},

    with the window :math:`w`, :math:`W = w` at defined and :math:`W = 0`
    at undefined points and :math:`g = Wh`. For topography maps, the sums
    run over the pairs of all profiles. This is the PSD above if no point
    is undefined.

    References
    ----------
    T. D. B. Jacobs, T. Junge, L. Pastewka, Surf. Topogr. Metrol. Prop. 5,
    013001 (2017), https://doi.org/10.1088/2051-672X/aa51f8

    E. Parzen, Sankhya A 25, 383-392 (1963)
    """
    self = _treat_undefined_data(self, undefined_data)
    check_profile_decomposition(self)

    try:
        nx, ny = self.nb_grid_pts
        sx, sy = self.physical_sizes
    except ValueError:
        nx, = self.nb_grid_pts
        sx, = self.physical_sizes

    dq = 2 * np.pi / sx
    q = dq * np.arange(nx // 2)

    if self.has_undefined_data:
        # Estimate from the pairs of defined points; this already is the mean
        # over the profiles
        C_raw = (sx / nx) ** 2 / sx * _power_spectrum_with_undefined_data(self, window, 'x')

        def profile_mean(values):
            return values
    else:
        def profile_mean(values):
            return mean_over_profiles(self, values)

        h = self.window(window=window, direction='x').heights()

        # Compute FFT and normalize
        fourier_topography = sx / nx * np.fft.fft(h, axis=0)

        # This is the raw power spectral density
        C_raw = (np.abs(fourier_topography) ** 2) / sx

    # Fold +q and -q branches. Note: Entry q=0 appears just once, hence
    # exclude from average!
    C_all = fold_fft_half(C_raw, nx)

    if resampling_method is None:
        # Only keep reliable data
        short_cutoff = self.short_reliability_cutoff(2 * sx / nx) if reliable else None
        if short_cutoff is not None:
            mask = q < 2 * np.pi / short_cutoff
            if mask.sum() <= 1:  # There is always q=0 in there
                raise NoReliableDataError('Dataset contains no reliable data.')
            q = q[mask]
            C_all = C_all[mask]
        return q, profile_mean(C_all)
    else:
        short_cutoff = 2 * np.pi / self.short_reliability_cutoff(2 * sx / nx) if reliable else np.pi * nx / sx
        if isinstance(collocation, str) and collocation == 'log':
            # Exclude zero distance because that does not work on a log-scale
            q = q[1:]
            C_all = C_all[1:]
        # All profiles share the same wavevectors, so the bin average over
        # all profiles equals the bin average of their mean
        C_all = profile_mean(C_all)
        # The smallest positive wavevector limits the resampling range; note
        # that q = 0 has either been stripped above (log collocation) or
        # carries the (uninteresting) mean of the topography. Using q[1]
        # here would discard the fundamental mode when q = 0 has already
        # been stripped.
        q, _, C, _ = resample(q, C_all, min_value=np.min(q[q > 0]), max_value=short_cutoff, collocation=collocation,
                              nb_points=nb_points, nb_points_per_decade=nb_points_per_decade, method=resampling_method)
        return q, C


@doi('10.1088/2051-672X/aa51f8')
def power_spectrum_from_area(self, window=None, reliable=True, collocation='log', nb_points=None,
                             nb_points_per_decade=10, return_map=False, resampling_method='bin-average',
                             undefined_data='interpolate'):
    r"""
    Compute the two-dimensional power spectral density (PSD) of a
    topography map from its 2D FFT and average it radially.

    The PSD is

    .. math::

        C^\text{2D}(\mathbf q) = \frac{1}{L_x L_y}\,|\tilde h(\mathbf q)|^2,
        \qquad
        \tilde h(\mathbf q) = \Delta x \Delta y \sum_{i,j} h_{ij}
        e^{-i(q_x x_i + q_y y_j)}.

    The radial average :math:`C^\text{iso}(q)` is the average over all
    wavevectors :math:`\mathbf q` whose magnitude falls into a bin. Bins
    extend up to :math:`\pi\min(1/\Delta x, 1/\Delta y)`, or up to
    :math:`2\pi/\lambda_c` if a short reliability cutoff :math:`\lambda_c`
    is known and `reliable` is True.

    Parameters
    ----------
    self : :obj:`Topography`
        Container storing the (two-dimensional) topography map.
    window : str, optional
        Window for eliminating edge effects. The rotationally symmetric 2D
        window of :func:`SurfaceTopography.FFTTricks.get_window_2D` is
        applied, normalized such that the mean of its square is one.
        (Default: no window for periodic topographies, 'hann' window for
        nonperiodic topographies)
    reliable : bool, optional
        Only return data deemed reliable. (Default: True)
    collocation : {'log', 'quadratic', 'linear', array_like}, optional
        Resampling grid. 'log' yields collocation points equally spaced on
        a log scale, 'quadratic' yields bins equally spaced in :math:`q^2`
        (similar number of wavevectors per bin) and 'linear' yields linear
        bins. An array specifies the bin edges explicitly. (Default: 'log')
    nb_points : int, optional
        Number of bins for averaging. For 'log' collocation, the number of
        bins is determined from `nb_points_per_decade` if set to None;
        'linear' and 'quadratic' collocation require this argument.
        (Default: None)
    nb_points_per_decade : int, optional
        Number of points per decade for log-spaced collocation points.
        (Default: 10)
    return_map : bool, optional
        Return full 2D power spectrum map. (Default: False)
    resampling_method : {'bin-average'}, optional
        'bin-average' for averaging within bins. (Default: 'bin-average')
    undefined_data : {'interpolate', 'correlate', 'raise'}, optional
        Treatment of undefined (missing) data points. 'interpolate' fills
        them with a harmonic function (see `interpolate_undefined_data`)
        and computes the PSD of the result. The PSD then is too small at
        large wavevectors, by about the fraction of undefined points.
        'correlate' estimates the PSD from the pairs of defined points, see
        the notes. This is unbiased, but noisy (and possibly negative)
        where the PSD is small compared to its largest values. 'raise'
        raises `UndefinedDataError`. (Default: 'interpolate')

    Returns
    -------
    q : np.ndarray or np.ma.MaskedArray
        Wavevectors. Bins without data are masked for 'bin-average'.
        (Units: 1/length)
    C : np.ndarray or np.ma.MaskedArray
        Radially averaged power spectral density. (Units: length⁴)
    C_qk : np.ndarray, optional
        Full 2D power spectral density in the layout of `np.fft.fft2`,
        only returned if `return_map` is True. (Units: length⁴)

    Notes
    -----
    With `undefined_data='correlate'`, the square of the Fourier transform
    is replaced by the transform of the two-dimensional correlation of the
    windowed heights, in which every distance vector is rescaled by the
    weight of the pairs of points that undefined data removed; see
    `power_spectrum_from_profile`.

    References
    ----------
    T. D. B. Jacobs, T. Junge, L. Pastewka, Surf. Topogr. Metrol. Prop. 5,
    013001 (2017), https://doi.org/10.1088/2051-672X/aa51f8

    E. Parzen, Sankhya A 25, 383-392 (1963)
    """
    self = _treat_undefined_data(self, undefined_data)

    nx, ny = self.nb_grid_pts
    sx, sy = self.physical_sizes

    # Radial averaging is meaningful up to the smaller of the two Nyquist
    # frequencies; using only the x-Nyquist would make the result depend on
    # the orientation of the map for anisotropic pixels
    qmax = np.pi * min(nx / sx, ny / sy)

    if reliable:
        # The reliability cutoff can only lower qmax; a lateral resolution
        # finer than the grid does not extend the spectrum beyond Nyquist
        short_cutoff = self.short_reliability_cutoff()
        if short_cutoff is not None:
            qmax = min(qmax, 2 * np.pi / short_cutoff)

    if self.has_undefined_data:
        # Estimate from the pairs of defined points
        C_qk = self.area_per_pt ** 2 / (sx * sy) * _power_spectrum_with_undefined_data(self, window, 'radial')
    else:
        h = self.window(window=window, direction='radial').heights()

        if self.is_domain_decomposed:
            return _power_spectrum_from_area_decomposed(self, h, qmax, collocation, nb_points, nb_points_per_decade,
                                                        return_map, resampling_method)

        # Compute FFT and normalize
        surface_qk = self.area_per_pt * np.fft.fft2(h)
        C_qk = abs(surface_qk) ** 2 / (sx * sy)  # pylint: disable=invalid-name

    # Radial average
    q_val, q_edges, C_val, _ = resample_radial(C_qk, physical_sizes=(2 * np.pi * nx / sx, 2 * np.pi * ny / sy),
                                               collocation=collocation, nb_points=nb_points,
                                               nb_points_per_decade=nb_points_per_decade, max_radius=qmax,
                                               method=resampling_method)

    if return_map:
        return q_val, C_val, C_qk
    else:
        return q_val, C_val


def _power_spectrum_from_area_decomposed(self, h, qmax, collocation, nb_points, nb_points_per_decade, return_map,
                                         resampling_method):
    """
    Radially averaged PSD of a domain-decomposed topography from the
    distributed FFT. The Fourier coefficients are distributed over the
    processes and only one half of them along x is stored (real-to-complex
    transform); coefficients that also stand for their complex conjugate
    count twice in the radial average, which therefore equals the average
    over the full Fourier grid.
    """
    if return_map:
        raise NotImplementedError("The PSD map of domain-decomposed topographies is not available.")
    if resampling_method != 'bin-average':
        raise ValueError(f"Unknown resampling method '{resampling_method}'.")
    nx, ny = self.nb_grid_pts
    sx, sy = self.physical_sizes

    fft = self.make_fft()
    real_field = fft.real_space_field("power_spectrum_real")
    fourier_field = fft.fourier_space_field("power_spectrum_fourier")
    real_field.p[...] = h
    fft.fft(real_field, fourier_field)
    C_qk = np.abs(self.area_per_pt * fourier_field.p) ** 2 / (sx * sy)

    # Wavevectors of the local Fourier coefficients; fftfreq is in units of
    # inverse grid points. (The wavevectors are computed from integer indices
    # exactly as in `resample_radial`, such that values on bin edges end up
    # in the same bins as in the serial computation.)
    fx, fy = np.asarray(fft.fftfreq)
    kx = np.abs(np.round(fx * nx))
    ky = np.abs(np.round(fy * ny))
    qx = 2 * np.pi * nx / sx / nx * kx
    qy = 2 * np.pi * ny / sy / ny * ky
    q = np.sqrt(qx ** 2 + qy ** 2)
    # Coefficients at q_x = 0 and at the Nyquist wavevector along x are their
    # own complex conjugates
    weights = np.where((kx == 0) | (2 * kx == nx), 1.0, 2.0)

    # Same grid as `resample_radial` for the serial computation, including
    # the floating-point arithmetic of the lower bin edge
    min_value = min(2 * np.pi * nx / sx / nx, 2 * np.pi * ny / sy / ny)
    if min_value >= qmax:
        raise NoReliableDataError('Dataset contains no reliable data.')
    collocation_points, bin_edges = make_grid(collocation, min_value, qmax, nb_points=nb_points,
                                              nb_points_per_decade=nb_points_per_decade)
    q_val, C_val, _ = bin_average(collocation_points, bin_edges, q.ravel(), C_qk.ravel(),
                                  weights=weights.ravel(), communicator=self.communicator)
    return q_val, C_val


def fftfreq(t, meshgrid=True):
    r"""
    Compute and return the grid of wavevectors :math:`q_k = 2\pi k/L`
    corresponding to `np.fft.fft` (2D: `np.fft.fft2`).

    Parameters
    ----------
    t : UniformLineScan or Topography
        Container with height information.
    meshgrid : bool, optional
        If True, return wavevectors as a meshgrid for 2D topographies.
        If False, return separate 1D arrays. (Default: True)

    Returns
    -------
    qx : array_like
        Wavevectors in the x-direction. (Units: 1/length)
    qy : array_like, optional
        Wavevectors in the y-direction, only returned for 2D topographies.
        (Units: 1/length)
    """

    qx = 2 * np.pi * np.fft.fftfreq(
        t.nb_grid_pts[0],
        t.physical_sizes[0] / t.nb_grid_pts[0])
    if t.dim == 1:
        return qx
    elif t.dim == 2:
        qy = 2 * np.pi * np.fft.fftfreq(
            t.nb_grid_pts[1],
            t.physical_sizes[1] / t.nb_grid_pts[1])

        if meshgrid:
            qx, qy = np.meshgrid(qx, qy, indexing='ij')
        return qx, qy


def wavevectors_norm2(t, meshgrid=True):
    r"""
    Compute the norm (magnitude) :math:`|\mathbf q|` of the wavevectors
    returned by `fftfreq`. (Despite the name, this is the 2-norm, not its
    square.)

    Parameters
    ----------
    t : UniformLineScan or Topography
        Container with height information.
    meshgrid : bool, optional
        If True, return wavevector norms as a meshgrid for 2D topographies.
        If False, the wavevectors are computed without meshgrid before taking
        the norm. (Default: True)

    Returns
    -------
    q : array_like
        Norm of the wavevectors. (Units: 1/length)
    """
    if t.dim == 1:
        return np.abs(t.fftfreq(meshgrid=meshgrid))
    else:
        qx, qy = t.fftfreq(meshgrid=meshgrid)
        return np.sqrt(qx ** 2 + qy ** 2)


UniformTopographyInterface.register_function("fftfreq", fftfreq)
UniformTopographyInterface.register_function("wavevectors_norm2", wavevectors_norm2)


# Register analysis functions from this module
UniformTopographyInterface.register_function('power_spectrum_from_profile', power_spectrum_from_profile,
                                             domain_decomposition=True)
UniformTopographyInterface.register_function('power_spectrum_from_area', power_spectrum_from_area,
                                             domain_decomposition=True)
