#
# Copyright 2020-2022, 2024 Lars Pastewka
#           2021 Paul Strauch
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

import logging
from collections import defaultdict

import numpy as np

from ..Exceptions import NoReliableDataError
from .SurfaceContainer import SurfaceContainer

_log = logging.getLogger(__name__)


def scale_dependent_statistical_property(
    self,
    func,
    n,
    unit,
    nb_points_per_decade=10,
    distances=None,
    reliable=True,
    progress_callback=None,
    **kwargs,
):
    r"""
    Compute statistical properties of a topography container (i.e. of a set of
    topographies and line scans) at specific scales. These properties are
    statistics of derivatives carried out at specific scales, as computed
    using the `derivative` pipeline function of the topography and/or line
    scan.

    The specific statistical properties is computed by the `func` argument.
    The output of `func` needs to be homogeneous, i.e. if an array is returned,
    this array must have the same size independent of the derivative data that
    is fed into `func`. The results of `func` are averaged over all topographies
    and/or line scans with each topography/line scan weighted equally. (The
    underlying assumption is that a topography/line scan represents a
    statistically independent dataset.)

    All topographies/line scans are converted to the same unit given by the
    `unit` argument before analysis.

    A topography contributes at distance :math:`\lambda` only if
    :math:`n\,\lambda_\text{min} < \lambda < \lambda_\text{max}`, where
    :math:`\lambda_\text{max}` is the upper bound of its bandwidth and
    :math:`\lambda_\text{min}` the lower bound of its bandwidth or, if
    `reliable` is True, its short reliability cutoff :math:`\lambda_c` if that
    is larger. The factor :math:`n` (the order of the derivative) accounts for
    the stencil of an :math:`n`-th derivative spanning :math:`n` grid
    intervals (see https://doi.org/10.1016/j.apsadv.2021.100190).

    Parameters
    ----------
    self : SurfaceContainer
        Container object containing the underlying data sets.
    func : callable
        The function that computes the statistical properties:

            ``func(dx, dy=None) -> np.ndarray``

        A function taking the derivative in x-direction and optionally the
        derivative in y-direction (only for topographies, i.e. maps). The
        function needs to be able to ignore the second argument as a container
        can be a mixture of topographies and line scans. The function can
        return a scalar value or an array, but the array size must be fixed.
    n : int
        Order of derivative.
    unit : str
        Unit of the distance array. All topographies are converted to this
        unit before the derivative is computed.
    nb_points_per_decade : int, optional
        Number of points per decade in length for automatic grid construction.
        (Default: 10)
    distances : float or np.ndarray, optional
        Characteristic distances at which the derivatives are computed. This
        is the overall length of the underlying stencil of lowest truncation
        order, not the effective grid spacing used by this stencil. (For a
        topography with grid spacing px, the corresponding scale factor is
        given by distance / (n * px) where n is the order of the derivative.)
        If this is an array, then the statistical property is computed at
        each of these distances. If None, the distances are chosen
        automatically on a logarithmic grid. (Default: None)
    reliable : bool, optional
        Only incorporate data deemed reliable. (Default: True)
    progress_callback : func, optional
        Function taking iteration and the total number of iterations as
        arguments for progress reporting. (Default: None)

    Returns
    -------
    distances : np.ndarray
        Distances at which the statistical property is reported. If
        `distances` was given, these are exactly the requested distances;
        otherwise these are the points of the automatic logarithmic grid at
        which at least one topography contributes data. (Units: `unit`)
    statistical_fingerprint : np.ndarray or np.ma.masked_array
        Array containing the result of `func`, averaged over all topographies
        and line scans that contribute at the respective distance (NaN
        results are ignored). If `distances` was given, then this is a
        masked array whose mask is True for distances without data.

    Raises
    ------
    NoReliableDataError
        If no topography contributes data.

    Examples
    --------
    This example yields the variance of the scale-dependent slope in the
    x-direction at three distances. (The mean square of the slope,
    `np.mean(x * x)`, at distance :math:`\lambda` is related to the
    height-difference autocorrelation function through
    :math:`2A(\lambda)/\lambda^2`.)

    Note that the statistics function (the lambda expression below) needs to be
    able to accept one argument (for line scans) and two arguments
    (for topographies).

    >>> d, s = c.scale_dependent_statistical_property(lambda x, y=None: np.var(x), n=1, distances=[0.1, 1.0, 10], unit='um')
    """  # noqa: E501
    results = defaultdict(list)
    empty = None
    for i, topography in enumerate(self):
        if progress_callback is not None:
            progress_callback(i, len(self))

        topography = topography.to_unit(unit)

        # Only compute the statistical property for distances that actually exist for
        # this specific topography...
        lower, upper = topography.bandwidth()
        # ...and that are reliable
        if reliable:
            short_cutoff = topography.short_reliability_cutoff()
            if short_cutoff is None:
                short_cutoff = 0
            lower = max(short_cutoff, lower)

        if distances is None:
            if lower >= upper:
                _log.warning(f"Topography {topography} contributes no data to average.")
                continue

            # The automatic grid must include the full decades, i.e. 0.01, 0.1, 1, 10,
            # 100, etc. as values. This ensures that the grid of subsequent calculations
            # are aligned.
            lower_decade, upper_decade = int(np.floor(np.log10(lower))), int(
                np.ceil(np.log10(upper))
            )
            existing_distances = np.logspace(
                lower_decade,
                upper_decade,
                (upper_decade - lower_decade) * nb_points_per_decade + 1,
            )
            unique_distance_index = lower_decade * nb_points_per_decade + np.arange(
                len(existing_distances)
            )
        else:
            # `distances` may be a scalar
            existing_distances = np.atleast_1d(np.asarray(distances, dtype=float))
            unique_distance_index = np.arange(len(existing_distances))
        # For the factor n see 10.1016/j.apsadv.2021.100190
        m = np.logical_and(existing_distances > n * lower, existing_distances < upper)
        existing_distances = existing_distances[m]
        unique_distance_index = unique_distance_index[m]

        # Are there any distances left?
        if len(existing_distances) > 0:
            # Yes! Let's compute the statistical properties at these scales
            _, stat = topography.scale_dependent_statistical_property(
                func,
                n=n,
                distance=existing_distances,
                reliable=reliable,
                **kwargs,
            )
            # Append results to our return values. (Note: do not reuse the
            # outer loop variable `i` here.)
            for j, e, s in zip(unique_distance_index, existing_distances, stat):
                if empty is None:
                    empty = np.zeros_like(s) * np.nan
                results[j] += [(e, s)]
        else:
            _log.warning(f"Topography {topography} contributes no data to average.")

    if progress_callback is not None:
        progress_callback(len(self), len(self))

    if len(results) == 0:
        raise NoReliableDataError("Container contains no reliable data.")

    if distances is not None:
        # If distances are specified by the user, we return exactly those distances; whether data actually exists is
        # indicated through the mask of a masked array
        distances = np.atleast_1d(np.asarray(distances, dtype=float))
        data = np.array(
            [
                (
                    np.nanmean([r[1] for r in results[i]], axis=0)
                    if i in results
                    else empty
                )
                for i in range(len(distances))
            ]
        )
        mask = np.ones_like(data, dtype=bool)
        mask[[i in results for i in range(len(distances))]] = False
        return distances, np.ma.masked_array(data, mask=mask)
    else:
        # If distances are not specified by the user, the distance array contains only distances where data exists
        sorted_results = sorted(results.items(), key=lambda x: x[0])
        distances = np.array([x[1][0][0] for x in sorted_results])
        properties = np.array(
            [np.nanmean([r[1] for r in vals], axis=0) for i, vals in sorted_results]
        )
        return distances, properties


SurfaceContainer.register_function(
    "scale_dependent_statistical_property", scale_dependent_statistical_property
)
