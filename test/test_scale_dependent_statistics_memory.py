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
`scale_dependent_statistical_property` computes and reduces the derivatives
one scale at a time, so its memory does not grow with the number of scales,
and its results are those of computing all scales at once.
"""

import tracemalloc

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import NonuniformLineScan, Topography, UniformLineScan


def _all_scales_at_once(t, func, n, threshold=4, **scale_kwargs):
    """The previous algorithm: the derivatives at all scales, then `func`."""
    d = t.derivative(n=n, **scale_kwargs)
    if t.dim == 1:
        return np.array(
            [func(_d if len(_d) >= threshold else np.nan) for _d in d]
        )
    return np.array(
        [
            func(
                *[
                    _d if len(_d.flatten()) >= threshold else np.nan
                    for _d in (dx, dy)
                ]
            )
            for dx, dy in zip(*d)
        ]
    )


def _msq(x, y=None):
    return np.mean(x * x) if y is None else np.mean(x * x + y * y)


@pytest.fixture
def map2d():
    rng = np.random.default_rng(7)
    return Topography(rng.standard_normal((48, 40)), (4.8, 4.0), periodic=False)


@pytest.fixture
def line():
    rng = np.random.default_rng(8)
    return UniformLineScan(rng.standard_normal(200), 20.0, periodic=True)


@serial_only
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("n", [1, 2])
def test_map_matches_all_scales_at_once(periodic, n):
    rng = np.random.default_rng(1)
    t = Topography(rng.standard_normal((48, 40)), (4.8, 4.0), periodic=periodic)
    distance = np.array([0.2, 0.35, 0.7, 1.3])

    d, v = t.scale_dependent_statistical_property(
        _msq, n=n, distance=distance, reliable=False
    )

    np.testing.assert_array_equal(d, distance)
    np.testing.assert_allclose(
        v, _all_scales_at_once(t, _msq, n, distance=distance)
    )


@serial_only
def test_map_scale_factors_match_all_scales_at_once(map2d):
    scale_factor = [1, 2, 3.5, 5]

    d, v = map2d.scale_dependent_statistical_property(
        _msq, scale_factor=scale_factor, reliable=False
    )

    np.testing.assert_allclose(d, np.array(scale_factor) * np.mean(map2d.pixel_size))
    np.testing.assert_allclose(
        v, _all_scales_at_once(map2d, _msq, 1, scale_factor=scale_factor)
    )


@serial_only
def test_line_scan_matches_all_scales_at_once(line):
    distance = [0.2, 0.5, 1.1, 3.0]

    d, v = line.scale_dependent_statistical_property(
        _msq, distance=distance, reliable=False
    )

    np.testing.assert_allclose(
        v, _all_scales_at_once(line, _msq, 1, distance=distance)
    )


@serial_only
def test_nonuniform_line_scan_matches_all_scales_at_once():
    x = np.sort(np.random.default_rng(3).uniform(0, 10, 120))
    t = NonuniformLineScan(x, np.sin(x))
    distance = [0.3, 0.8, 2.0]

    d, v = t.scale_dependent_statistical_property(_msq, distance=distance)

    np.testing.assert_allclose(v, _all_scales_at_once(t, _msq, 1, distance=distance))


@serial_only
def test_too_few_points_give_nan_per_scale(map2d):
    """The threshold is applied to each scale on its own."""
    distance = [0.2, 3.9]  # the second leaves a strip of a few points

    _, v = map2d.scale_dependent_statistical_property(
        _msq, distance=distance, reliable=False, threshold=500
    )

    assert np.isfinite(v[0])
    assert np.isnan(v[1])


@serial_only
def test_any_iterable_of_distances(map2d):
    distance = [0.2, 0.7, 1.3]

    _, from_list = map2d.scale_dependent_statistical_property(
        _msq, distance=distance, reliable=False
    )
    _, from_generator = map2d.scale_dependent_statistical_property(
        _msq, distance=(x for x in distance), reliable=False
    )

    np.testing.assert_allclose(from_generator, from_list)


@serial_only
def test_a_single_distance_returns_a_single_value(map2d):
    d, v = map2d.scale_dependent_statistical_property(_msq, distance=0.7)

    assert d == 0.7
    assert np.ndim(v) == 0
    np.testing.assert_allclose(v, _all_scales_at_once(map2d, _msq, 1, distance=[0.7])[0])


@serial_only
def test_progress_reaches_the_total_and_never_goes_back(map2d):
    calls = []
    map2d.scale_dependent_statistical_property(
        _msq,
        distance=[0.2, 0.7, 1.3],
        reliable=False,
        progress_callback=lambda i, n: calls.append((i, n)),
    )

    (total,) = {n for _, n in calls}
    steps = [i for i, _ in calls]
    assert steps == sorted(steps)
    assert steps[-1] == total
    assert total == 3 * 2  # three scales, two directions


@serial_only
def test_memory_does_not_grow_with_the_number_of_scales():
    """At most one scale's derivatives are alive at a time. Computing all
    scales at once needed one array the size of the topography per scale and
    direction."""
    rng = np.random.default_rng(5)
    t = Topography(rng.standard_normal((256, 256)), (256.0, 256.0), periodic=False)

    def peak(nb_scales):
        distance = np.linspace(2, 60, nb_scales)
        tracemalloc.start()
        try:
            t.scale_dependent_statistical_property(
                _msq, distance=distance, reliable=False
            )
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    few, many = peak(2), peak(40)
    heights_bytes = t.heights().nbytes
    # 40 scales x 2 directions at once would be 80 arrays of the heights' size
    assert many < few + 4 * heights_bytes
    assert many < 20 * heights_bytes


@serial_only
@pytest.mark.parametrize(
    "scale_factor, distance", [([1, 2], [0.2, 0.4]), (2, 0.4), ([1, 2], 0.4)]
)
def test_scale_factor_and_distance_together_are_rejected(map2d, scale_factor, distance):
    with pytest.raises(ValueError, match="either `scale_factor` or `distance`"):
        map2d.scale_dependent_statistical_property(
            _msq, scale_factor=scale_factor, distance=distance, reliable=False
        )


@serial_only
@pytest.mark.parametrize(
    "scales", [dict(distance=[0.2, 0.7]), dict(scale_factor=[1, 2]), dict()]
)
def test_the_reference_is_collected_however_scales_are_given(map2d, scales):
    dois = set()
    map2d.scale_dependent_statistical_property(
        _msq, reliable=False, dois=dois, **scales
    )

    assert "10.1016/j.apsadv.2021.100190" in dois
