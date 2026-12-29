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
Tests of `heights_view`: the heights of a pipeline, window by window
"""

import os
import tempfile
import tracemalloc

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography import Topography, UniformLineScan, read_topography
from SurfaceTopography.UniformLineScanAndTopography import (
    DecoratedUniformTopography, HeightsView, ScaledUniformTopography)

pytestmark = pytest.mark.usefixtures("comm")

_KEYS = [
    slice(10, 50),
    (slice(0, 300, 3), slice(5, 150, 2)),
    (slice(None), slice(7, 9)),
    (slice(280, None),),
    slice(None),
    # Not made of slices only: all heights are evaluated
    5,
    (3, slice(None)),
    Ellipsis,
    (slice(2, 9), 4),
]


def _heights(masked):
    rng = np.random.default_rng(0)
    heights = rng.standard_normal((300, 200)) + np.linspace(0, 7, 300)[:, None]
    if masked:
        heights = np.ma.masked_array(heights, mask=rng.random(heights.shape) < 0.05)
    return heights


def _assert_same(a, b):
    np.testing.assert_allclose(np.ma.filled(a, 0), np.ma.filled(b, 0), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))


_PIPELINES = {
    "data": lambda t: t,
    "center": lambda t: t.detrend("center"),
    "height": lambda t: t.detrend("height"),
    "slope": lambda t: t.detrend("slope"),
    "curvature": lambda t: t.detrend("curvature"),
    "scale": lambda t: t.scale(2.5),
    "unit": lambda t: t.to_unit("µm"),
    "chain": lambda t: t.scale(2.5).detrend("curvature").to_unit("µm").detrend("height"),
    "given": lambda t: t.detrend(coeffs=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    # A step without windows of its own between two that have them
    "transposed": lambda t: t.detrend("height").transpose().detrend("curvature"),
}


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pipeline", list(_PIPELINES))
def test_windows_are_those_of_the_heights(pipeline, masked):
    t = _PIPELINES[pipeline](Topography(_heights(masked), (3.0, 2.0), unit="nm"))
    heights = t.heights()
    view = t.heights_view()
    assert isinstance(view, HeightsView)
    assert view.shape == heights.shape
    assert view.ndim == 2
    assert len(view) == len(heights)
    assert view.dtype == heights.dtype
    for key in _KEYS:
        if pipeline == "transposed":
            key = key[::-1] if isinstance(key, tuple) and len(key) == 2 else key
            if isinstance(key, slice) or isinstance(key, tuple) and len(key) == 1:
                continue
        _assert_same(view[key], heights[key])
    all_heights = view.materialize()
    _assert_same(all_heights, heights)
    assert np.ma.isMaskedArray(all_heights) == np.ma.isMaskedArray(heights)
    np.testing.assert_allclose(np.asarray(view), np.ma.filled(heights, np.nan))


def test_data_is_not_copied():
    heights = _heights(False)
    t = Topography(heights, (3.0, 2.0))
    assert np.shares_memory(t.heights_view()[10:20], heights)
    assert t.heights_view().materialize() is t.heights()
    # Neither by a conversion to the same unit
    t = Topography(heights, (3.0, 2.0), unit="nm").to_unit("nm")
    assert np.shares_memory(t.heights_view()[10:20], heights)


def test_masked_slopes_mask_the_window():
    """A map whose slopes are undefined has undefined detrended heights"""
    heights = np.ma.masked_array(np.arange(9.0).reshape(3, 3), mask=np.eye(3, dtype=bool))
    heights.mask[1] = True
    t = Topography(heights, (1.0, 1.0)).detrend("slope")
    _assert_same(t.heights_view()[0:2], t.heights()[0:2])
    _assert_same(t.heights_view().materialize(), t.heights())


def test_a_step_that_computes_its_heights_differently_is_evaluated():
    class Negated(ScaledUniformTopography):
        def heights(self):
            return -self.parent_topography.heights()

    class Shifted(DecoratedUniformTopography):
        def heights(self):
            return self.parent_topography.heights() + 1

    heights = _heights(False)
    t = Topography(heights, (3.0, 2.0), unit="nm")
    for step in (Negated(t, unit="µm"), Shifted(t)):
        view = step.heights_view()
        assert type(view) is HeightsView
        _assert_same(view[5:9], step.heights()[5:9])


def test_line_scans():
    t = UniformLineScan(np.arange(20.0) ** 2, 4.0, unit="nm").detrend("curvature").to_unit("µm")
    view = t.heights_view()
    assert view.shape == (20,)
    _assert_same(view[3:11:2], t.heights()[3:11:2])
    _assert_same(view[7], t.heights()[7])
    _assert_same(view.materialize(), t.heights())


def test_windows_of_a_decomposed_topography(comm):
    """The windows are those of the heights of the process"""
    nx, ny = 23, 17
    heights = np.random.default_rng(5).standard_normal((nx, ny)) + np.linspace(0, 3, nx)[:, None]
    step = nx // comm.size
    start = comm.rank * step
    nb_rows = nx - start if comm.rank == comm.size - 1 else step
    t = Topography(heights, (2.0, 3.0), unit="nm").domain_decompose((start, 0), (nb_rows, ny), communicator=comm)
    for pipeline in ("height", "curvature", "chain"):
        local = _PIPELINES[pipeline](t)
        _assert_same(local.heights_view()[1:, 2:9], local.heights()[1:, 2:9])
        _assert_same(local.heights_view().materialize(), local.heights())


def _peak(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@serial_only
@pytest.mark.parametrize("masked", [False, True])
def test_writing_a_detrended_map_does_not_hold_its_heights(masked, monkeypatch):
    """The writers evaluate the pipeline block by block: no copy of the
    detrended and rescaled heights"""
    from SurfaceTopography.IO import NC, ZarrPyramid

    # Blocks that are small next to this map (the default is a million values)
    monkeypatch.setattr(NC, "_WRITE_BLOCK_SIZE", 2**14)
    monkeypatch.setattr(ZarrPyramid, "_BLOCK_SIZE", 2**14)
    rng = np.random.default_rng(3)
    nb_grid_pts = (1536, 1024)
    heights = rng.standard_normal(nb_grid_pts) + np.linspace(0, 50, nb_grid_pts[0])[:, None]
    if masked:
        heights = np.ma.masked_array(heights, mask=rng.random(nb_grid_pts) < 0.01)
    t = Topography(heights, (3.0, 2.0), unit="nm").scale(1.5).detrend("curvature")
    reference = t.heights().copy()

    # (Files, as a stream in memory would hold what is written)
    with tempfile.TemporaryDirectory() as directory:
        fn = os.path.join(directory, "heights.nc")
        peak = _peak(lambda: t.to_netcdf(fn))
        assert peak < 0.3 * heights.nbytes
        _assert_same(read_topography(fn).heights(), reference)

        pytest.importorskip("zarr")
        # The pyramid holds the sums and counts of the first coarse level
        # (3 of 8 bytes per point), that level while it is written (another
        # 3 to 4), and a slab of rescaled heights, here of 128 columns. The
        # scaled and the detrended heights would be two more copies.
        peak = _peak(lambda: t.to_zarr_pyramid(os.path.join(directory, "heights.ozx"), tile_size=64, shard_tiles=2))
        assert peak < 1.1 * heights.nbytes


def test_array_of_heights_view_honors_copy():
    stored = np.random.default_rng(3).standard_normal((6, 5))
    view = Topography(stored, (1, 1)).heights_view()
    # Stored heights: shared unless a copy is asked for
    assert np.shares_memory(view.__array__(), stored)
    assert np.shares_memory(view.__array__(copy=False), stored)
    copy = view.__array__(copy=True)
    assert not np.shares_memory(copy, stored)
    np.testing.assert_array_equal(copy, stored)
    with pytest.raises(ValueError):
        view.__array__(dtype=np.float32, copy=False)
    assert view.__array__(dtype=np.float32).dtype == np.float32
    # Evaluated heights and heights with undefined points are new arrays
    evaluated = Topography(stored, (1, 1)).detrend("curvature").heights_view()
    np.testing.assert_allclose(evaluated.__array__(copy=True), np.asarray(evaluated))
    with pytest.raises(ValueError):
        evaluated.__array__(copy=False)
    masked = np.ma.masked_array(stored, mask=stored > 1)
    with pytest.raises(ValueError):
        Topography(masked, (1, 1)).heights_view().__array__(copy=False)


class _SinglePrecision(DecoratedUniformTopography):
    """A step whose heights are float32"""

    def heights(self):
        return self.parent_topography.heights().astype(np.float32)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("step", [
    lambda t: t.scale(2.5),
    lambda t: t.detrend(coeffs=[1]),
    lambda t: t.detrend(coeffs=[1, 2, 3]),
    lambda t: t.scale(2.5).detrend("curvature"),
])
def test_type_of_view_is_that_of_the_heights(step, masked):
    """A view, its windows and all of it have the type of `heights()`, also
    where that is not float64. (NumPy promotes masked float32 heights times a
    number to float64 and leaves plain ones float32.)"""
    heights = np.random.default_rng(8).standard_normal((12, 9))
    if masked:
        heights = np.ma.masked_array(heights, mask=heights > 1)
    t = step(_SinglePrecision(Topography(heights, (1, 1))))
    view = t.heights_view()
    assert view.dtype == t.heights().dtype
    assert view[2:5, 1:4].dtype == view.dtype
    assert view.materialize().dtype == view.dtype
    _assert_same(view.materialize(), t.heights())
