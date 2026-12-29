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

import json
import math
import time
import zipfile

import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.IO.ZarrPyramid import write_zarr_pyramid

pytestmark = serial_only

zarr = pytest.importorskip("zarr", minversion="3.1.3")


@pytest.fixture
def write(tmp_path):
    """Write a pyramid and open it with zarr"""
    stores = []

    def _write(data, physical_sizes=(1.0, 1.0), unit="um", **kwargs):
        fn = tmp_path / f"pyramid{len(stores)}.ozx"
        write_zarr_pyramid(data, fn, physical_sizes, unit, **kwargs)
        store = zarr.storage.ZipStore(fn, mode="r")
        stores.append(store)
        return fn, zarr.open_group(store, mode="r")

    yield _write
    for store in stores:
        store.close()


def _heights(array):
    """Physical heights of a level"""
    attrs = array.attrs
    return attrs["add_offset"] + attrs["scale_factor"] * array[...].astype(float)


def _expected_level(data, stride, downsample):
    """Level of the pyramid, on the (nx, ny) grid of `data`"""
    if downsample == "nearest":
        return data[::stride, ::stride]
    nx, ny = data.shape
    out = np.full((-(-nx // stride), -(-ny // stride)), np.nan)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            x0, y0 = i * stride, j * stride
            x1, y1 = x0 + stride, y0 + stride
            block = data[x0:x1, y0:y1]
            if np.isfinite(block).any():
                out[i, j] = np.nanmean(block)
    return out


@pytest.mark.parametrize("downsample", ["mean", "nearest"])
@pytest.mark.parametrize(
    "nb_grid_pts,tile_size,shard_tiles",
    [
        ((75, 41), 16, 2),  # several shards, partial chunks and shards
        ((64, 64), 16, 4),  # exact multiples
        ((10, 7), 16, 4),  # smaller than a tile: a single level
        ((33, 17), 8, 16),  # one shard per level
    ],
)
def test_levels(write, nb_grid_pts, tile_size, shard_tiles, downsample):
    rng = np.random.default_rng(1)
    data = 1000 + rng.standard_normal(nb_grid_pts)
    data[3:9, 2:5] = np.nan
    mn, mx = np.nanmin(data), np.nanmax(data)
    _, root = write(
        data, tile_size=tile_size, shard_tiles=shard_tiles, downsample=downsample
    )

    datasets = root.attrs["ome"]["multiscales"][0]["datasets"]
    # Coarsen until the level fits into a single tile
    nb_levels = 1
    while max(math.ceil(n / 2 ** (nb_levels - 1)) for n in nb_grid_pts) > tile_size:
        nb_levels += 1
    assert [d["path"] for d in datasets] == [str(i) for i in range(nb_levels)]

    for level in range(nb_levels):
        array = root[str(level)]
        assert array.dtype == np.float32
        assert array.attrs["scale_factor"] == pytest.approx(mx - mn)
        assert array.attrs["add_offset"] == pytest.approx((mx + mn) / 2)
        assert np.nanmax(np.abs(array[...])) <= 0.5 + 1e-6
        heights = _heights(array)
        expected = _expected_level(data, 2**level, downsample).T
        assert heights.shape == expected.shape
        np.testing.assert_array_equal(np.isnan(heights), np.isnan(expected))
        np.testing.assert_allclose(
            heights, expected, rtol=0, atol=1e-6 * (mx - mn), equal_nan=True
        )


def test_metadata(write):
    nx, ny = 70, 40
    sx, sy = 7.0, 2.0
    data = np.random.default_rng(2).standard_normal((nx, ny))
    fn, root = write(
        data,
        physical_sizes=(sx, sy),
        tile_size=16,
        shard_tiles=2,
        colorbar_title="Height (µm)",
        detrend_mode="curvature",
    )

    ome = root.attrs["ome"]
    assert ome["version"] == "0.5"
    (multiscale,) = ome["multiscales"]
    assert multiscale["axes"] == [
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]
    assert multiscale["type"] == "mean"
    dx, dy = sx / nx, sy / ny
    for level, dataset in enumerate(multiscale["datasets"]):
        stride = 2**level
        transformations = dataset["coordinateTransformations"]
        assert transformations[0]["type"] == "scale"
        np.testing.assert_allclose(
            transformations[0]["scale"], [stride * dy, stride * dx]
        )
        if level == 0:
            assert len(transformations) == 1
        else:
            # Block means are located at the center of their block
            assert transformations[1]["type"] == "translation"
            np.testing.assert_allclose(
                transformations[1]["translation"],
                [(stride - 1) / 2 * dy, (stride - 1) / 2 * dx],
            )

    assert root.attrs["zoomdata"] == {
        "version": 1,
        "unit": "um",
        "colorbarRange": {"minimum": data.min(), "maximum": data.max()},
        "downsample": "mean",
        "colorbarTitle": "Height (µm)",
        "detrend": "curvature",
    }

    nb_levels = len(multiscale["datasets"])
    assert nb_levels == 4  # 70 -> 35 -> 18 -> 9
    for level in range(nb_levels):
        array = root[str(level)]
        assert array.shape == (-(-ny // 2**level), -(-nx // 2**level))
        assert array.chunks == (16, 16)
        # Shards are no larger than needed for the level
        assert array.shards == tuple(min(2, -(-n // 16)) * 16 for n in array.shape)
        assert np.isnan(array.fill_value)
        assert array.metadata.dimension_names == ("y", "x")
        assert array.attrs["units"] == "um"

    # RFC-9: metadata first, root first, uncompressed entries, comment
    with zipfile.ZipFile(fn) as zf:
        names = zf.namelist()
        nb_metadata = nb_levels + 1
        assert names[:nb_metadata] == ["zarr.json"] + [
            f"{level}/zarr.json" for level in range(nb_levels)
        ]
        assert all("/c/" in name for name in names[nb_metadata:])
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
        assert json.loads(zf.comment) == {
            "ome": {
                "version": "0.5",
                "zipFile": {"centralDirectory": {"jsonFirst": True}},
            }
        }


def test_nearest_has_no_translation(write):
    data = np.random.default_rng(3).standard_normal((40, 40))
    _, root = write(data, tile_size=8, downsample="nearest")
    (multiscale,) = root.attrs["ome"]["multiscales"]
    assert multiscale["type"] == "nearest"
    for dataset in multiscale["datasets"]:
        assert [t["type"] for t in dataset["coordinateTransformations"]] == ["scale"]


def test_undefined_shards_are_not_stored(write):
    nx, ny = 64, 32
    data = np.random.default_rng(4).standard_normal((nx, ny))
    # The shard x in [0, 32) is undefined
    data[:32, :] = np.nan
    fn, root = write(data, tile_size=8, shard_tiles=4)
    with zipfile.ZipFile(fn) as zf:
        assert [n for n in zf.namelist() if n.startswith("0/c/")] == ["0/c/0/1"]
    np.testing.assert_array_equal(np.isnan(root["0"][...]), np.isnan(data.T))


def test_masked_array(write):
    data = np.ma.masked_array(
        np.arange(12.0).reshape(4, 3), mask=np.zeros((4, 3), dtype=bool)
    )
    data.mask[1, 2] = True
    _, root = write(data, tile_size=4)
    heights = _heights(root["0"])
    assert np.isnan(heights[2, 1])
    assert np.isfinite(heights).sum() == 11
    np.testing.assert_allclose(heights[0, 0], 0.0, atol=1e-6)


def test_flat_data(write):
    _, root = write(np.full((5, 5), 3.0), tile_size=4)
    array = root["0"]
    assert array.attrs["scale_factor"] == 1.0
    assert array.attrs["add_offset"] == 3.0
    np.testing.assert_array_equal(array[...], 0)


@pytest.mark.parametrize(
    "unit,ome_unit", [("Gm", "gigameter"), ("Mm", "megameter"), ("Å", "angstrom")]
)
def test_axis_units(write, unit, ome_unit):
    _, root = write(np.zeros((4, 4)), unit=unit, tile_size=4)
    (multiscale,) = root.attrs["ome"]["multiscales"]
    assert [axis["unit"] for axis in multiscale["axes"]] == [ome_unit, ome_unit]


def test_infinite_values_are_undefined(write):
    data = np.array([[1.0, 2.0], [3.0, np.inf], [-np.inf, 4.0]])
    original = data.copy()
    _, root = write(data, tile_size=4)
    array = root["0"]
    assert array.attrs["scale_factor"] == 3.0
    assert array.attrs["add_offset"] == 2.5
    assert root.attrs["zoomdata"]["colorbarRange"] == {"minimum": 1.0, "maximum": 4.0}
    heights = _heights(array)
    np.testing.assert_array_equal(np.isnan(heights), ~np.isfinite(data.T))
    np.testing.assert_allclose(heights[np.isfinite(data.T)], [1.0, 3.0, 2.0, 4.0])
    # The data passed in is not modified
    np.testing.assert_array_equal(data, original)


def test_numpy_physical_sizes(write):
    sizes = (np.float32(2.0), np.float32(1.0))
    _, root = write(np.zeros((4, 2)), physical_sizes=sizes, tile_size=4)
    (dataset,) = root.attrs["ome"]["multiscales"][0]["datasets"]
    assert dataset["coordinateTransformations"][0]["scale"] == [0.5, 0.5]


def test_no_unit(write):
    data = np.random.default_rng(6).standard_normal((20, 10))
    _, root = write(data, unit=None, tile_size=8)
    assert "unit" not in root.attrs["zoomdata"]
    (multiscale,) = root.attrs["ome"]["multiscales"]
    assert all("unit" not in axis for axis in multiscale["axes"])
    array = root["0"]
    assert "units" not in array.attrs
    np.testing.assert_allclose(_heights(array), data.T, atol=1e-6 * np.ptp(data))


def test_topography_without_unit(tmp_path):
    t = fourier_synthesis((40, 30), (4.0, 3.0), 0.8, rms_slope=0.1)
    assert t.unit is None
    fn = tmp_path / "topography.ozx"
    t.to_zarr_pyramid(fn, tile_size=16)
    with zarr.storage.ZipStore(fn, mode="r") as store:
        root = zarr.open_group(store, mode="r")
        zoomdata = root.attrs["zoomdata"]
        assert "unit" not in zoomdata
        assert zoomdata["colorbarTitle"] == "Height"
        (multiscale,) = root.attrs["ome"]["multiscales"]
        np.testing.assert_allclose(
            multiscale["datasets"][0]["coordinateTransformations"][0]["scale"],
            [0.1, 0.1],
        )
        array = root["0"]
        np.testing.assert_allclose(
            _heights(array), t.heights().T, atol=1e-6 * array.attrs["scale_factor"]
        )


def test_reproducible(tmp_path, monkeypatch):
    data = np.random.default_rng(5).standard_normal((50, 30))
    write_zarr_pyramid(data, tmp_path / "a.ozx", (1, 1), "nm", tile_size=8)
    # The files must not depend on when they are written
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 1000)
    write_zarr_pyramid(data, tmp_path / "b.ozx", (1, 1), "nm", tile_size=8)
    assert (tmp_path / "a.ozx").read_bytes() == (tmp_path / "b.ozx").read_bytes()


def test_nested_lists(write):
    data = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    _, root = write(data, tile_size=4)
    np.testing.assert_allclose(_heights(root["0"]), np.array(data).T, atol=1e-6)


@pytest.mark.parametrize("downsample", ["mean", "nearest"])
def test_odd_shard_width(write, monkeypatch, downsample):
    """With an odd shard width, the data is written in slabs of two whole
    shards: every shard is written once and the 2 x 2 blocks stay whole"""
    from SurfaceTopography.IO import ZarrPyramid

    slabs = []
    write_full_resolution = ZarrPyramid._write_full_resolution

    class Spy:
        def __init__(self, array):
            self.array = array

        def __setitem__(self, index, value):
            slabs.append(index)
            self.array[index] = value

    def spy(array, *args, **kwargs):
        return write_full_resolution(Spy(array), *args, **kwargs)

    monkeypatch.setattr(ZarrPyramid, "_write_full_resolution", spy)
    rng = np.random.default_rng(3)
    data = rng.standard_normal((20, 31))
    _, root = write(data, tile_size=7, shard_tiles=1, downsample=downsample)
    # Shards are 7 wide along y
    assert [(s.start, s.stop) for s in slabs] == [(0, 14), (14, 28), (28, 31)]
    nb_levels = len(root.attrs["ome"]["multiscales"][0]["datasets"])
    _, levels = _reference_levels(data, nb_levels, downsample)
    for level, expected in enumerate(levels):
        np.testing.assert_array_equal(root[str(level)][...], expected)


def test_errors(write):
    with pytest.raises(ValueError, match="downsampling"):
        write(np.zeros((4, 4)), downsample="median")
    with pytest.raises(ValueError, match="no defined points"):
        write(np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="two-dimensional"):
        write(np.zeros(4))
    # Empty along either axis
    with pytest.raises(ValueError, match="no defined points"):
        write(np.zeros((0, 4)))
    with pytest.raises(ValueError, match="no defined points"):
        write(np.zeros((4, 0)))
    with pytest.raises(ValueError, match="positive"):
        write(np.zeros((4, 4)), tile_size=0)


def test_topography(tmp_path):
    t = fourier_synthesis((100, 60), (1.0, 0.6), 0.8, rms_slope=0.1, unit="mm")
    t = t.detrend("curvature")
    fn = tmp_path / "topography.ozx"
    t.to_zarr_pyramid(fn, tile_size=32)
    with zarr.storage.ZipStore(fn, mode="r") as store:
        root = zarr.open_group(store, mode="r")
        zoomdata = root.attrs["zoomdata"]
        # The writer converts the heights to µm
        assert zoomdata["unit"] == "um"
        assert zoomdata["colorbarTitle"] == "Height (µm)"
        assert zoomdata["detrend"] == "curvature"
        np.testing.assert_allclose(zoomdata["colorbarRange"]["minimum"], 1000 * t.min())
        np.testing.assert_allclose(zoomdata["colorbarRange"]["maximum"], 1000 * t.max())
        (multiscale,) = root.attrs["ome"]["multiscales"]
        np.testing.assert_allclose(
            multiscale["datasets"][0]["coordinateTransformations"][0]["scale"],
            [1000 * 0.6 / 60, 1000 * 1.0 / 100],
        )
        array = root["0"]
        np.testing.assert_allclose(
            _heights(array),
            1000 * t.heights().T,
            atol=1e-6 * array.attrs["scale_factor"],
        )


def _reference_levels(data, nb_levels, downsample, data_scale_factor=1):
    """The levels as rescaling the array as a whole yields them, which is how
    they were computed before the data was converted block by block"""
    from SurfaceTopography.IO.DZI import _coarsen

    data = np.ma.filled(np.ma.asarray(data, dtype=float), np.nan)
    data = data_scale_factor * data
    data = np.where(np.isfinite(data), data, np.nan)
    mx, mn = float(np.nanmax(data)), float(np.nanmin(data))
    data = (data - (mx + mn) / 2) / (mx - mn if mx > mn else 1.0)
    levels = [data.T.astype(np.float32)]
    defined = np.isfinite(data)
    sums, counts = np.where(defined, data, 0), defined.astype(np.int32)
    for level in range(1, nb_levels):
        if downsample == "mean":
            sums, counts = _coarsen(sums), _coarsen(counts)
            level_data = np.divide(
                sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0
            )
        else:
            level_data = data[:: 2**level, :: 2**level]
        levels += [level_data.T.astype(np.float32)]
    return (mx, mn), levels


@pytest.mark.parametrize("downsample", ["mean", "nearest"])
@pytest.mark.parametrize("nb_grid_pts", [(75, 41), (64, 64), (37, 90), (2, 3), (1, 50)])
@pytest.mark.parametrize("block_size", [1, 100, 2**20])
def test_blocks_do_not_change_the_values(
    write, monkeypatch, downsample, nb_grid_pts, block_size
):
    """The data is converted in blocks of rows; the values written are, bit
    for bit, those of converting the array as a whole"""
    from SurfaceTopography.IO import ZarrPyramid

    monkeypatch.setattr(ZarrPyramid, "_BLOCK_SIZE", block_size)
    rng = np.random.default_rng(11)
    data = np.cumsum(rng.standard_normal(nb_grid_pts), axis=0)
    data[rng.random(nb_grid_pts) < 0.1] = np.nan
    data[0, 0] = 1.0  # at least one defined point
    data = np.ma.masked_array(data, mask=rng.random(nb_grid_pts) < 0.1)
    data.mask[0, 0] = False

    _, root = write(data, tile_size=8, shard_tiles=2, downsample=downsample,
                    data_scale_factor=1e3)
    nb_levels = len(root.attrs["ome"]["multiscales"][0]["datasets"])
    (mx, mn), levels = _reference_levels(data, nb_levels, downsample, 1e3)
    assert root.attrs["zoomdata"]["colorbarRange"] == {"minimum": mn, "maximum": mx}
    for level, expected in enumerate(levels):
        written = root[str(level)][...]
        assert written.dtype == np.float32
        np.testing.assert_array_equal(written, expected)


def test_data_scale_factor(write):
    data = np.random.default_rng(12).standard_normal((40, 30))
    _, scaled = write(1e3 * data, tile_size=8)
    _, factor = write(data, tile_size=8, data_scale_factor=1e3)
    assert dict(scaled.attrs["zoomdata"]) == dict(factor.attrs["zoomdata"])
    for level in ("0", "1", "2"):
        np.testing.assert_array_equal(scaled[level][...], factor[level][...])
        assert dict(scaled[level].attrs) == dict(factor[level].attrs)


def test_memory(tmp_path):
    """Next to the data, writing the pyramid holds the sums and counts of the
    first coarse level (of a quarter of the points) and a slab of shards,
    where rescaling the data as a whole took four times its size"""
    import tracemalloc

    data = np.random.default_rng(13).standard_normal((4000, 4000))
    tracemalloc.start()
    # Shards of 1024 points: a quarter of this map along y, as the default
    # shards are of a large map
    write_zarr_pyramid(data, tmp_path / "pyramid.ozx", (1.0, 1.0), "um", compression_level=1,
                       shard_tiles=4)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < data.nbytes, f"peak of {peak / data.nbytes:.1f} times the data"


def test_detrend_mode_of_a_topography_that_owns_its_heights(tmp_path):
    """The pipeline tells how the heights were detrended; for heights that
    were detrended before (read from a file, squeezed), the caller can"""
    from SurfaceTopography import Topography

    heights = np.random.default_rng(14).standard_normal((20, 20))
    t = Topography(heights, (1.0, 1.0), unit="um")

    def detrend(topography, **kwargs):
        fn = tmp_path / "pyramid.ozx"
        topography.to_zarr_pyramid(fn, tile_size=8, **kwargs)
        with zarr.storage.ZipStore(fn, mode="r") as store:
            return zarr.open_group(store, mode="r").attrs["zoomdata"].get("detrend")

    assert detrend(t) is None
    assert detrend(t.detrend("curvature")) == "curvature"
    assert detrend(t.detrend("curvature").squeeze()) is None
    assert detrend(t.detrend("curvature").squeeze(), detrend_mode="curvature") == "curvature"
    # A detrending step in the pipeline is what the heights are
    assert detrend(t.detrend("curvature"), detrend_mode="height") == "curvature"
    assert (
        detrend(t.detrend("height").squeeze().detrend("curvature"), detrend_mode="height")
        == "curvature"
    )
