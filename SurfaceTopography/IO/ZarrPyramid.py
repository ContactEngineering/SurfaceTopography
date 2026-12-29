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

#
# Zoomable pyramid of a height map in a single file: a zipped OME-Zarr
# (.ozx), i.e. a Zarr v3 hierarchy with OME-Zarr 0.5 multiscales metadata in
# a ZIP archive. Specifications:
# https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html
# https://ngff.openmicroscopy.org/0.5/
# https://ngff.openmicroscopy.org/rfc/9/ (zipped OME-Zarr)
#
# The hierarchy is written with zarr into a temporary directory and then
# packed into the ZIP archive in the order RFC-9 recommends, with all
# metadata at the start, which zarr's ZipStore does not control.
#

import gzip
import json
import math
import os
import shutil
import tempfile
import zipfile

import numpy as np

from ..HeightContainer import UniformTopographyInterface
from ..Support.UnitConversion import (
    get_unit_conversion_factor,
    mangle_length_unit_ascii,
    suggest_length_unit,
)
from ..Uniform.Detrending import DetrendedUniformTopography
from ..UniformLineScanAndTopography import HeightsView
from .DZI import _coarsen

OME_VERSION = "0.5"

# Version of the "zoomdata" attributes of the root group
ZOOMDATA_VERSION = 1

# Fixed time stamp of the ZIP entries, so that equal data gives equal files
_DATE_TIME = (1980, 1, 1, 0, 0, 0)

# Units of OME-Zarr axes are UDUNITS-2 names
_OME_LENGTH_UNITS = {
    "Gm": "gigameter",
    "Mm": "megameter",
    "km": "kilometer",
    "m": "meter",
    "mm": "millimeter",
    "um": "micrometer",
    "nm": "nanometer",
    "A": "angstrom",
    "pm": "picometer",
    "fm": "femtometer",
}


def _level_shapes(nb_grid_pts, tile_size):
    """
    Shapes (ny, nx) of the levels, from full resolution to the first level
    that fits into a single tile
    """
    nx, ny = nb_grid_pts
    shapes = [(ny, nx)]
    while max(shapes[-1]) > tile_size:
        ny, nx = shapes[-1]
        shapes += [(math.ceil(ny / 2), math.ceil(nx / 2))]
    return shapes


#: Number of values that are converted at a time; a block of this many
#: float64 values takes 8 MB
_BLOCK_SIZE = 2**20


def _row_blocks(data):
    """Slices that split the first axis of `data` into blocks of about
    `_BLOCK_SIZE` values, each (but the last) with an even number of rows"""
    nx, ny = data.shape
    if ny == 0:
        # No values, hence no blocks
        return []
    rows = max(2, 2 * (_BLOCK_SIZE // (2 * ny)))
    return [slice(i, min(i + rows, nx)) for i in range(0, nx, rows)]


def _defined(block, data_scale_factor):
    """`block` scaled, as floats with NaN at its undefined points: masked
    entries and values that are not finite"""
    block = np.ma.filled(np.ma.asarray(block, dtype=float), np.nan)
    if data_scale_factor != 1:
        block = data_scale_factor * block
    return np.where(np.isfinite(block), block, np.nan)


def _data_range(data, data_scale_factor):
    """Largest and smallest defined value of the scaled data"""
    mx, mn = -np.inf, np.inf
    for rows in _row_blocks(data):
        block = _defined(data[rows], data_scale_factor)
        block = block[np.isfinite(block)]
        if block.size > 0:
            mx, mn = max(mx, float(block.max())), min(mn, float(block.min()))
    if mx < mn:
        raise ValueError("Data has no defined points.")
    return mx, mn


def _rescaled(data, data_scale_factor, height_offset, height_scale):
    """The data rescaled to `(h - height_offset) / height_scale` as float32,
    converted block by block"""
    rescaled = np.empty(data.shape, dtype=np.float32)
    for rows in _row_blocks(data):
        rescaled[rows] = (
            _defined(data[rows], data_scale_factor) - height_offset
        ) / height_scale
    return rescaled


def _write_full_resolution(
    array, data, data_scale_factor, height_offset, height_scale, slab, downsample
):
    """
    Write the rescaled data, transposed to (ny, nx), into the zarr array
    `array`, and for block means return the sums and counts of the defined
    points within each 2 x 2 block of it.

    The data is rescaled and written in slabs of `slab` values along y (whole
    shards of the array), each converted block by block: the rescaled data
    never exists as a whole, neither in double nor in single precision, and
    zarr, which copies what it is handed, copies a slab.
    """
    nx, ny = data.shape
    sums = counts = None
    if downsample == "mean":
        sums = np.empty((math.ceil(nx / 2), math.ceil(ny / 2)))
        counts = np.empty(sums.shape, dtype=np.int32)
    # Slabs and blocks start at even indices, so that the 2 x 2 blocks do not
    # straddle them. A slab of two whole shards keeps an odd shard width
    # aligned: no shard is then written twice.
    if slab % 2:
        slab *= 2
    for y0 in range(0, ny, slab):
        y1 = min(y0 + slab, ny)
        rescaled = np.empty((nx, y1 - y0), dtype=np.float32)
        rows = max(2, 2 * (_BLOCK_SIZE // (2 * (y1 - y0))))
        for x0 in range(0, nx, rows):
            x1 = min(x0 + rows, nx)
            block = (
                _defined(data[x0:x1, y0:y1], data_scale_factor) - height_offset
            ) / height_scale
            rescaled[x0:x1] = block
            if downsample == "mean":
                coarse = (
                    slice(x0 // 2, math.ceil(x1 / 2)),
                    slice(y0 // 2, math.ceil(y1 / 2)),
                )
                defined = np.isfinite(block)
                sums[coarse] = _coarsen(np.where(defined, block, 0))
                counts[coarse] = _coarsen(defined.astype(np.int32))
        array[y0:y1] = rescaled.T
    return sums, counts


def _coarse_levels(
    data, sums, counts, nb_levels, downsample, data_scale_factor, height_offset,
    height_scale
):
    """Yield the levels above full resolution, transposed to (ny, nx). `sums`
    and `counts` are those of the first of them (see
    `_write_full_resolution`)."""
    for level in range(1, nb_levels):
        if downsample == "mean":
            if level > 1:
                sums, counts = _coarsen(sums), _coarsen(counts)
            level_data = np.divide(
                sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0
            )
        else:
            stride = 2**level
            level_data = _rescaled(
                data[::stride, ::stride], data_scale_factor, height_offset, height_scale
            )
        yield level_data.T


def _zip_order(name):
    """
    RFC-9 order of the ZIP entries: the root zarr.json, then the other
    zarr.json breadth-first, then the shards
    """
    parts = name.split("/")
    is_metadata = parts[-1] == "zarr.json"
    return (
        not is_metadata,
        len(parts),
        [int(p) if p.isdigit() else p for p in parts],
    )


def _pack(directory, fobj):
    """Pack the Zarr hierarchy in `directory` into an RFC-9 ZIP archive"""
    names = []
    for path, _, files in os.walk(directory):
        for fn in files:
            names += [os.path.relpath(os.path.join(path, fn), directory)]
    names = sorted((name.replace(os.sep, "/") for name in names), key=_zip_order)
    with zipfile.ZipFile(fobj, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in names:
            info = zipfile.ZipInfo(name, date_time=_DATE_TIME)
            info.compress_type = zipfile.ZIP_STORED
            with (
                open(os.path.join(directory, name), "rb") as src,
                zf.open(info, "w", force_zip64=True) as dst,
            ):
                shutil.copyfileobj(src, dst)
        zf.comment = json.dumps(
            {
                "ome": {
                    "version": OME_VERSION,
                    "zipFile": {"centralDirectory": {"jsonFirst": True}},
                }
            }
        ).encode()


def _gzip_codec(level):
    """
    gzip codec of zarr that leaves the time out of the gzip header of each
    chunk, so that equal data gives equal files
    """
    import zarr

    class ReproducibleGzipCodec(zarr.codecs.GzipCodec):
        def _encode_sync(self, chunk_bytes, chunk_spec):
            return chunk_spec.prototype.buffer.from_bytes(
                gzip.compress(chunk_bytes.to_bytes(), compresslevel=self.level, mtime=0)
            )

        async def _encode_single(self, chunk_bytes, chunk_spec):
            return self._encode_sync(chunk_bytes, chunk_spec)

    return ReproducibleGzipCodec(level=level)


def write_zarr_pyramid(
    data,
    fobj,
    physical_sizes,
    unit,
    tile_size=256,
    shard_tiles=16,
    downsample="mean",
    compression_level=6,
    colorbar_title=None,
    detrend_mode=None,
    data_scale_factor=1,
):
    """
    Write a two-dimensional array as a zoomable pyramid into a single file,
    a zipped OME-Zarr (customarily with the suffix `.ozx`). The file can be
    read with HTTP range requests, so a web viewer needs a single URL for
    the whole pyramid.

    The file holds a Zarr v3 hierarchy with one float32 array per level,
    path '0' at full resolution and each further level coarsened by a
    factor of two, down to the first level that fits into a single tile.
    The arrays have dimensions (y, x), i.e. x varies fastest. They are cut
    into chunks of `tile_size` x `tile_size` points, which are compressed
    with gzip and grouped into shards of up to `shard_tiles` x `shard_tiles`
    chunks. The root group carries OME-Zarr 0.5 multiscales metadata with
    the pixel size of each level, and an attribute `zoomdata` with the data
    range, the unit, the color bar title, the detrend mode and the
    downsampling method.

    Values are stored as `v = (h - add_offset) / scale_factor` in
    [-0.5, 0.5], with `add_offset = (max + min) / 2` and
    `scale_factor = max - min`, which spends the float32 mantissa on the
    range of the data. `scale_factor`, `add_offset` and `units` are CF
    attributes of every array. Undefined points (masked entries, NaN or
    infinite values) are NaN, the fill value of the arrays; chunks and
    shards without defined points are not stored.

    Without a unit, the data is written as is and the file records no unit.

    Parameters
    ----------
    data : np.ndarray
        Two-dimensional array of shape (nx, ny). May be a masked array.
    fobj : str or file-like object
        File to write to.
    physical_sizes : tuple of floats
        Linear physical sizes of the two-dimensional array.
    unit : str or None
        Length unit of physical sizes and of the data, or None if the data
        is not calibrated.
    tile_size : int, optional
        Size of the chunks, i.e. the tiles of a viewer. (Default: 256)
    shard_tiles : int, optional
        Number of chunks along each side of a shard. (Default: 16)
    downsample : str, optional
        How coarse levels are obtained, 'mean' or 'nearest', see
        :func:`SurfaceTopography.IO.DZI.write_dzi`. The OME-Zarr metadata
        places a block mean at the center of its block and a sampled point
        at the point itself. (Default: 'mean')
    compression_level : int, optional
        gzip compression level of the chunks. (Default: 6)
    colorbar_title : str, optional
        Title of the color bar suggested to viewers. (Default: None)
    detrend_mode : str, optional
        How the data was detrended, e.g. 'height' or 'curvature'.
        (Default: None)
    data_scale_factor : float, optional
        Factor the data is multiplied with before it is written, e.g. to
        convert it to `unit`. Applied while the data is converted, which
        spares the caller a scaled copy of it. (Default: 1)
    """
    try:
        import zarr
    except ImportError:
        raise ImportError(
            "Writing zoomable pyramids requires zarr. Install it with "
            "`pip install SurfaceTopography[zarr]`."
        )

    if downsample not in ("nearest", "mean"):
        raise ValueError(f"Unknown downsampling method {downsample}.")
    if tile_size < 1 or shard_tiles < 1:
        raise ValueError("Tile size and number of tiles per shard must be positive.")
    # (Nested lists are accepted; masks are kept and arrays not copied.
    # A view of the heights is evaluated block by block as they are written.)
    if not isinstance(data, HeightsView):
        data = np.asanyarray(data)
    if data.ndim != 2:
        raise ValueError("Data must be two-dimensional.")

    # Undefined points are carried through as NaN; infinite values are
    # undefined too, as they would make the data range infinite
    mx, mn = _data_range(data, data_scale_factor)

    # Rescale heights to [-0.5, 0.5]
    # A perfectly flat topography would otherwise divide by zero
    height_scale = mx - mn if mx > mn else 1.0
    height_offset = (mx + mn) / 2

    unit = None if unit is None else mangle_length_unit_ascii(unit)
    nx, ny = data.shape
    # Plain floats, as NumPy scalars cannot be written to JSON
    sx, sy = (float(s) for s in physical_sizes)
    dx, dy = sx / nx, sy / ny

    shapes = _level_shapes(data.shape, tile_size)
    shard_shapes = [
        tuple(min(shard_tiles, math.ceil(n / tile_size)) * tile_size for n in shape)
        for shape in shapes
    ]

    axes = [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}]
    if unit in _OME_LENGTH_UNITS:
        for axis in axes:
            axis["unit"] = _OME_LENGTH_UNITS[unit]
    datasets = []
    for level in range(len(shapes)):
        stride = 2**level
        transformations = [{"type": "scale", "scale": [stride * dy, stride * dx]}]
        if downsample == "mean" and stride > 1:
            # A block mean represents the center of its block
            shift = (stride - 1) / 2
            transformations += [
                {"type": "translation", "translation": [shift * dy, shift * dx]}
            ]
        datasets += [{"path": str(level), "coordinateTransformations": transformations}]

    zoomdata = {"version": ZOOMDATA_VERSION}
    if unit is not None:
        zoomdata["unit"] = unit
    zoomdata["colorbarRange"] = {"minimum": mn, "maximum": mx}
    zoomdata["downsample"] = downsample
    if colorbar_title is not None:
        zoomdata["colorbarTitle"] = colorbar_title
    if detrend_mode is not None:
        zoomdata["detrend"] = detrend_mode

    multiscale = {
        "name": "heights",
        "axes": axes,
        "datasets": datasets,
        "type": downsample,
    }
    array_attributes = {
        "scale_factor": height_scale,
        "add_offset": height_offset,
    }
    if unit is not None:
        array_attributes["units"] = unit

    with tempfile.TemporaryDirectory() as directory:
        root = zarr.create_group(
            zarr.storage.LocalStore(directory),
            zarr_format=3,
            attributes={
                "ome": {"version": OME_VERSION, "multiscales": [multiscale]},
                "zoomdata": zoomdata,
            },
        )

        def create_array(level, **kwargs):
            return root.create_array(
                str(level),
                chunks=(tile_size, tile_size),
                shards=shard_shapes[level],
                compressors=_gzip_codec(compression_level),
                fill_value=np.nan,
                attributes=array_attributes,
                dimension_names=("y", "x"),
                # Chunks and shards without defined points are not stored
                config={"write_empty_chunks": False},
                **kwargs,
            )

        # Full resolution, in slabs of whole shards along y
        sums, counts = _write_full_resolution(
            create_array(0, shape=shapes[0], dtype=np.float32),
            data,
            data_scale_factor,
            height_offset,
            height_scale,
            shard_shapes[0][0],
            downsample,
        )
        levels = _coarse_levels(
            data, sums, counts, len(shapes), downsample, data_scale_factor,
            height_offset, height_scale,
        )
        # Nothing but the generator holds the sums and counts, which are
        # dropped as the levels are written
        del sums, counts
        for level, level_data in enumerate(levels, start=1):
            create_array(level, data=level_data.astype(np.float32, copy=False))
            # Free the level before the next one is computed
            del level_data
        _pack(directory, fobj)


def _suggest_unit(data, unit):
    """A unit suited to the range of `data`, which has the unit `unit`; as
    `suggest_length_unit_for_data`, block by block"""
    mx, mn = -np.inf, np.inf
    infinite = False
    for rows in _row_blocks(data):
        block = np.ma.filled(np.ma.asarray(data[rows], dtype=float), np.nan)
        block = block[~np.isnan(block)]
        if block.size > 0:
            infinite = infinite or not np.isfinite(block).all()
            mx, mn = max(mx, float(block.max())), min(mn, float(block.min()))
    if mx < mn and not infinite:
        raise ValueError('Data does not contain values that are not NaN.')
    if infinite:
        # There are Inf or -Inf values in the data: the original unit
        return unit
    factor = get_unit_conversion_factor(unit, 'm')
    return suggest_length_unit('linear', factor * mn, factor * mx)


def write_topography_zarr_pyramid(
    self: UniformTopographyInterface,
    fobj,
    tile_size=256,
    shard_tiles=16,
    downsample="mean",
    compression_level=6,
    detrend_mode=None,
):
    """
    Write topography as a zoomable pyramid into a single file, a zipped
    OME-Zarr (customarily with the suffix `.ozx`), see
    :func:`write_zarr_pyramid`.

    The heights are converted to a unit suited to their range; a topography
    without a unit is written as is. If the pipeline of the topography
    contains a detrending step, its `detrend_mode` is recorded.

    Parameters
    ----------
    self : :obj:`Topography`
        Topography to export.
    fobj : str or file-like object
        File to write to.
    tile_size : int, optional
        Size of the chunks, i.e. the tiles of a viewer. (Default: 256)
    shard_tiles : int, optional
        Number of chunks along each side of a shard. (Default: 16)
    downsample : str, optional
        How coarse levels are obtained, 'mean' or 'nearest'.
        (Default: 'mean')
    compression_level : int, optional
        gzip compression level of the chunks. (Default: 6)
    detrend_mode : str, optional
        How the heights were detrended, for a topography whose pipeline does
        not tell: one that owns detrended heights, e.g. after `squeeze` or
        read from a file. A detrending step in the pipeline takes
        precedence. (Default: None)
    """
    # The heights are evaluated block by block and converted to the unit
    # while they are written: neither the heights of the last pipeline steps
    # nor those in that unit exist as a whole
    heights = self.heights_view()
    for stage in self.pipeline():
        if isinstance(stage, DetrendedUniformTopography):
            # The last detrending step determines the exported data
            detrend_mode = stage.detrend_mode
    if self.unit is None:
        unit, factor = None, 1
    else:
        unit = _suggest_unit(heights, self.unit)
        factor = get_unit_conversion_factor(self.unit, unit)
    write_zarr_pyramid(
        heights,
        fobj,
        tuple(factor * s for s in self.physical_sizes),
        unit,
        tile_size=tile_size,
        shard_tiles=shard_tiles,
        downsample=downsample,
        compression_level=compression_level,
        colorbar_title="Height" if unit is None else f"Height ({unit})",
        detrend_mode=detrend_mode,
        data_scale_factor=factor,
    )


UniformTopographyInterface.register_function(
    "to_zarr_pyramid", write_topography_zarr_pyramid
)
