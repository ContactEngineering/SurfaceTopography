#
# Copyright 2019-2022 Lars Pastewka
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

import io
import os
import tempfile

import numpy as np
import pytest
from NuMPI import MPI
from NuMPI.FFT import make_fft_engine
from NuMPI.Testing.Fixtures import serial_only
from scipy.io import netcdf_file

from SurfaceTopography import Topography
from SurfaceTopography.Exceptions import CorruptFile, FileFormatMismatch
from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.IO import read_topography
from SurfaceTopography.IO.NC import NCReader
from SurfaceTopography.Support.UnitConversion import mangle_length_unit_utf8

from .test_io import binary_example_file_list, explicit_physical_sizes


@pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1,
    reason="FIXME! This tests often stalls (randomly) on multiple MPI processes; disabling for now",
)
def test_save_and_load(maxcomm):
    nb_grid_pts = (128, 128)
    size = (3, 3)

    np.random.seed(1)
    t = fourier_synthesis(nb_grid_pts, size, 0.8, rms_slope=0.1, unit="µm")

    fft = make_fft_engine(nb_grid_pts, communicator=maxcomm)
    dt = t.domain_decompose(
        fft.subdomain_locations, fft.nb_subdomain_grid_pts, communicator=maxcomm
    )
    assert t.unit == "µm"
    assert dt.unit == "µm"
    if maxcomm.size > 1:
        assert dt.is_domain_decomposed

    # Save file
    dt.to_netcdf("parallel_save_test.nc")

    # Attempt to open full file on each MPI process
    t2 = read_topography("parallel_save_test.nc")

    assert t.physical_sizes == t2.physical_sizes
    assert t.unit == t2.unit
    np.testing.assert_array_almost_equal(t.heights(), t2.heights())

    # Attempt to open file in parallel
    r = NCReader("parallel_save_test.nc", communicator=maxcomm)

    assert r.channels[0].nb_grid_pts == nb_grid_pts

    t3 = r.topography(
        subdomain_locations=fft.subdomain_locations,
        nb_subdomain_grid_pts=fft.nb_subdomain_grid_pts,
    )

    assert t.physical_sizes == t3.physical_sizes
    assert t.unit == t3.unit
    np.testing.assert_array_almost_equal(dt.heights(), t3.heights())

    assert t3.is_periodic


@pytest.mark.parametrize("masked", [False, True])
def test_parallel_roundtrip_in_slabs(comm, masked):
    """Every process writes and reads its slab; undefined points are on the
    first process only"""
    nx, ny = 23, 17
    heights = np.random.default_rng(5).standard_normal((nx, ny))
    if masked:
        heights = np.ma.masked_array(heights, mask=np.zeros((nx, ny), dtype=bool))
        heights.mask[1, 2:5] = True
    step = nx // comm.size
    start = comm.rank * step
    nb_rows = nx - start if comm.rank == comm.size - 1 else step
    t = Topography(heights, (2.0, 3.0), unit="nm", periodic=True)
    dt = t.domain_decompose((start, 0), (nb_rows, ny), communicator=comm)
    assert dt.is_domain_decomposed == (comm.size > 1)

    def check(topography, expected):
        assert topography.physical_sizes == (2.0, 3.0)
        assert topography.nb_grid_pts == (nx, ny)
        assert topography.unit == "nm"
        assert topography.is_periodic
        np.testing.assert_array_equal(np.ma.filled(topography.heights(), 0), np.ma.filled(expected, 0))
        np.testing.assert_array_equal(np.ma.getmaskarray(topography.heights()), np.ma.getmaskarray(expected))

    # (One file name for all processes of the communicator)
    fn = f"parallel_roundtrip_{comm.size}_{masked}.nc"
    try:
        dt.to_netcdf(fn)
        comm.Barrier()
        reader = NCReader(fn, communicator=comm)
        assert reader.channels[0].nb_grid_pts == (nx, ny)
        local = reader.topography(subdomain_locations=(start, 0), nb_subdomain_grid_pts=(nb_rows, ny))
        assert local.is_domain_decomposed == (comm.size > 1)
        assert local.has_undefined_data == masked
        check(local, heights[start:start + nb_rows])
        reader.close()
        # Every process reads the whole file on its own
        reader = NCReader(fn, communicator=MPI.COMM_SELF)
        check(reader.topography(), heights)
        reader.close()
    finally:
        comm.Barrier()
        if comm.rank == 0 and os.path.exists(fn):
            os.remove(fn)


def test_packed_heights_are_decoded_in_double_precision(tmp_path):
    fn = str(tmp_path / "packed.nc")
    with netcdf_file(fn, "w") as nc:
        nc.createDimension("x", 2)
        nc.createDimension("y", 3)
        var = nc.createVariable("heights", "i2", ("x", "y"))
        var[:] = [[30000, -30000, 1], [2, 3, 4]]
        var.scale_factor = np.int16(4)
        var.add_offset = np.int16(10)
    heights = read_topography(fn, physical_sizes=(1.0, 1.0)).heights()
    assert heights.dtype == np.float64
    np.testing.assert_array_equal(heights, [[120010.0, -119990.0, 14.0], [18.0, 22.0, 26.0]])

    with netcdf_file(fn, "w") as nc:
        nc.createDimension("x", 2)
        nc.createDimension("y", 3)
        var = nc.createVariable("heights", "f4", ("x", "y"))
        var[:] = [[0.25, 0.5, 0.75], [1.0, 1.25, 1.5]]
        var.scale_factor = np.float32(1)
        var.add_offset = np.float32(100000000)
    heights = read_topography(fn, physical_sizes=(1.0, 1.0)).heights()
    np.testing.assert_array_equal(heights, 100000000 + np.array([[0.25, 0.5, 0.75], [1.0, 1.25, 1.5]]))


@serial_only
def test_save_and_load_no_unit():
    nb_grid_pts = (128, 128)
    size = (3, 3)

    np.random.seed(1)
    t = fourier_synthesis(nb_grid_pts, size, 0.8, rms_slope=0.1)

    # Save file
    t.to_netcdf("no_unit.nc")

    t2 = read_topography("no_unit.nc")

    assert t.physical_sizes == t2.physical_sizes
    assert "unit" not in t2.info
    np.testing.assert_array_almost_equal(t.heights(), t2.heights())


@serial_only
def test_save_and_load_angstrom_unit():
    nb_grid_pts = (128, 128)
    size = (3, 3)

    np.random.seed(1)
    t = fourier_synthesis(nb_grid_pts, size, 0.8, rms_slope=0.1, unit="Å")

    # Save file
    t.to_netcdf("angstrom_unit.nc")

    t2 = read_topography("angstrom_unit.nc")

    assert t.unit == t2.unit
    assert t.physical_sizes == t2.physical_sizes
    assert "unit" not in t2.info
    np.testing.assert_array_almost_equal(t.heights(), t2.heights())


@serial_only
def test_load_no_physical_sizes():
    nb_grid_pts = (128, 128)
    size = (3, 3)

    np.random.seed(1)
    t = fourier_synthesis(nb_grid_pts, size, 0.8, rms_slope=0.1)

    # Topographies always have physical size information, we need to create a
    # NetCDF file without any manually
    with netcdf_file("no_physical_sizes.nc", "w") as nc:
        nc.createDimension("x", nb_grid_pts[0])
        nc.createDimension("y", nb_grid_pts[1])
        nc.createVariable("heights", "f8", ("x", "y"))
        nc.variables["heights"][...] = t.heights()

    # Attempt to open full file on each process
    # with pytest.raises(ValueError):
    #    # This raises an error because the physical sizes are not present
    #    t2 = read_topography('no_physical_sizes.nc')
    t2 = read_topography("no_physical_sizes.nc", physical_sizes=size)

    assert t.physical_sizes == t2.physical_sizes
    assert "unit" not in t2.info
    np.testing.assert_array_almost_equal(t.heights(), t2.heights())


@serial_only
def test_save_and_load_line_scan():
    nb_grid_pts = (128,)
    size = (3,)

    np.random.seed(1)
    t = fourier_synthesis(nb_grid_pts, size, 0.8, rms_slope=0.1, unit="µm")

    with tempfile.TemporaryDirectory() as d:
        tmpfn = f"{d}/line_scan.nc"

        # Save file
        t.to_netcdf(tmpfn)

        # Read file
        t2 = read_topography(tmpfn)

        assert t == t2


@serial_only
@pytest.mark.parametrize("fn", binary_example_file_list)
def test_save_and_load_binary_files(fn):
    if fn in explicit_physical_sizes:
        return
    t = read_topography(fn)
    with tempfile.TemporaryDirectory() as d:
        tmpfn = f"{d}/tmp.nc"

        # Save file
        t.to_netcdf(tmpfn)

        # Read file
        t2 = read_topography(tmpfn)

        # Check that the two topographies equal
        assert t == t2


@serial_only
def test_netcdf_without_heights(tmp_path):
    # NetCDF files following other conventions (here: the layout used by
    # GXSM) must be rejected cleanly such that format detection can continue
    fn = str(tmp_path / "gxsm.nc")
    with netcdf_file(fn, "w") as nc:
        for name, n in [("time", 1), ("value", 1), ("dimy", 3), ("dimx", 4)]:
            nc.createDimension(name, n)
        v = nc.createVariable("H", "h", ("time", "value", "dimy", "dimx"))
        v[...] = np.arange(12).reshape(1, 1, 3, 4)
    with pytest.raises(FileFormatMismatch):
        NCReader(fn)


@pytest.mark.parametrize("version", [1, 2, 5])
@pytest.mark.parametrize("nb_record_variables", [0, 1, 2])
@pytest.mark.parametrize("record_type", ["i1", "i2", "f8"])
def test_record_variables_netcdf_c(tmp_path, version, nb_record_variables, record_type):
    # Files with variables along the unlimited (record) dimension are read.
    # (The NetCDF C library rounds `vsize` up to four bytes also for a single
    # record variable, whose records are stored without padding; sizes are
    # computed from the dimensions.)
    netCDF4 = pytest.importorskip("netCDF4")
    fn = str(tmp_path / "records.nc")
    formats = {1: "NETCDF3_CLASSIC", 2: "NETCDF3_64BIT_OFFSET", 5: "NETCDF3_64BIT_DATA"}
    with netCDF4.Dataset(fn, "w", format=formats[version]) as nc:
        nc.createDimension("t", None)
        nc.createDimension("x", 5)
        nc.createVariable("heights", "f8", ("x",))[:] = np.arange(5.)
        for i in range(nb_record_variables):
            nc.createVariable(f"r{i}", record_type if i == 0 else "f8", ("t", "x"))[:] = np.ones((3, 5))
    np.testing.assert_array_equal(NCReader(fn).topography(physical_sizes=(1.0,)).heights(), np.arange(5.))

    # The last record is missing
    with open(fn, "rb") as f:
        data = f.read()
    if nb_record_variables > 0:
        with pytest.raises(CorruptFile, match="truncated"):
            NCReader(io.BytesIO(data[:-10]))


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("nb_record_variables", [0, 1, 2])
def test_record_variables_scipy(tmp_path, version, nb_record_variables):
    fn = str(tmp_path / "records.nc")
    with netcdf_file(fn, "w", version=version) as nc:
        nc.createDimension("t", None)
        nc.createDimension("x", 5)
        nc.createVariable("heights", "f8", ("x",))[:] = np.arange(5.)
        for i in range(nb_record_variables):
            nc.createVariable(f"r{i}", "i2" if i == 0 else "f8", ("t", "x"))[:] = np.ones((3, 5))
    np.testing.assert_array_equal(NCReader(fn).topography(physical_sizes=(1.0,)).heights(), np.arange(5.))


def test_truncated_file():
    stream = io.BytesIO()
    _topographies()["masked"].to_netcdf(stream)
    data = stream.getvalue()
    with pytest.raises(CorruptFile, match="truncated"):
        NCReader(io.BytesIO(data[:-100]))
    with pytest.raises(CorruptFile, match="truncated"):
        NCReader(io.BytesIO(data[:50]))
    with pytest.raises(TypeError, match="not a valid NetCDF 3 file"):
        NCReader(io.BytesIO(b"something else" + data))


def _topographies():
    rng = np.random.default_rng(21)
    heights = np.cumsum(rng.standard_normal((37, 53)), axis=0)
    masked = np.ma.masked_array(heights.copy(), mask=rng.random(heights.shape) < 0.1)
    from SurfaceTopography import Topography, UniformLineScan

    return {
        "map": Topography(heights, (2.0, 3.0), unit="um"),
        "detrended": Topography(heights, (2.0, 3.0), unit="um").detrend("height"),
        "masked": Topography(masked, (2.0, 3.0), unit="um", info={"a": 1}),
        "fortran": Topography(np.asfortranarray(heights), (2.0, 3.0), periodic=True),
        "line scan": UniformLineScan(heights[:, 0], 2.0, unit="nm"),
    }


@serial_only
@pytest.mark.parametrize("name", ["map", "detrended", "masked", "fortran", "line scan"])
@pytest.mark.parametrize("block_size", [1, 100])
def test_blocks_write_the_same_file(monkeypatch, name, block_size):
    """
    The heights are converted and written block by block. The file does not
    depend on the size of the blocks, a stream that cannot seek receives the
    same bytes, and the stream is not closed.
    """
    from SurfaceTopography.IO import NC

    t = _topographies()[name]
    reference = io.BytesIO()
    t.to_netcdf(reference)
    assert not reference.closed

    class OneWayStream(io.RawIOBase):
        data = b""

        def writable(self):
            return True

        def write(self, data):
            self.data += bytes(data)
            return len(data)

    monkeypatch.setattr(NC, "_WRITE_BLOCK_SIZE", block_size)
    stream = OneWayStream()
    t.to_netcdf(stream)
    assert stream.data == reference.getvalue()

    reference.seek(0)
    read = read_topography(reference)
    assert not reference.closed
    np.testing.assert_array_equal(np.ma.getmaskarray(read.heights()),
                                  np.ma.getmaskarray(t.heights()))
    np.testing.assert_array_equal(np.ma.filled(read.heights(), 0), np.ma.filled(t.heights(), 0))
    assert read.physical_sizes == t.physical_sizes
    assert read.unit == (None if t.unit is None else mangle_length_unit_utf8(t.unit))
    assert read.is_periodic == t.is_periodic
    assert read.info == t.info


@serial_only
@pytest.mark.parametrize("name", ["map", "masked", "line scan"])
@pytest.mark.parametrize("format", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA", None])
def test_other_libraries_read_our_files(tmp_path, name, format):
    """scipy (as versions of this package up to 1.32 read the files) and
    the netCDF library see the same heights and the same undefined points"""
    t = _topographies()[name]
    fn = str(tmp_path / "ours.nc")
    kwargs = {} if format is None else {"format": format}
    t.to_netcdf(fn, **kwargs)
    mask = np.ma.getmaskarray(t.heights())
    heights = np.ma.filled(t.heights(), 0)

    if format != "NETCDF3_64BIT_DATA":  # scipy does not know CDF-5
        with netcdf_file(fn, maskandscale=True, mmap=False) as nc:
            h = nc.variables["heights"][...]
            np.testing.assert_array_equal(np.ma.getmaskarray(h), mask)
            np.testing.assert_array_equal(np.ma.filled(h, 0), heights)
            if mask.any():
                np.testing.assert_array_equal(nc.variables["mask"][...] != 0, mask)
            assert float(nc.variables["x"].length) == t.physical_sizes[0]
            assert nc.variables["x"].unit == t.unit.encode()

    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(fn) as nc:
        assert nc.data_model == (format or "NETCDF3_64BIT_OFFSET")
        h = nc["heights"][...]
        np.testing.assert_array_equal(np.ma.getmaskarray(h), mask)
        np.testing.assert_array_equal(np.ma.filled(h, 0), heights)

    with pytest.raises(ValueError, match="Unknown NetCDF format"):
        t.to_netcdf(fn, format="NETCDF4")


def test_reads_files_of_earlier_versions(tmp_path):
    """Up to version 1.32, scipy wrote the files with `maskandscale`: masked
    heights hold the fill value of the masked array, which the attributes
    `_FillValue` and `missing_value` name, next to the variable `mask`"""
    t = _topographies()["masked"]
    h = t.heights()
    fn = str(tmp_path / "earlier.nc")
    with netcdf_file(fn, "w", version=2, maskandscale=True) as nc:
        nc.json = '{"a": 1}'
        nc.createDimension("x", h.shape[0])
        nc.createDimension("y", h.shape[1])
        heights_var = nc.createVariable("heights", "f8", ("x", "y"))
        mask_var = nc.createVariable("mask", "b", ("x", "y"))
        mask_var.maskandscale = False
        x_var = nc.createVariable("x", "f8", ("x",))
        x_var.length = 2.0
        x_var.periodic = 0
        x_var.unit = "um"
        x_var[...] = np.arange(h.shape[0]) / h.shape[0] * 2.0
        y_var = nc.createVariable("y", "f8", ("y",))
        y_var.length = 3.0
        y_var.periodic = 0
        y_var.unit = "um"
        y_var[...] = np.arange(h.shape[1]) / h.shape[1] * 3.0
        heights_var[...] = h
        mask_var[...] = np.ma.getmask(h)
        heights_var.unit = "um"
    read = read_topography(fn)
    np.testing.assert_array_equal(np.ma.getmaskarray(read.heights()), np.ma.getmaskarray(h))
    np.testing.assert_array_equal(np.ma.filled(read.heights(), 0), np.ma.filled(h, 0))
    assert read.physical_sizes == (2.0, 3.0)
    assert read.unit == "µm"
    assert read.info == {"a": 1}


@serial_only
def test_write_and_read_do_not_copy_the_heights(tmp_path):
    import tracemalloc

    from SurfaceTopography import Topography

    heights = np.random.default_rng(22).standard_normal((4000, 4000))
    t = Topography(heights, (1.0, 1.0), unit="um")
    tracemalloc.start()
    t.to_netcdf(str(tmp_path / "large.nc"))
    _, peak = tracemalloc.get_traced_memory()
    # The conversion to the byte order of the file works on blocks
    assert peak < 0.2 * heights.nbytes, f"peak of {peak / heights.nbytes:.1f} times the data"

    tracemalloc.reset_peak()
    read = read_topography(str(tmp_path / "large.nc"))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # The heights themselves, and nothing else of their size
    assert peak < 1.2 * heights.nbytes, f"peak of {peak / heights.nbytes:.1f} times the data"
    np.testing.assert_array_equal(read.heights(), heights)


@pytest.mark.parametrize("masked", [False, True])
def test_parallel_write_in_blocks(comm, masked, monkeypatch):
    """The processes write block by block, also when they hold different
    numbers of blocks"""
    from SurfaceTopography.IO import NC

    # Two rows per block
    nx, ny = 11, 4
    monkeypatch.setattr(NC, "_WRITE_BLOCK_SIZE", 2 * ny)
    heights = np.arange(nx * ny, dtype=float).reshape(nx, ny)
    if masked:
        heights = np.ma.masked_array(heights, mask=np.zeros((nx, ny), dtype=bool))
        heights[1, 2] = np.ma.masked
        heights[nx - 1, 0] = np.ma.masked
    # Unequal slabs along x: the first process has the remainder, too
    n = nx // comm.size
    start = 0 if comm.rank == 0 else n * comm.rank + nx % comm.size
    stop = n * (comm.rank + 1) + nx % comm.size
    dt = Topography(heights, (1.0, 2.0), unit="nm").domain_decompose(
        (start, 0), (stop - start, ny), communicator=comm)
    fn = f"parallel_blocks_{comm.size}_{masked}.nc"
    try:
        dt.to_netcdf(fn)
        comm.Barrier()
        if comm.rank == 0:
            t2 = read_topography(fn)
            assert t2.has_undefined_data == masked
            np.testing.assert_array_equal(np.ma.getmaskarray(t2.heights()), np.ma.getmaskarray(heights))
            np.testing.assert_array_equal(np.ma.filled(t2.heights(), 0.0), np.ma.filled(heights, 0.0))
        comm.Barrier()
    finally:
        if comm.rank == 0 and os.path.exists(fn):
            os.remove(fn)
