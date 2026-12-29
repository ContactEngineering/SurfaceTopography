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

import os
import tempfile

import numpy as np
import pytest
from NuMPI import MPI
from NuMPI.FFT import make_fft_engine
from NuMPI.Testing.Fixtures import serial_only
from scipy.io import netcdf_file

from SurfaceTopography.Exceptions import FileFormatMismatch
from SurfaceTopography.Generation import fourier_synthesis
from SurfaceTopography.IO import read_topography
from SurfaceTopography.IO.NC import NCReader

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


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("nb_record_variables", [0, 1, 2])
@pytest.mark.parametrize("record_type", ["i1", "i2", "f8"])
def test_netcdf3_data_end_netcdf_c(tmp_path, version, nb_record_variables, record_type):
    # The NetCDF C library rounds `vsize` up to four bytes also for a single
    # record variable, whose records are stored without padding
    netCDF4 = pytest.importorskip("netCDF4")
    from SurfaceTopography.IO.NC import _netcdf3_data_end
    fn = str(tmp_path / "records.nc")
    with netCDF4.Dataset(fn, "w", format="NETCDF3_CLASSIC" if version == 1 else "NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension("t", None)
        nc.createDimension("x", 5)
        nc.createVariable("heights", "f8", ("x",))[:] = np.arange(5.)
        for i in range(nb_record_variables):
            nc.createVariable(f"r{i}", record_type if i == 0 else "f8", ("t", "x"))[:] = np.ones((3, 5))
    size = os.path.getsize(fn)
    with open(fn, "rb") as f:
        # Padding after the last values need not be present
        assert size - 4 < _netcdf3_data_end(f) <= size
    if nb_record_variables > 0:
        NCReader(fn)  # Complete files are not rejected


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("nb_record_variables", [0, 1, 2])
def test_netcdf3_data_end(tmp_path, version, nb_record_variables):
    # The end of the data computed from the header is the size of complete
    # files, also with variables along the unlimited (record) dimension
    from SurfaceTopography.IO.NC import _netcdf3_data_end
    fn = str(tmp_path / "records.nc")
    with netcdf_file(fn, "w", version=version) as nc:
        nc.createDimension("t", None)
        nc.createDimension("x", 5)
        nc.createVariable("heights", "f8", ("x",))[:] = np.arange(5.)
        for i in range(nb_record_variables):
            nc.createVariable(f"r{i}", "i2" if i == 0 else "f8", ("t", "x"))[:] = np.ones((3, 5))
    with open(fn, "rb") as f:
        assert _netcdf3_data_end(f) == os.path.getsize(fn)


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
@pytest.mark.parametrize("block_size", [1, 100, 2**20])
def test_streamed_variables_write_the_same_file(tmp_path, monkeypatch, name, block_size):
    """
    The heights are converted and written block by block as the file is
    closed, instead of being assigned to scipy's variable, which holds a copy
    of them and makes another to write it. The file is the same, byte for
    byte.
    """
    from SurfaceTopography.IO import NC

    t = _topographies()[name]
    monkeypatch.setattr(NC, "_WRITE_BLOCK_SIZE", block_size)
    t.to_netcdf(str(tmp_path / "streamed.nc"))

    # As scipy writes a variable that was assigned its data
    def assign(self, name, data):
        self.variables[name][...] = data

    monkeypatch.setattr(NC._SpecialNetCDFFile, "write_streamed", assign)
    t.to_netcdf(str(tmp_path / "assigned.nc"))

    with open(tmp_path / "streamed.nc", "rb") as f, open(tmp_path / "assigned.nc", "rb") as g:
        assert f.read() == g.read()

    read = read_topography(str(tmp_path / "streamed.nc"))
    np.testing.assert_array_equal(np.ma.getmaskarray(read.heights()),
                                  np.ma.getmaskarray(t.heights()))
    np.testing.assert_array_equal(np.ma.filled(read.heights(), 0), np.ma.filled(t.heights(), 0))


@serial_only
def test_streamed_variables_without_scipy_internals(tmp_path, monkeypatch):
    """Should scipy write its variables differently one day, the data is
    assigned to the variable instead"""
    from SurfaceTopography.IO import NC

    t = _topographies()["masked"]
    t.to_netcdf(str(tmp_path / "streamed.nc"))
    monkeypatch.setattr(NC, "_SCIPY_INTERNALS", NC._SCIPY_INTERNALS + ("_gone",))
    t.to_netcdf(str(tmp_path / "assigned.nc"))
    with open(tmp_path / "streamed.nc", "rb") as f, open(tmp_path / "assigned.nc", "rb") as g:
        assert f.read() == g.read()


@serial_only
def test_write_does_not_copy_the_heights(tmp_path):
    import tracemalloc

    from SurfaceTopography import Topography

    heights = np.random.default_rng(22).standard_normal((4000, 4000))
    t = Topography(heights, (1.0, 1.0), unit="um")
    tracemalloc.start()
    t.to_netcdf(str(tmp_path / "large.nc"))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # scipy allocates (but, now, never fills) the array of the variable; the
    # conversion took another two copies
    assert peak < 1.4 * heights.nbytes, f"peak of {peak / heights.nbytes:.1f} times the data"
    np.testing.assert_array_equal(read_topography(str(tmp_path / "large.nc")).heights(), heights)
