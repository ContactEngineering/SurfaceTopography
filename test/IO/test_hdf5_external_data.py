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
HDF5 lets a dataset take its data from another file: external raw storage,
virtual datasets and external links. A measurement file must not make a
reader read other files of the machine it is parsed on, so the HDF5-based
readers refuse such files, and files too deeply nested or too large to check
safely.
"""

import os
import shutil
import time

import h5py
import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography.Exceptions import UnsupportedFormatFeature
from SurfaceTopography.IO import DATXReader, H5Reader, MatReader
from SurfaceTopography.IO.common import check_hdf5_self_contained

pytestmark = serial_only

# Value of every height in the other files; a reader that returns it has read
# another file
_FOREIGN = 42.0

KINDS = ["external storage", "virtual dataset", "external link"]


def _foreign_raw(tmp_path, nb_values):
    """A raw file of float64 values `_FOREIGN`."""
    path = tmp_path / "other.bin"
    np.full(nb_values, _FOREIGN).tofile(path)
    return path


def _foreign_h5(tmp_path, shape, attrs={}):
    """An HDF5 file with a dataset and a group `g` holding one, both of
    `_FOREIGN` values."""
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as f:
        f["heights"] = np.full(shape, _FOREIGN)
        f.create_group("g")["heights"] = np.full(shape, _FOREIGN)
        for dataset in (f["heights"], f["g/heights"]):
            dataset.attrs.update(attrs)
    return path


def _point_elsewhere(tmp_path, group, name, kind, shape, attrs={}):
    """Create `group[name]` as a dataset of `shape` whose data lives in
    another file, with attributes `attrs`."""
    if kind == "external storage":
        raw = _foreign_raw(tmp_path, int(np.prod(shape)))
        group.create_dataset(name, shape=shape, dtype="f8",
                             external=[(str(raw), 0, h5py.h5f.UNLIMITED)])
        group[name].attrs.update(attrs)
    elif kind == "virtual dataset":
        other = _foreign_h5(tmp_path, shape)
        layout = h5py.VirtualLayout(shape=shape, dtype="f8")
        layout[...] = h5py.VirtualSource(str(other), "heights", shape=shape)
        group.create_virtual_dataset(name, layout, fillvalue=0)
        group[name].attrs.update(attrs)
    elif kind == "external link":
        other = _foreign_h5(tmp_path, shape, attrs)
        group[name] = h5py.ExternalLink(str(other), "heights")
    else:
        raise ValueError(kind)


def _read(reader_class, path, as_stream, physical_sizes=(1.0, 1.0)):
    """Heights of the first channel. DATX files store their physical sizes;
    the other formats need them given."""
    if as_stream:
        with open(path, "rb") as f:
            reader = reader_class(f)
            return reader.topography(physical_sizes=physical_sizes).heights()
    reader = reader_class(str(path))
    return reader.topography(physical_sizes=physical_sizes).heights()


#
# H5
#

@pytest.mark.parametrize("as_stream", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_h5_refuses_data_from_other_files(tmp_path, kind, nested, as_stream):
    # (The H5 reader's own scan never followed external links; the file is
    # refused all the same.)
    path = tmp_path / "measurement.h5"
    with h5py.File(path, "w") as f:
        group = f.create_group("a/b") if nested else f
        _point_elsewhere(tmp_path, group, "heights", kind, (8, 8))
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        _read(H5Reader, path, as_stream)


@pytest.mark.parametrize("as_stream", [False, True])
def test_h5_refuses_external_link_to_group(tmp_path, as_stream):
    other = _foreign_h5(tmp_path, (8, 8))
    path = tmp_path / "measurement.h5"
    with h5py.File(path, "w") as f:
        f["heights"] = np.zeros((8, 8))
        f["g"] = h5py.ExternalLink(str(other), "g")
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        _read(H5Reader, path, as_stream)


#
# DATX
#

def _datx(tmp_path, file_format_examples):
    """A copy of a DATX example, and the group and name of its surface."""
    path = tmp_path / "measurement.datx"
    shutil.copy(os.path.join(file_format_examples, "datx-1.datx"), path)
    with h5py.File(path, "r") as f:
        (name,) = list(f["Data/Surface"].keys())
    return path, name


@pytest.mark.parametrize("as_stream", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_datx_refuses_data_from_other_files(tmp_path, file_format_examples,
                                            kind, as_stream):
    path, name = _datx(tmp_path, file_format_examples)
    with h5py.File(path, "r+") as f:
        surface = f["Data/Surface"]
        shape = surface[name].shape
        attrs = dict(surface[name].attrs)
        del surface[name]
        # Same shape and attributes: without the check, the reader would
        # return the other file's values as heights (for an external link,
        # only when opened by path)
        _point_elsewhere(tmp_path, surface, name, kind, shape, attrs)
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        _read(DATXReader, path, as_stream, physical_sizes=None)


@pytest.mark.parametrize("as_stream", [False, True])
def test_datx_refuses_surface_group_in_another_file(tmp_path,
                                                    file_format_examples,
                                                    as_stream):
    # The surface path of the metadata leads through an external link to a
    # group of another file
    path, name = _datx(tmp_path, file_format_examples)
    other = tmp_path / "other.h5"
    with h5py.File(path, "r+") as f, h5py.File(other, "w") as o:
        surface = f["Data/Surface"]
        dataset = o.create_group("g").create_dataset(
            name, data=np.full(surface[name].shape, _FOREIGN))
        dataset.attrs.update(surface[name].attrs)
        del f["Data/Surface"]
        f["Data/Surface"] = h5py.ExternalLink(str(other), "g")
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        _read(DATXReader, path, as_stream, physical_sizes=None)


def test_datx_checks_again_when_reading(tmp_path, file_format_examples):
    # The file changes after the reader checked it
    path, name = _datx(tmp_path, file_format_examples)
    reader = DATXReader(str(path))
    with h5py.File(path, "r+") as f:
        surface = f["Data/Surface"]
        shape = surface[name].shape
        attrs = dict(surface[name].attrs)
        del surface[name]
        _point_elsewhere(tmp_path, surface, name, "external link", shape,
                         attrs)
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        reader.topography()


#
# MATLAB 7.3
#

def _mat73_header():
    text = b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(116, b" ")
    return text + b"\0" * 8 + (0x0200).to_bytes(2, "little") + b"IM"


def _mat73(path, fill):
    """A MAT-file 7.3: an HDF5 file after a 512-byte MATLAB header.
    `fill(h5file)` creates its variables."""
    with h5py.File(path, "w", userblock_size=512) as f:
        fill(f)
    with open(path, "r+b") as f:
        f.write(_mat73_header())


def _mark_double(f, name):
    if name in f and isinstance(f.get(name, getlink=True), h5py.HardLink):
        f[name].attrs["MATLAB_class"] = np.bytes_("double")


@pytest.mark.parametrize("as_stream", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_matlab_refuses_data_from_other_files(tmp_path, kind, as_stream):
    # (MAT-files are always opened through a Python stream; HDF5 then cannot
    # follow an external link to another file. It is refused all the same.)
    path = tmp_path / "measurement.mat"

    def fill(f):
        _point_elsewhere(tmp_path, f, "z", kind, (3, 4))
        _mark_double(f, "z")

    _mat73(path, fill)
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        _read(MatReader, path, as_stream)


def test_matlab_checks_again_when_reading(tmp_path):
    path = tmp_path / "measurement.mat"

    def ordinary(f):
        f["z"] = np.zeros((3, 4))
        _mark_double(f, "z")

    _mat73(path, ordinary)
    reader = MatReader(str(path))

    def foreign(f):
        _point_elsewhere(tmp_path, f, "z", "external storage", (3, 4))
        _mark_double(f, "z")

    _mat73(path, foreign)
    with pytest.raises(UnsupportedFormatFeature, match="another file"):
        reader.topography(physical_sizes=(1.0, 1.0))


#
# Structure of the file
#

def _deep(path, depth, userblock_size=0):
    """An HDF5 file with groups nested `depth` deep and a 2D dataset."""
    with h5py.File(path, "w", libver="latest",
                   userblock_size=userblock_size) as f:
        f["heights"] = np.zeros((4, 4))
        _mark_double(f, "heights")
        group = f
        for _ in range(depth):
            group = group.create_group("g")


def test_h5_refuses_deeply_nested_file_quickly(tmp_path):
    path = tmp_path / "deep.h5"
    _deep(path, 1000)
    start = time.perf_counter()
    with pytest.raises(UnsupportedFormatFeature, match="deep"):
        _read(H5Reader, path, True)
    assert time.perf_counter() - start < 2


def test_matlab_refuses_deeply_nested_file_quickly(tmp_path):
    path = tmp_path / "deep.mat"
    _deep(path, 1000, userblock_size=512)
    with open(path, "r+b") as f:
        f.write(_mat73_header())
    start = time.perf_counter()
    with pytest.raises(UnsupportedFormatFeature, match="deep"):
        _read(MatReader, path, True)
    assert time.perf_counter() - start < 2


def test_check_limits_depth_and_number_of_objects(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as f:
        f.create_group("a/b/c")
        for k in range(10):
            f[f"d{k}"] = np.zeros(2)
    with h5py.File(path, "r") as f:
        check_hdf5_self_contained(f, max_depth=3, max_objects=13)
        with pytest.raises(UnsupportedFormatFeature, match="deep"):
            check_hdf5_self_contained(f, max_depth=2)
        with pytest.raises(UnsupportedFormatFeature, match="objects"):
            check_hdf5_self_contained(f, max_objects=12)


def test_check_accepts_soft_links_and_cycles(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as f:
        f["g/heights"] = np.zeros((4, 4))
        f["g/loop"] = f["g"]  # hard-link cycle
        f["alias"] = h5py.SoftLink("/g/heights")
    with h5py.File(path, "r") as f:
        check_hdf5_self_contained(f)
    assert H5Reader(str(path)).topography(
        physical_sizes=(1.0, 1.0)).nb_grid_pts == (4, 4)


def test_readers_do_not_follow_references(tmp_path, file_format_examples):
    # A dataset reachable only through an object reference is invisible to
    # the check. No reader follows references; this test fails if one
    # starts to, so that the check is extended first.
    raw = _foreign_raw(tmp_path, 16)

    def hide(f, name="hidden"):
        # An anonymous dataset with external storage, referenced from an
        # attribute and from a reference dataset
        anonymous = f.create_dataset(
            None, shape=(4, 4), dtype="f8",
            external=[(str(raw), 0, h5py.h5f.UNLIMITED)])
        f.create_dataset(name, data=anonymous.ref,
                         dtype=h5py.ref_dtype)
        return anonymous.ref

    path = tmp_path / "measurement.h5"
    with h5py.File(path, "w") as f:
        f["heights"] = np.zeros((4, 4))
        f["heights"].attrs["link"] = hide(f)
    reader = H5Reader(str(path))
    for channel in reader.channels:
        heights = reader.topography(channel_index=channel.index,
                                    physical_sizes=(1.0, 1.0)).heights()
        assert not np.any(heights == _FOREIGN)

    path = tmp_path / "measurement.mat"

    def fill(f):
        f["z"] = np.zeros((3, 4))
        _mark_double(f, "z")
        hide(f, "c")
        f["c"].attrs["MATLAB_class"] = np.bytes_("cell")

    _mat73(path, fill)
    reader = MatReader(str(path))
    for channel in reader.channels:
        heights = reader.topography(channel_index=channel.index,
                                    physical_sizes=(1.0, 1.0)).heights()
        assert not np.any(heights == _FOREIGN)

    path, name = _datx(tmp_path, file_format_examples)
    with h5py.File(path, "r+") as f:
        f["Data/Surface"][name].attrs["link"] = hide(f)
    assert not np.any(_read(DATXReader, path, False, physical_sizes=None)
                      == _FOREIGN)


def test_readers_still_read_ordinary_files(tmp_path, file_format_examples):
    # The check must not refuse ordinary files of each format
    heights = _read(H5Reader, os.path.join(file_format_examples,
                                           "surface.2048x2048.h5"), True)
    assert heights.shape == (2048, 2048)
    heights = _read(DATXReader, os.path.join(file_format_examples,
                                             "datx-1.datx"), True,
                    physical_sizes=None)
    assert heights.shape == (1000, 1000)
    path = tmp_path / "ordinary.mat"

    def fill(f):
        f["z"] = np.arange(12.0).reshape(3, 4)
        _mark_double(f, "z")

    _mat73(path, fill)
    assert _read(MatReader, path, True).shape == (4, 3)
