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
import random
import shutil
import time
import tracemalloc

import h5py
import numpy as np
import pytest
from NuMPI.Testing.Fixtures import serial_only

from SurfaceTopography.Exceptions import CannotDetectFileFormat, UnsupportedFormatFeature
from SurfaceTopography.IO import DATXReader, H5Reader, MatReader, open_topography
from SurfaceTopography.IO.common import HDF5_MAX_DEPTH, check_hdf5_self_contained, visit_hdf5
from SurfaceTopography.IO.limits import LimitSettingError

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
    # The reader is closed before the stream it reads from, as h5py needs
    if as_stream:
        with open(path, "rb") as f, reader_class(f) as reader:
            return reader.topography(physical_sizes=physical_sizes).heights()
    with reader_class(str(path)) as reader:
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


def _aliased_chain(path, depth):
    """A chain of `depth` nested groups, each also linked from the root.
    Walked breadth-first, every group is at depth 1; HDF5's traversal goes
    down the whole chain."""
    with h5py.File(path, "w") as f:
        group = f
        groups = []
        for _ in range(depth):
            group = group.create_group("g")
            groups.append(group)
        group["heights"] = np.zeros((4, 4))
        for i, group in enumerate(groups):
            f[f"a{i:06d}"] = group


def test_aliases_do_not_get_round_the_depth_limit(tmp_path):
    # Readers traverse the file with HDF5's recursive traversal, which goes
    # as deep as the chain; a chain of 20,000 groups crashed the reader
    path = tmp_path / "aliased.h5"
    _aliased_chain(path, HDF5_MAX_DEPTH + 36)
    with h5py.File(path, "r") as f:
        with pytest.raises(UnsupportedFormatFeature, match="deep"):
            check_hdf5_self_contained(f)
    with pytest.raises(UnsupportedFormatFeature, match="deep"):
        H5Reader(str(path))
    # Format detection reports what each reader refused
    with pytest.raises(CannotDetectFileFormat, match="deep"):
        open_topography(str(path))


def _visited(group, visit):
    """Names and object types `visit` calls back with, in order."""
    names = []
    visit(group, lambda name, obj: names.append((name, type(obj).__name__)))
    return names


def _crafted(path):
    with h5py.File(path, "w") as f:
        f["z/heights"] = np.zeros((2, 2))
        f["b/c/d"] = np.zeros(3)
        f["b/alias"] = f["z"]  # reached again, under another name
        f["b/up"] = f["/"]  # cycle
        f["a_soft"] = h5py.SoftLink("/z/heights")
        f["\u00e9"] = np.zeros(1)  # sorts by its UTF-8 bytes
        f["B"] = np.zeros(1)
        f.create_group("empty")


def test_visit_hdf5_visits_like_visititems(tmp_path, file_format_examples):
    # Readers number channels in the order they visit datasets, so the
    # bounded walk must visit what visititems does, in the same order
    _crafted(tmp_path / "crafted.h5")
    _aliased_chain(tmp_path / "aliased.h5", 10)
    paths = [tmp_path / "crafted.h5", tmp_path / "aliased.h5"] + [
        os.path.join(file_format_examples, name)
        for name in sorted(os.listdir(file_format_examples))
        if open(os.path.join(file_format_examples, name), "rb").read(8)
        == b"\x89HDF\r\n\x1a\n"]
    assert len(paths) > 2
    for path in paths:
        with h5py.File(path, "r") as f:
            expected = _visited(f, h5py.Group.visititems)
            assert _visited(f, visit_hdf5) == expected, path
            for name, kind in expected:
                if kind == "Group":
                    assert _visited(f[name], visit_hdf5) == \
                        _visited(f[name], h5py.Group.visititems), (path, name)


def _random_file(path, rng):
    """Groups, datasets, hard links back to any group (aliases and cycles)
    and soft links, at random."""
    with h5py.File(path, "w") as f:
        groups = [f]
        for _ in range(rng.randint(1, 12)):
            parent = rng.choice(groups)
            name = rng.choice("abcB\u00e9_z") + str(rng.randint(0, 3))
            if name not in parent:
                groups.append(parent.create_group(name))
        for i in range(rng.randint(0, 8)):
            rng.choice(groups)[f"d{rng.choice('abcBz')}{i}"] = np.zeros(2)
        for i in range(rng.randint(0, 10)):
            parent, target = rng.choice(groups), rng.choice(groups)
            name = f"{rng.choice('aBcyz')}l{i}"
            if name not in parent:
                parent[name] = target
        for i in range(rng.randint(0, 3)):
            rng.choice(groups)[f"s{i}"] = h5py.SoftLink("/")


@pytest.mark.parametrize("seed", range(100))
def test_visit_hdf5_visits_like_visititems_in_random_files(tmp_path, seed):
    # HDF5 calls back once for an object with several hard links, but may
    # reach one with a single link again through a cycle; starting from
    # every group covers cycles leading back above the start
    path = tmp_path / "random.h5"
    _random_file(path, random.Random(seed))
    with h5py.File(path, "r") as f:
        expected = _visited(f, h5py.Group.visititems)
        assert _visited(f, visit_hdf5) == expected
        for name, kind in expected:
            if kind == "Group":
                assert _visited(f[name], visit_hdf5) == \
                    _visited(f[name], h5py.Group.visititems), name


def test_visit_hdf5_stops_when_asked(tmp_path):
    # Like visititems, a value other than None stops the walk and is
    # returned
    _crafted(tmp_path / "crafted.h5")
    with h5py.File(tmp_path / "crafted.h5", "r") as f:
        assert visit_hdf5(f, lambda name, obj: name if name == "b/c" else None) \
            == "b/c"


def test_visit_hdf5_limits_depth_and_number_of_objects(tmp_path):
    _aliased_chain(tmp_path / "aliased.h5", 10)
    with h5py.File(tmp_path / "aliased.h5", "r") as f:
        with pytest.raises(UnsupportedFormatFeature, match="deep"):
            visit_hdf5(f, lambda name, obj: None, max_depth=9)
        with pytest.raises(UnsupportedFormatFeature, match="objects"):
            visit_hdf5(f, lambda name, obj: None, max_objects=15)


# The chain of `_aliased_chain(path, 10)` is 10 groups deep, and the file
# holds 21 links: "g" and the 10 aliases in the root, "g" in nine groups of
# the chain and "heights" in the last
@pytest.mark.parametrize("variable, size, refusal", [
    ("SURFACETOPOGRAPHY_HDF5_MAX_DEPTH", 10, "deep"),
    ("SURFACETOPOGRAPHY_HDF5_MAX_OBJECTS", 21, "objects"),
])
@pytest.mark.parametrize("walk", [
    lambda f: visit_hdf5(f, lambda name, obj: None),
    check_hdf5_self_contained,
], ids=["visit_hdf5", "check_hdf5_self_contained"])
def test_limits_from_environment_variables(tmp_path, monkeypatch, variable,
                                           size, refusal, walk):
    # Without arguments, the limits are set by the environment variables:
    # a file of exactly the limit's size is read, one just over it refused
    _aliased_chain(tmp_path / "aliased.h5", 10)
    with h5py.File(tmp_path / "aliased.h5", "r") as f:
        monkeypatch.setenv(variable, str(size))
        walk(f)
        monkeypatch.setenv(variable, str(size - 1))
        with pytest.raises(UnsupportedFormatFeature, match=refusal):
            walk(f)


@pytest.mark.parametrize("variable", ["SURFACETOPOGRAPHY_HDF5_MAX_DEPTH",
                                      "SURFACETOPOGRAPHY_HDF5_MAX_OBJECTS"])
def test_invalid_limit_settings(file_format_examples, monkeypatch, variable):
    # An invalid setting is reported, not taken for a file that cannot be
    # read
    monkeypatch.setenv(variable, "64 levels")
    with pytest.raises(LimitSettingError, match=variable):
        open_topography(
            os.path.join(file_format_examples, "multiple_data_sets.h5"))


def test_walk_counts_links_before_descending(tmp_path):
    # A chain of 63 groups, each with 500 links: the walk descends first
    # ("0next" sorts first), so the names of every group on the chain wait
    # to be visited. They count towards the limit when they are read, so
    # no more than about the limit of them is held at once, not 63 times
    # as many
    path = tmp_path / "wide.h5"
    with h5py.File(path, "w") as f:
        f["data"] = np.zeros(1)
        group = f
        for _ in range(63):
            for i in range(500):
                group[f"d{i:04d}"] = f["data"]
            group = group.create_group("0next")
    with h5py.File(path, "r") as f:
        tracemalloc.start()
        try:
            with pytest.raises(UnsupportedFormatFeature, match="objects"):
                visit_hdf5(f, lambda name, obj: None, max_objects=1000)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    # About 50 kB; 1.5 MB when every group on the path held its names
    assert peak < 256 * 1024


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
        # A dataset with external storage in an anonymous group, which a
        # link to itself keeps in the file without any path from the root;
        # referenced from an attribute and from a reference dataset
        group = h5py.Group(h5py.h5g.create(f.id, None))
        group["self"] = group
        hidden = group.create_dataset(
            "heights", shape=(4, 4), dtype="f8",
            external=[(str(raw), 0, h5py.h5f.UNLIMITED)])
        f.create_dataset(name, data=hidden.ref, dtype=h5py.ref_dtype)
        return hidden.ref

    def assert_hidden(path, name="hidden"):
        # The reference leads to the other file's data, and nothing else
        # does: the check does not see it
        with h5py.File(path, "r") as f:
            assert np.all(f[f[name][()]][()] == _FOREIGN)
            check_hdf5_self_contained(f)

    path = tmp_path / "measurement.h5"
    with h5py.File(path, "w") as f:
        f["heights"] = np.zeros((4, 4))
        f["heights"].attrs["link"] = hide(f)
    assert_hidden(path)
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
    assert_hidden(path, "c")
    reader = MatReader(str(path))
    for channel in reader.channels:
        heights = reader.topography(channel_index=channel.index,
                                    physical_sizes=(1.0, 1.0)).heights()
        assert not np.any(heights == _FOREIGN)

    path, name = _datx(tmp_path, file_format_examples)
    with h5py.File(path, "r+") as f:
        f["Data/Surface"][name].attrs["link"] = hide(f)
    assert_hidden(path)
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
