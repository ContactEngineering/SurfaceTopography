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
Tests of `processing_steps`, the list of what this package did to the heights
"""

import io
import itertools
import json
import pickle

import numpy as np
import pytest
from NuMPI import MPI

from SurfaceTopography import (NonuniformLineScan, Topography, UniformLineScan,
                               read_topography)
from SurfaceTopography.Metadata import ProcessingStepModel


def make_topography():
    rng = np.random.default_rng(7)
    x, y = np.mgrid[:19, :23]
    heights = 0.3 * x + 0.1 * y + 0.01 * x * x + rng.standard_normal((19, 23))
    heights = np.ma.masked_array(heights, mask=rng.random(heights.shape) < 0.05)
    return Topography(heights, (2.0, 3.0), unit="um")


#: A chain of pipeline steps A, B, C
CHAIN = [
    lambda t: t.fill_undefined_data(0.0),
    lambda t: t.detrend("curvature"),
    lambda t: t.to_unit("nm"),
]


def run(topography, squeeze_after=()):
    """Apply `CHAIN`, squeezing after the steps whose index is listed (-1 is
    before the first, an index twice squeezes twice)"""
    for _ in range(squeeze_after.count(-1)):
        topography = topography.squeeze()
    for i, step in enumerate(CHAIN):
        topography = step(topography)
        for _ in range(squeeze_after.count(i)):
            topography = topography.squeeze()
    return topography


def test_no_steps_for_data_that_was_passed_in():
    assert make_topography().processing_steps == []
    assert UniformLineScan(np.arange(5.0), 1.0).processing_steps == []
    assert NonuniformLineScan(np.arange(5.0), np.arange(5.0)).processing_steps == []


def test_steps_of_a_live_pipeline():
    steps = run(make_topography()).processing_steps
    assert [step["name"] for step in steps] == ["interpolation", "polynomial levelling", "other"]
    for step in steps:
        # The entries have the shape of those of `info["processing"]["steps"]`
        assert ProcessingStepModel(**step).model_dump(exclude_none=True) == step
        assert step["applied_by"] == "software"
        assert step["software"] == "SurfaceTopography"
    assert steps[0]["parameters"] == {"method": "constant", "fill_value": 0.0}
    assert steps[1]["parameters"]["detrend_mode"] == "curvature"
    assert steps[1]["parameters"]["order"] == 2
    assert len(steps[1]["parameters"]["coefficients"]) == 6
    assert steps[2]["parameters"]["operation"] == "scaling"
    assert steps[2]["parameters"]["unit"] == "nm"
    assert steps[2]["parameters"]["height_scale_factor"] == pytest.approx(1000)
    # Plain data
    assert json.loads(json.dumps(steps)) == steps
    # The list is a copy
    steps.clear()
    assert len(run(make_topography()).processing_steps) == 3


def assert_same_steps(steps, reference):
    assert [step["name"] for step in steps] == [step["name"] for step in reference]
    for step, ref in zip(steps, reference):
        coeffs = step["parameters"].pop("coefficients", None)
        ref_coeffs = ref["parameters"].pop("coefficients", None)
        assert step == ref
        if ref_coeffs is not None:
            np.testing.assert_allclose(coeffs, ref_coeffs, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "squeeze_after",
    [c for n in range(1, 4) for c in itertools.combinations_with_replacement([-1, 0, 1, 2], n)][:25],
)
def test_squeezing_anywhere_gives_the_same_steps(squeeze_after):
    reference = run(make_topography())
    squeezed = run(make_topography(), squeeze_after)
    assert_same_steps(squeezed.processing_steps, reference.processing_steps)
    np.testing.assert_allclose(squeezed.heights(), reference.heights())


def test_squeezing_twice_does_not_duplicate():
    t = run(make_topography())
    once = t.squeeze()
    twice = once.squeeze().squeeze()
    assert once.processing_steps == t.processing_steps
    assert twice.processing_steps == t.processing_steps
    # A squeezed topography has no pipeline, and its steps are stored
    assert once.pipeline() == [once]


@pytest.mark.parametrize("squeeze", [False, True])
def test_netcdf_round_trip_and_steps_added_afterwards(squeeze):
    t = CHAIN[1](CHAIN[0](make_topography()))
    steps = t.processing_steps
    if squeeze:
        t = t.squeeze()
    stream = io.BytesIO()
    # Writing evaluates the heights: the file has the steps either way
    t.to_netcdf(stream)
    stream.seek(0)
    read = read_topography(stream)
    assert read.processing_steps == steps
    # What the file says about its own history is kept apart
    assert "processing_steps" not in read.info

    later = CHAIN[2](read)
    assert_same_steps(later.processing_steps, run(make_topography()).processing_steps)
    assert_same_steps(later.squeeze().processing_steps, run(make_topography()).processing_steps)


def test_file_without_steps():
    stream = io.BytesIO()
    make_topography().to_netcdf(stream)
    stream.seek(0)
    assert read_topography(stream).processing_steps == []


@pytest.mark.parametrize("squeeze", [False, True])
def test_pickling(squeeze):
    t = CHAIN[1](CHAIN[0](make_topography()))
    if squeeze:
        t = t.squeeze()
    unpickled = pickle.loads(pickle.dumps(t))
    assert unpickled.processing_steps == t.processing_steps
    assert_same_steps(CHAIN[2](unpickled).processing_steps, run(make_topography()).processing_steps)


def test_pickling_keeps_the_parameters_of_the_steps():
    periodic = Topography(np.random.default_rng(1).random((16, 16)), (2.0, 2.0), periodic=True)
    for t in [periodic.translate((1, 2)), periodic.superpose(periodic.scale(2.0)), periodic.window("hann"),
              periodic.fill_undefined_data(1.0)]:
        unpickled = pickle.loads(pickle.dumps(t))
        assert unpickled.processing_steps == t.processing_steps
        np.testing.assert_array_equal(unpickled.heights(), t.heights())


def test_filled_topography_pickled_by_an_earlier_version():
    from SurfaceTopography.Uniform.common import FilledTopography
    parent = make_topography()
    t = parent.fill_undefined_data(0.0)
    # Earlier versions stored the state of the base class only, without the
    # fill value, the processing steps and the call
    legacy = FilledTopography.__new__(FilledTopography)
    legacy.__setstate__(((t.unit, t.info), parent))
    assert legacy.fill_value == -np.inf
    assert legacy.parent_topography is parent
    assert legacy.processing_steps[-1]["parameters"]["method"] == "constant"


def test_detrend_coefficients_are_those_fitted_at_the_time():
    t = make_topography().fill_undefined_data(0.0)
    first = t.detrend("curvature")
    coefficients = list(first.coeffs)
    squeezed = first.squeeze()
    # A second detrend finds (almost) nothing left; it is a second entry
    second = squeezed.detrend("height")
    steps = second.processing_steps
    assert [step["name"] for step in steps] == ["interpolation", "polynomial levelling", "plane fit"]
    np.testing.assert_allclose(steps[1]["parameters"]["coefficients"], coefficients)
    assert steps[2]["parameters"]["order"] == 1
    assert np.abs(steps[2]["parameters"]["coefficients"]).max() < 1e-8 * np.abs(coefficients).max()


def test_changing_the_mode_of_a_live_step_changes_its_entry():
    t = make_topography().fill_undefined_data(0.0).detrend("center")
    step = t.processing_steps[-1]
    assert step["name"] == "offset removal"
    assert step["parameters"]["detrend_mode"] == "center"
    t.detrend_mode = "height"
    step = t.processing_steps[-1]
    assert step["name"] == "plane fit"
    assert step["parameters"]["detrend_mode"] == "height"
    assert len(step["parameters"]["coefficients"]) == 3


def test_line_scans():
    t = UniformLineScan(np.arange(10.0) ** 2, 1.0, unit="um").detrend("height")
    assert [step["name"] for step in t.processing_steps] == ["polynomial levelling"]
    assert t.squeeze().processing_steps == t.processing_steps

    t = NonuniformLineScan(np.arange(10.0), np.arange(10.0) ** 2, unit="um").detrend("center").to_unit("nm")
    assert [step["name"] for step in t.processing_steps] == ["offset removal", "other"]
    assert t.squeeze().processing_steps == t.processing_steps


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() > 1, reason="nonuniform line scans cannot be written in parallel")
def test_nonuniform_line_scan_netcdf_round_trip():
    t = NonuniformLineScan(np.arange(10.0), np.arange(10.0) ** 2, unit="um").detrend("center").to_unit("nm")
    stream = io.BytesIO()
    t.to_netcdf(stream)
    stream.seek(0)
    assert read_topography(stream).processing_steps == t.processing_steps


def test_generic_pipeline_function_and_other_steps():
    t = make_topography().fill_undefined_data(0.0)
    step = t.scale(2.0).processing_steps[-1]
    assert step["parameters"]["height_scale_factor"] == 2.0
    step = t.transpose().processing_steps[-1]
    assert step == {"name": "other", "applied_by": "software", "software": "SurfaceTopography",
                    "parameters": {"operation": "transposition"},
                    "call": {"function": "transpose", "args": [], "kwargs": {}, "replayable": True}}
    step = t.window().processing_steps[-1]
    assert step["name"] == "filter"
    assert step["parameters"]["type"] == "window"
    periodic = Topography(np.random.default_rng(1).random((16, 16)), (2.0, 2.0), periodic=True)
    step = periodic.shortcut(cutoff_wavelength=0.5).processing_steps[-1]
    assert step["name"] == "filter"
    assert step["parameters"]["type"] == "short cut"
    assert step["parameters"]["cutoff_wavelength"] == 0.5
    step = t.scan_line_align().processing_steps[-1]
    assert step["name"] == "line fit"
    assert json.loads(json.dumps(periodic.filter(lambda q: q < 1).processing_steps[-1]))["parameters"]["type"] \
        == "Fourier filter"


def test_pipeline_function_reports_its_name_and_arguments():
    from SurfaceTopography.Pipeline import pipeline_function
    from SurfaceTopography.UniformLineScanAndTopography import DecoratedUniformTopography

    @pipeline_function(DecoratedUniformTopography)
    def multiply_heights(topography, factor, offset=0.0):
        return topography.heights() * factor + offset

    t = multiply_heights(make_topography(), 3, offset=np.float64(1.5))
    assert t.processing_steps[-1]["parameters"] == {
        "operation": "multiply_heights", "args": [3], "kwargs": {"offset": 1.5}}


def test_superposition_names_the_steps_of_the_second_topography():
    a = make_topography().fill_undefined_data(0.0)
    b = make_topography().fill_undefined_data(1.0).detrend("center")
    steps = a.superpose(b).processing_steps
    assert [step["name"] for step in steps] == ["interpolation", "other"]
    assert steps[-1]["parameters"]["operation"] == "superposition"
    assert [step["name"] for step in steps[-1]["parameters"]["processing_steps"]] == [
        "interpolation", "offset removal"]


def replay(topography, steps):
    """Repeat the steps of this package on another topography"""
    for step in steps:
        call = step["call"]
        assert call["replayable"]
        topography = topography.apply(call["function"], *call["args"], **call["kwargs"])
    return topography


def test_steps_hold_the_calls_that_repeat_them():
    def pipeline(t):
        return t.fill_undefined_data(0.0).detrend("curvature").to_unit("nm").scale(2.0, 3.0).transpose() \
            .scan_line_align().window("hann")

    t = pipeline(make_topography())
    steps = t.processing_steps
    assert [step["call"]["function"] for step in steps] == [
        "fill_undefined_data", "detrend", "to_unit", "scale", "transpose", "scan_line_align", "window"]
    assert steps[2]["call"] == {"function": "to_unit", "args": ["nm"], "kwargs": {}, "replayable": True}
    for step in steps:
        assert ProcessingStepModel(**step).model_dump(exclude_none=True) == step

    # The steps survive JSON, and repeat the pipeline on other data
    steps = json.loads(json.dumps(steps))
    rng = np.random.default_rng(11)
    other = Topography(rng.standard_normal((19, 23)), (2.0, 3.0), unit="um")
    np.testing.assert_allclose(replay(other, steps).heights(), pipeline(other).heights())

    # ... also after squeezing, pickling and storing
    assert t.squeeze().processing_steps == t.processing_steps
    assert pickle.loads(pickle.dumps(t)).processing_steps == t.processing_steps
    assert pickle.loads(pickle.dumps(t)).detrend("center").processing_steps[:-1] == t.processing_steps


def test_call_follows_a_changed_detrend_mode():
    t = make_topography().fill_undefined_data(0.0).detrend("center")
    t.detrend_mode = "curvature"
    assert t.processing_steps[-1]["call"] == {
        "function": "detrend", "args": [], "kwargs": {"detrend_mode": "curvature"}, "replayable": True}


def test_calls_that_cannot_be_repeated_say_so():
    periodic = Topography(np.random.default_rng(1).random((16, 16)), (2.0, 2.0), periodic=True)
    call = periodic.filter(lambda q: q < 1).processing_steps[-1]["call"]
    assert call["function"] == "filter"
    assert not call["replayable"]
    call = periodic.translate((1, 2)).processing_steps[-1]["call"]
    assert call == {"function": "translate", "args": [], "kwargs": {"offset": [1, 2]}, "replayable": True}
    # Another topography as argument
    call = periodic.superpose(periodic).processing_steps[-1]["call"]
    assert call["function"] == "superpose"
    assert not call["replayable"]
    # A step that was constructed directly has no call
    from SurfaceTopography.UniformLineScanAndTopography import TransposedUniformTopography
    assert "call" not in TransposedUniformTopography(periodic).processing_steps[-1]


def test_call_follows_changed_parameters():
    periodic = Topography(np.random.default_rng(1).random((16, 16)), (2.0, 2.0), periodic=True)
    t = periodic.translate()
    t.offset = (1, 0)
    assert t.processing_steps[-1]["call"]["kwargs"] == {"offset": [1, 0]}
    np.testing.assert_array_equal(replay(periodic, t.processing_steps).heights(), t.heights())

    t = make_topography().fill_undefined_data(0.0)
    t.fill_value = 1.0
    assert t.processing_steps[-1]["call"]["kwargs"] == {"fill_value": 1.0}
    np.testing.assert_array_equal(replay(make_topography(), t.processing_steps).heights(), t.heights())


@pytest.mark.parametrize("pickled", [False, True])
def test_call_holds_coefficients_that_were_passed_in(pickled):
    flat = Topography(np.full((8, 8), 3.0), (1.0, 1.0))
    t = flat.detrend("center", coeffs=[1.0])
    if pickled:
        t = pickle.loads(pickle.dumps(t))
    call = t.processing_steps[-1]["call"]
    assert call == {"function": "detrend", "args": [], "kwargs": {"detrend_mode": "center", "coeffs": [1.0]},
                    "replayable": True}
    np.testing.assert_array_equal(replay(flat, t.processing_steps).heights(), np.full((8, 8), 2.0))
    # Fitted coefficients are not part of the call, and a new mode fits
    assert "coeffs" not in flat.detrend("center").processing_steps[-1]["call"]["kwargs"]
    t.detrend_mode = "center"
    assert t.processing_steps[-1]["call"]["kwargs"] == {"detrend_mode": "center"}

    line = NonuniformLineScan(np.arange(5.0), np.full(5, 3.0)).detrend("center", coeffs=[1.0])
    assert line.processing_steps[-1]["call"]["kwargs"] == {"detrend_mode": "center", "coeffs": [1.0]}


def test_argument_types():
    t = make_topography().fill_undefined_data(0.0)
    # A window with a parameter is a tuple for scipy and a list in the steps
    windowed = t.window(("kaiser", 14), direction="x")
    steps = json.loads(json.dumps(windowed.processing_steps))
    assert steps[-1]["call"]["args"] == [["kaiser", 14]]
    np.testing.assert_allclose(replay(make_topography(), steps).heights(), windowed.heights())
    # An array is not an argument that a list replaces
    assert not t.scale(np.float64(2.0), np.array([1.0])).processing_steps[-1]["call"]["replayable"]
    assert t.scale(np.float64(2.0)).processing_steps[-1]["call"]["replayable"]


def test_functions_that_return_new_heights_continue_the_list():
    periodic = Topography(np.random.default_rng(1).random((16, 16)), (2.0, 2.0), periodic=True)
    detrended = periodic.detrend("center")
    t = detrended.interpolate_fourier((32, 32))
    steps = t.processing_steps
    assert [step["name"] for step in steps] == ["offset removal", "interpolation"]
    assert steps[:1] == detrended.processing_steps
    assert steps[1]["parameters"] == {"operation": "interpolate_fourier"}
    assert steps[1]["call"] == {"function": "interpolate_fourier", "args": [[32, 32]], "kwargs": {},
                                "replayable": True}
    np.testing.assert_allclose(replay(periodic, steps).heights(), t.heights())
    assert t.scale(2.0).processing_steps[:2] == steps
    # The parent is left as it was
    assert detrended.processing_steps == steps[:1]
    assert periodic.processing_steps == []


def test_call_does_not_follow_the_lists_of_the_caller():
    t = make_topography().fill_undefined_data(0.0)
    factor = [2, 2]
    d = t.downsample(factor)
    window = ["kaiser", 14]
    w = t.window(window, direction="x")
    factor[:] = [4, 4]
    window[1] = 2
    assert d.processing_steps[-1]["call"]["args"] == [[2, 2]]
    np.testing.assert_array_equal(replay(t, d.processing_steps[-1:]).heights(), d.heights())
    assert w.processing_steps[-1]["call"]["args"] == [["kaiser", 14]]
    np.testing.assert_allclose(replay(t, w.processing_steps[-1:]).heights(), w.heights())


def test_call_of_a_pipeline_function_follows_its_live_arguments():
    from SurfaceTopography.HeightContainer import UniformTopographyInterface
    from SurfaceTopography.Pipeline import pipeline_function
    from SurfaceTopography.UniformLineScanAndTopography import DecoratedUniformTopography

    @pipeline_function(DecoratedUniformTopography)
    def add_all(topography, offsets, factor=1.0):
        return topography.heights() + factor * sum(offsets)

    UniformTopographyInterface.register_function("add_all", add_all)
    try:
        t = make_topography().fill_undefined_data(0.0)
        offsets = [1.0, 2.0]
        shifted = t.add_all(offsets, factor=2.0)
        # The function is evaluated when the heights are asked for
        offsets.append(3.0)
        step = shifted.processing_steps[-1]
        assert step["parameters"]["args"] == [[1.0, 2.0, 3.0]]
        assert step["call"] == {"function": "add_all", "args": [[1.0, 2.0, 3.0]], "kwargs": {"factor": 2.0},
                                "replayable": True}
        np.testing.assert_allclose(replay(t, [step]).heights(), shifted.heights())
        np.testing.assert_allclose(shifted.heights(), t.heights() + 12.0)
    finally:
        del UniformTopographyInterface._functions["add_all"]


def test_steps_of_the_reader_come_first_and_can_be_left_out_of_a_replay():
    import os

    from SurfaceTopography import read_topography

    fn = os.path.join(os.path.dirname(__file__), "file_format_examples", "di-1.di")
    t = read_topography(fn)
    nb_reader_steps = len(t.processing_steps)
    # The reader applies the height calibration of the file
    assert [step["call"]["function"] for step in t.processing_steps] == ["scale"]
    detrended = t.detrend("curvature")
    steps = detrended.processing_steps
    assert steps[:nb_reader_steps] == t.processing_steps
    np.testing.assert_allclose(replay(read_topography(fn), steps[nb_reader_steps:]).heights(),
                               detrended.heights())
