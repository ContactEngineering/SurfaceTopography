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

"""Tests of the normalized processing information (`info["processing"]`)"""

import io
import json
import os

import numpy as np
import pytest

import SurfaceTopography.IO.processing as P
from SurfaceTopography import Topography, open_topography
from SurfaceTopography.IO.expr import C
from SurfaceTopography.IO.GWY import GWYReader, _gwy_write_object, parse_gwyddion_log
from SurfaceTopography.Metadata import InfoModel

DATADIR = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "file_format_examples")

INSTRUMENT = P.APPLIED_BY_INSTRUMENT
SOFTWARE = P.APPLIED_BY_SOFTWARE


#
# Vocabulary and helpers
#


def test_step():
    assert P.step(P.PLANE_FIT, INSTRUMENT) == {"name": "plane fit", "applied_by": "instrument"}
    assert P.step(P.FILTER, SOFTWARE, software="Gwyddion", parameters={"type": "gaussian"}) == {
        "name": "filter",
        "applied_by": "software",
        "software": "Gwyddion",
        "parameters": {"type": "gaussian"},
    }
    with pytest.raises(ValueError):
        P.step("frobnication", INSTRUMENT)
    with pytest.raises(ValueError):
        P.step(P.PLANE_FIT, "user")


@pytest.mark.parametrize(
    "applied_by,raw,history",
    [
        ([], False, None),
        ([], True, "raw"),
        ([INSTRUMENT], False, "instrument-processed"),
        # Steps take precedence over the raw flag
        ([INSTRUMENT], True, "instrument-processed"),
        ([SOFTWARE], False, "manually-processed"),
        # Software steps take precedence over instrument steps
        ([INSTRUMENT, SOFTWARE], False, "manually-processed"),
        ([SOFTWARE, INSTRUMENT], True, "manually-processed"),
    ],
)
def test_history_from_steps(applied_by, raw, history):
    steps = [P.step(P.FILTER, a) for a in applied_by]
    assert P.history_from_steps(steps, raw=raw) == history
    assert P.processing(steps, raw=raw) == {"history": history, "steps": steps}


@pytest.mark.parametrize(
    "flags,raw,history,names",
    [
        ({"a": 0, "b": 0}, True, "raw", []),
        ({"a": 1, "b": 0}, True, "instrument-processed", ["filter"]),
        ({"a": 0, "b": 1}, True, "manually-processed", ["plane fit"]),
        ({"a": 1, "b": 1}, True, "manually-processed", ["filter", "plane fit"]),
        ({"a": 0, "b": 0}, False, None, []),
    ],
)
def test_processing_expr(flags, raw, history, names):
    expr = P.processing_expr(
        [
            (C.flags.a != 0, P.step_expr(P.FILTER, INSTRUMENT, parameters={"cutoff": C.cutoff})),
            (C.flags.b != 0, P.step_expr(P.PLANE_FIT, SOFTWARE, software="X")),
        ],
        raw=(C.flags.a == 0) & (C.flags.b == 0) if raw else None,
    )
    result = expr.evaluate({"flags": flags, "cutoff": 2.5})
    assert result["history"] == history
    assert [s["name"] for s in result["steps"]] == names
    if "filter" in names:
        assert result["steps"][0]["parameters"] == {"cutoff": 2.5}
    # The expression serializes, i.e. it can be part of a description
    json.dumps(expr.to_dict())


def test_processing_expr_present():
    expr = P.processing_expr([], present=C.x != None)  # noqa: E711
    assert expr.evaluate({"x": None}) is None
    assert expr.evaluate({"x": 1}) == {"history": None, "steps": ()}


def test_model_keeps_undetermined_history():
    info = InfoModel(processing={"steps": ({"name": "filter", "applied_by": "instrument"},)})
    d = info.model_dump(exclude_none=True)
    assert d == {
        "processing": {"history": None, "steps": [{"name": "filter", "applied_by": "instrument"}]}
    }
    json.dumps(d)
    with pytest.raises(ValueError):
        InfoModel(processing={"history": "cooked", "steps": []})
    with pytest.raises(ValueError):
        InfoModel(processing={"steps": [{"name": "filter", "applied_by": "user"}]})


def test_topography_carries_processing():
    processing = P.processing([P.step(P.PLANE_FIT, INSTRUMENT, parameters={"order": 1})])
    t = Topography(np.zeros((4, 3)), (1.0, 1.0), info={"processing": processing})
    assert t.info["processing"] == processing
    assert t.detrend().info["processing"] == processing


#
# Readers
#

_PLANE_FIT = {"name": "plane fit", "applied_by": "instrument", "parameters": {"order": 1}}
_LINE_FIT = {"name": "line fit", "applied_by": "instrument", "parameters": {"order": 1}}
_RAW = {"history": "raw", "steps": []}
_UNDETERMINED = {"history": None, "steps": []}


def _instrument(*steps):
    return {"history": "instrument-processed", "steps": list(steps)}


def _mitutoyo(cutoff):
    return _instrument(
        {"name": "filter", "applied_by": "instrument", "parameters": {"cutoff": {"value": cutoff, "unit": "mm"}}}
    )


_LEXT = _instrument(
    {"name": "field curvature correction", "applied_by": "instrument"},
    {
        "name": "filter",
        "applied_by": "instrument",
        "parameters": {"type": "optical limitation", "cutoff_value": 2700.0},
    },
    {"name": "correction", "applied_by": "instrument", "parameters": {"operation": "saturation correction"}},
    {"name": "correction", "applied_by": "instrument", "parameters": {"operation": "dark correction"}},
)


@pytest.mark.parametrize(
    "filename,expected",
    [
        # Asylum: per image layer
        ("ibw-1.ibw", [_instrument(_LINE_FIT), _RAW, _RAW, _instrument(_PLANE_FIT)]),
        ("spot_1-1000nm.ibw", [_RAW] * 8),
        ("10x10-one_channel_without_name.ibw", [None]),
        # Zygo MetroPro: discontinuity filter
        (
            "metropro-1.dat",
            [
                _instrument(
                    {
                        "name": "filter",
                        "applied_by": "instrument",
                        "parameters": {"type": "discontinuity", "strength_percent": 60.0},
                    }
                )
            ],
        ),
        # FRT: all automatic filters off
        ("frt-1.frt", [_RAW]),
        ("frt-2.frt", [_RAW]),
        ("lext-1.lext", [_LEXT]),
        ("lext-2.lext", [_LEXT]),
        # Bruker Vision64
        ("opdx-1.opdx", [_UNDETERMINED]),
        (
            "opdx-3.opdx",
            [
                _instrument(
                    {
                        "name": "filter",
                        "applied_by": "instrument",
                        "parameters": {"type": "low-pass", "kernel": "gaussian"},
                    }
                )
            ],
        ),
        ("plux-1.plux", [_UNDETERMINED]),
        ("mitutoyo_mock.xlsx", [_mitutoyo(0.08)]),
        ("mitutoyo_2_mock.xlsx", [_mitutoyo(2.5)]),
        # WSxM
        (
            "stp-1.stp",
            [
                {
                    "history": "manually-processed",
                    "steps": [
                        {
                            "name": "flattening",
                            "applied_by": "software",
                            "software": "WSxM",
                            "parameters": {"operation": "Flatten Plus"},
                        }
                    ],
                }
            ],
        ),
        ("top-1.top", [None]),
        # Gwyddion: the logs only record the import of the data
        ("gwy-1.gwy", [_UNDETERMINED]),
        ("gwy-2.gwy", [_UNDETERMINED]),
        # Formats without (mapped) processing information
        ("di-1.di", [None] * 4),
        ("example_ps.tiff", [None]),
        ("sur-1.sur", [None]),
        ("vk4-1.vk4", [None]),
        ("datx-1.datx", [None]),
        ("mnt-1.mnt", [None]),
        ("x3p-1.x3p", [None]),
        ("x3p-3.x3p", [None]),
        ("opd-1.opd", [None]),
    ],
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_reader_processing(filename, expected):
    reader = open_topography(os.path.join(DATADIR, filename))
    assert [c.info.get("processing") for c in reader.channels] == expected
    # Information is JSON-serializable
    json.dumps([c.info.get("processing") for c in reader.channels])
    # The topography carries the information of its channel
    index = reader.default_channel.index
    t = reader.topography(channel_index=index)
    assert t.info.get("processing") == expected[index]


#
# Gwyddion log
#


_GWYDDION_LOG = [
    'file::opdfile(filename="/data/a (1).opd")@2023-06-21 10:51:36.694526Z',
    'proc::level(mode="run")@2023-06-21 10:52:00.000000Z',
    'proc::align_rows(direction=0, masking=2, max_degree=1, method=0, trim_fraction=0.05)@2023-06-21 10:52:01Z',
    "builtin::undo()@2023-06-21 10:52:02Z",
    "tool::GwyToolLevel3(radius=3, instant_apply=True)@2023-06-21 10:52:03Z",
    'proc::fft_filter_1d(direction=0, interpolation=2, suppress="null")@2023-06-21 10:52:04Z',
    "proc::scars_remove(threshold_high=0.666, min_len=16)@2023-06-21 10:52:05Z",
]


def _gwyddion_steps():
    def s(name, **parameters):
        return {"name": name, "applied_by": "software", "software": "Gwyddion", "parameters": parameters}

    return [
        s("plane fit", operation="level", order=1, mode="run"),
        s(
            "line fit",
            operation="align_rows",
            direction=0,
            masking=2,
            max_degree=1,
            method=0,
            trim_fraction=0.05,
        ),
        s("plane fit", operation="GwyToolLevel3", order=1, method="three points", radius=3, instant_apply=True),
        s("filter", operation="fft_filter_1d", type="FFT", direction=0, interpolation=2, suppress="null"),
        s("other", operation="scars_remove", threshold_high=0.666, min_len=16),
    ]


def test_parse_gwyddion_log():
    assert parse_gwyddion_log(_GWYDDION_LOG) == _gwyddion_steps()
    # Imports are not processing
    assert parse_gwyddion_log(_GWYDDION_LOG[:1]) == []
    assert parse_gwyddion_log(["garbage", ""]) == []


def test_gwy_file_with_log():
    nx, ny = 3, 2
    data_field = {
        "xres": ("i", nx),
        "yres": ("i", ny),
        "xreal": ("d", 3e-6),
        "yreal": ("d", 2e-6),
        "si_unit_xy": ("o", ("GwySIUnit", {"unitstr": ("s", "m")})),
        "si_unit_z": ("o", ("GwySIUnit", {"unitstr": ("s", "m")})),
        "data": ("D", np.arange(nx * ny, dtype=float) * 1e-9),
    }
    container = {
        "/0/data/title": ("s", "Height"),
        "/0/data": ("o", ("GwyDataField", data_field)),
        "/0/data/log": ("o", ("GwyStringList", {"strings": ("S", _GWYDDION_LOG)})),
    }
    f = io.BytesIO()
    f.write(b"GWYP")
    _gwy_write_object(f, "GwyContainer", container)
    f.seek(0)
    reader = GWYReader(f)
    expected = {"history": "manually-processed", "steps": _gwyddion_steps()}
    assert reader.channels[0].info["processing"] == expected
    t = reader.topography()
    assert t.info["processing"] == expected
    json.dumps(t.info["processing"])
