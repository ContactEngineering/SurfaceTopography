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
Normalized processing information of a data channel.

Readers report what a file says about the processing of its data in
``info["processing"]``::

    {
        "history": "raw" | "instrument-processed" | "manually-processed" | None,
        "steps": [
            {"name": "plane fit", "applied_by": "instrument",
             "software": "Gwyddion",          # optional
             "parameters": {"order": 1}},     # optional, JSON-serializable
            ...
        ],
    }

``steps`` lists the operations the file records as applied to the stored
data, in order where the file gives one. ``history`` classifies the data:

- ``"manually-processed"`` if any step was applied in analysis software
  after the measurement (takes precedence),
- ``"instrument-processed"`` if steps were applied only by the instrument or
  its acquisition software (this includes filters),
- ``"raw"`` only if the file positively shows that nothing was applied, i.e.
  all processing flags the reader knows for the format are present and off,
- ``None`` if the file does not allow a decision.

The ``processing`` key is present if and only if the file contains at least
one field the reader interprets as processing information; readers of formats
without such fields, or files that lack them, omit it.

This module defines the controlled vocabulary of step names, helpers that
build the dictionary in native readers, and helpers that build the equivalent
expressions for declarative readers.
"""

from .expr import Cond, DictExpr, Tup, ensure_expr

# Classification of the data in the file
HISTORY_RAW = "raw"
HISTORY_INSTRUMENT = "instrument-processed"
HISTORY_MANUAL = "manually-processed"
HISTORIES = (HISTORY_RAW, HISTORY_INSTRUMENT, HISTORY_MANUAL)

# Who applied a step: the instrument (including its acquisition software)
# or analysis software after the measurement
APPLIED_BY_INSTRUMENT = "instrument"
APPLIED_BY_SOFTWARE = "software"
APPLIED_BY = (APPLIED_BY_INSTRUMENT, APPLIED_BY_SOFTWARE)

# Controlled vocabulary of step names. Details (orders, filter types,
# cutoffs) go into the step's `parameters`.
PLANE_FIT = "plane fit"  # subtraction of a fitted plane (parameter `order`)
LINE_FIT = "line fit"  # line-by-line polynomial subtraction (parameter `order`)
POLYNOMIAL_LEVELLING = "polynomial levelling"  # 2D polynomial background
OFFSET_REMOVAL = "offset removal"  # subtraction of a constant
TILT_REMOVAL = "tilt removal"  # removal of tilt by a method other than a plane fit
FLATTENING = "flattening"  # vendor "flatten" whose exact method is unknown
FORM_REMOVAL = "form removal"  # removal of a nominal form (sphere, cylinder, ...)
FILTER = "filter"  # any filter; `type`, `cutoff` etc. in parameters
INTERPOLATION = "interpolation"  # filling of undefined points
REFERENCE_SUBTRACTION = "reference subtraction"  # subtraction of a reference surface
FIELD_CURVATURE_CORRECTION = "field curvature correction"
SINUSOID_SUBTRACTION = "sinusoid subtraction"
CORRECTION = "correction"  # other instrument correction; `operation` names it
OTHER = "other"  # the file only names the operation; `operation` names it

STEP_NAMES = (
    PLANE_FIT,
    LINE_FIT,
    POLYNOMIAL_LEVELLING,
    OFFSET_REMOVAL,
    TILT_REMOVAL,
    FLATTENING,
    FORM_REMOVAL,
    FILTER,
    INTERPOLATION,
    REFERENCE_SUBTRACTION,
    FIELD_CURVATURE_CORRECTION,
    SINUSOID_SUBTRACTION,
    CORRECTION,
    OTHER,
)


def _check_step(name, applied_by):
    if name not in STEP_NAMES:
        raise ValueError(f"Unknown processing step name '{name}'.")
    if applied_by not in APPLIED_BY:
        raise ValueError(f"`applied_by` must be one of {APPLIED_BY}.")


def step(name, applied_by, software=None, parameters=None):
    """
    Build a processing step.

    Parameters
    ----------
    name : str
        One of :data:`STEP_NAMES`.
    applied_by : str
        ``"instrument"`` or ``"software"``.
    software : str, optional
        Name of the software that applied the step.
    parameters : dict, optional
        JSON-serializable details of the step.

    Returns
    -------
    step : dict
    """
    _check_step(name, applied_by)
    s = {"name": name, "applied_by": applied_by}
    if software is not None:
        s["software"] = software
    if parameters:
        s["parameters"] = parameters
    return s


def history_from_steps(steps, raw=False):
    """
    Classify data from its processing steps.

    Parameters
    ----------
    steps : list of dict
        Processing steps.
    raw : bool, optional
        True if the file positively shows that no processing was applied.
        Only used if there are no steps. (Default: False)

    Returns
    -------
    history : str or None
    """
    applied_by = {s["applied_by"] for s in steps}
    if APPLIED_BY_SOFTWARE in applied_by:
        return HISTORY_MANUAL
    elif APPLIED_BY_INSTRUMENT in applied_by:
        return HISTORY_INSTRUMENT
    elif raw:
        return HISTORY_RAW
    return None


def processing(steps=(), raw=False):
    """
    Build the ``processing`` entry of a channel's ``info`` dictionary.

    Parameters
    ----------
    steps : list of dict, optional
        Processing steps, built with :func:`step`.
    raw : bool, optional
        True if the file positively shows that no processing was applied.
        (Default: False)

    Returns
    -------
    processing : dict
    """
    steps = list(steps)
    return {"history": history_from_steps(steps, raw=raw), "steps": steps}


#
# Expression builders for declarative readers
#


def step_expr(name, applied_by, software=None, parameters=None):
    """
    Expression counterpart of :func:`step`. `parameters` is a dictionary
    whose values may be expressions, or an expression that evaluates to a
    dictionary.
    """
    _check_step(name, applied_by)
    items = {"name": name, "applied_by": applied_by}
    if software is not None:
        items["software"] = software
    if isinstance(parameters, dict):
        if parameters:
            items["parameters"] = DictExpr(parameters)
    elif parameters is not None:
        items["parameters"] = parameters
    return DictExpr(items)


def processing_expr(steps, raw=None, present=None):
    """
    Expression counterpart of :func:`processing`.

    Parameters
    ----------
    steps : list of (condition, step expression)
        Candidate steps; a step is reported where its condition is true.
        The `applied_by` of each step must be a literal (as produced by
        :func:`step_expr`).
    raw : expression, optional
        Condition under which the file positively shows that no processing
        was applied. (Default: never)
    present : expression, optional
        Condition under which the file carries processing information at
        all; the expression evaluates to None (and the entry is omitted)
        otherwise. (Default: always)

    Returns
    -------
    expr : Expr
    """
    def any_of(conditions):
        result = None
        for condition in conditions:
            condition = ensure_expr(condition)
            result = condition if result is None else (result | condition)
        return result

    by = {APPLIED_BY_INSTRUMENT: [], APPLIED_BY_SOFTWARE: []}
    list_expr = None
    for condition, s in steps:
        by[s._items["applied_by"].evaluate({})].append(condition)
        # Sequences concatenate with `+`; a step contributes a one-element
        # or an empty sequence
        item = Cond(condition, Tup(s), Tup())
        list_expr = item if list_expr is None else list_expr + item
    if list_expr is None:
        list_expr = Tup()

    history = Cond(raw, HISTORY_RAW, None) if raw is not None else ensure_expr(None)
    for applied_by, label in [
        (APPLIED_BY_INSTRUMENT, HISTORY_INSTRUMENT),
        (APPLIED_BY_SOFTWARE, HISTORY_MANUAL),
    ]:
        condition = any_of(by[applied_by])
        if condition is not None:
            history = Cond(condition, label, history)

    expr = DictExpr({"history": history, "steps": list_expr})
    if present is not None:
        expr = Cond(present, expr, None)
    return expr
