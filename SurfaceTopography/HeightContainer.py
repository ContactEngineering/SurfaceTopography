#
# Copyright 2019-2022, 2024 Lars Pastewka
#           2019-2020 Antoine Sanner
#           2019 Michael Röttger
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
Base classes for topographies (height containers) and the registry of
analysis and pipeline functions.
"""

import abc
import copy
from functools import update_wrapper, wraps

import numpy as np
from NuMPI import MPI
from NuMPI.Tools import Reduction

from .Metadata import InfoModel, ProcessingStepModel
from .Support import doi
from .Support.Deprecation import deprecated as deprecation_warning


def _serial_only(name, function):
    """
    Wrap an analysis function such that it raises `NotImplementedError` for
    domain-decomposed (MPI-parallel) topographies.
    """

    @wraps(function)
    def serial_only_function(topography, *args, **kwargs):
        if getattr(topography, "is_domain_decomposed", False):
            raise NotImplementedError(
                f"`{name}` does not support domain-decomposed (MPI-parallel) topographies."
            )
        return function(topography, *args, **kwargs)

    return serial_only_function


class AbstractTopography(object):
    """
    Base class for all classes storing height information.

    The member dictionary `_functions` contains the analysis and pipeline
    functions that can be executed on this specific class. They are called
    as methods of the topography object, see `__getattr__`.

    The dictionary itself is owned by the interface,
    `UniformTopographyInterface` and `NonuniformLineScanInterface`. This is
    because the functions are determined by the type of topography that is
    represented, not by the pipeline hierarchy. For example, converters that
    convert uniform to nonuniform and vice versa need to have the respective
    interface of the format they are converting to.
    """

    class Error(Exception):
        # pylint: disable=missing-docstring
        pass

    def __init__(self, unit=None, info={}, communicator=MPI.COMM_WORLD):
        self._unit = unit
        # We use a pydantic model to have validation of the info parameters
        self._info = InfoModel(**info)
        self._communicator = communicator
        # Processing steps applied to the heights that this object stores
        # (see `processing_steps`)
        self._processing_steps = []

    def _function_registry(self):
        """
        Return the dictionary of registered analysis and pipeline functions
        for this object. Functions registered on any class in the MRO are
        visible; functions registered on a subclass are confined to that
        subclass (e.g. functions registered on `Topography` do not appear
        on line scans). An instance-level `_functions` attribute overrides
        the class registry (used by converter classes that redirect
        dispatch).
        """
        try:
            return self.__dict__['_functions']
        except KeyError:
            functions = {}
            for klass in reversed(type(self).__mro__):
                functions.update(klass.__dict__.get('_functions', {}))
            return functions

    def apply(self, name, *args, **kwargs):
        """
        Execute the registered analysis or pipeline function `name` on this
        topography. `topography.apply('detrend', ...)` is equivalent to
        `topography.detrend(...)`.
        """
        return self._record_call(name, args, kwargs, self._function_registry()[name](self, *args, **kwargs))

    def _record_call(self, name, args, kwargs, result):
        """Note on a new pipeline step `result` the call that created it,
        for `processing_steps`"""
        # The record must not follow lists that the caller changes later
        args = _copy_containers(tuple(args))
        kwargs = _copy_containers({key: value for key, value in kwargs.items() if key != "dois"})
        if isinstance(result, DecoratedTopography):
            if result.parent_topography is self and "_pipeline_call" not in result.__dict__:
                result._pipeline_call = name, args, kwargs
        elif isinstance(result, AbstractTopography) and not result.__dict__.get("_processing_steps") \
                and not self._has_in_pipeline(result):
            # The function returned a topography with heights of its own
            # (e.g. `interpolate_fourier`), which knows nothing of this one:
            # it continues the list, like the result of `squeeze`
            steps = self.processing_steps
            step_name = _PROCESSING_STEP_NAMES.get(name, "other")
            if step_name is not None:
                steps = steps + [{
                    "name": step_name,
                    "applied_by": "software",
                    "software": "SurfaceTopography",
                    "parameters": {"operation": name},
                    "call": _call_entry(name, args, kwargs),
                }]
            result._store_processing_steps(steps)
        return result

    def _has_in_pipeline(self, topography):
        """Whether `topography` is this object or one of its parents"""
        t = self
        while t is not None:
            if t is topography:
                return True
            t = t.__dict__.get("parent_topography")
        return False

    def __getattr__(self, name):
        functions = self._function_registry()
        if name in functions:

            def func(*args, **kwargs):
                return self._record_call(name, args, kwargs, functions[name](self, *args, **kwargs))

            update_wrapper(func, functions[name])
            return func
        else:
            raise AttributeError(
                "Unkown attribute '{}' and no analysis or pipeline function of this name registered (class {}). "
                "Available functions: {}".format(
                    name, self.__class__.__name__, ", ".join(functions.keys())
                )
            )

    def __dir__(self):
        return sorted(super().__dir__() + [*self._function_registry()])

    def __getstate__(self):
        """
        Upon pickling, it is called and the returned object is pickled as the
        contents for the instance.
        """
        return self._unit, self._info.model_dump(exclude_none=True), self._stored_processing_steps(), \
            self.__dict__.get("_pipeline_call")

    def __setstate__(self, state):
        """
        Upon unpickling, it is called with the unpickled state.
        The argument `state` is the result of `__getstate__`.
        """
        # (States pickled before version 1.33 have no processing steps)
        self._unit, info, *steps = state
        self._info = InfoModel(**info)
        self._communicator = MPI.COMM_WORLD
        self._processing_steps = steps[0] if steps else []
        if len(steps) > 1 and steps[1] is not None:
            self._pipeline_call = steps[1]

    def _stored_processing_steps(self):
        return copy.deepcopy(self.__dict__.get("_processing_steps", []))

    def _store_processing_steps(self, steps):
        """
        Record that the heights this object stores are the result of
        `steps`. Used by `squeeze` and by readers of files that carry the
        steps; returns this object.
        """
        self._processing_steps = [
            ProcessingStepModel(**step).model_dump(exclude_none=True) for step in steps
        ]
        return self

    @property
    def processing_steps(self) -> list:
        """
        The processing steps that this package applied to the heights since
        they were read from a file or passed in, in the order they were
        applied. Each step is a dictionary with the entries of
        :class:`SurfaceTopography.Metadata.ProcessingStepModel`: `name` (from
        the vocabulary in `SurfaceTopography.IO.processing`), `applied_by`
        (`"software"`), `software` (`"SurfaceTopography"`) and `parameters`.

        The list is computed from the pipeline: it holds the steps stored
        with the heights, followed by one entry for every pipeline step up
        to this object. `squeeze()` stores the list with the new heights,
        and `to_netcdf` writes it to the file, so that it is the same
        whether or not, and wherever, a pipeline was squeezed.

        What the instrument or its software did before, as far as the file
        says, is in `info["processing"]` and is not repeated here.
        """
        return self._stored_processing_steps()

    @property
    @abc.abstractmethod
    def is_periodic(self):
        """Return whether the topography is periodically repeated at the
        boundaries."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def dim(self):
        """Returns 1 for line scans and 2 for topography maps."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def physical_sizes(
        self,
    ):
        """Return the physical sizes of the topography."""
        raise NotImplementedError

    @property
    def unit(self):
        """Return the length unit of the topography."""
        return self._unit

    @property
    def info(self) -> dict:
        """
        Return the info dictionary. The info dictionary contains auxiliary data
        found in the topography data file but not directly used by
        SurfaceTopography. It is validated against
        :class:`SurfaceTopography.Metadata.InfoModel`; entries that are
        `None` are omitted.
        """
        return self._info.model_dump(exclude_none=True)

    @property
    def communicator(self):
        """Return the MPI communicator object."""
        return self._communicator

    def pipeline(self):
        """
        Return the list of topography objects that make up the processing
        pipeline, starting with the object that owns the data and ending
        with this object.
        """
        return [self]


def _plain(value):
    """`value` as plain Python data that JSON can store: arrays become
    lists, numpy scalars numbers, and anything else its name or `repr`"""
    if isinstance(value, dict):
        return {str(key): _plain(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(entry) for entry in value]
    if isinstance(value, np.ndarray):
        if value.size > 64:
            # Not a parameter to spell out
            return f"array of shape {value.shape}"
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # JSON has no infinity or NaN
        return value if np.isfinite(value) else repr(value)
    if isinstance(value, AbstractTopography):
        # (The default `repr` has the address of the object)
        return f"<{type(value).__name__}>"
    if callable(value):
        return getattr(value, "__name__", repr(value))
    return repr(value)


#: Names in `processing_steps` of registered functions that return a
#: topography with heights of its own; `None` if the function does not
#: change the heights. Functions that are not listed are "other".
_PROCESSING_STEP_NAMES = {
    "interpolate_fourier": "interpolation",
    "domain_decompose": None,
}


def _copy_containers(value):
    """Copy of the lists, tuples and dictionaries of `value`, down to the
    values they hold, which are not copied"""
    if isinstance(value, dict):
        return {key: _copy_containers(entry) for key, entry in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_copy_containers(entry) for entry in value)
    return value


def _is_plain(value):
    """Whether `_plain` keeps `value` such that the function it was passed
    to accepts it again. Tuples come back as lists. Arrays do not count:
    a list has none of their attributes."""
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_plain(entry) for key, entry in value.items())
    if isinstance(value, (list, tuple)):
        return all(_is_plain(entry) for entry in value)
    if isinstance(value, np.generic):
        return _is_plain(value.item())
    if isinstance(value, float):
        return bool(np.isfinite(value))
    return value is None or isinstance(value, (bool, int, str))


def _call_entry(function, args, kwargs):
    """The entry `call` of a processing step"""
    return {
        "function": function,
        "args": _plain(list(args)),
        "kwargs": _plain(dict(kwargs)),
        # False if an argument is not plain data (a function, another
        # topography, an array): the entry then only describes the argument
        "replayable": _is_plain(list(args)) and _is_plain(dict(kwargs)),
    }


class DecoratedTopography(AbstractTopography):
    """
    Base class of topographies with parent. Having a parent means that the
    data is owned by the parent, but the present class performs
    transformations on that data. This is a simple realization of a
    processing pipeline. Note that child topographies don't store their
    own physical_sizes etc. but pass this information through to the parent.

    Pipeline steps whose result on each subdomain depends only on the
    parent's data on that subdomain (e.g. scaling) set
    `_supports_domain_decomposition` to True. All others raise
    `NotImplementedError` for domain-decomposed (MPI-parallel) parents.
    """

    _supports_domain_decomposition = False

    def __init__(self, topography, unit=None, info={}):
        """
        Arguments
        ---------
        topography : SurfaceTopography
            The parent topography.
        """
        super().__init__(unit=unit, info=info)
        assert isinstance(topography, AbstractTopography)
        if getattr(topography, "is_domain_decomposed", False) and not self._supports_domain_decomposition:
            raise NotImplementedError(
                f"{type(self).__name__} does not support domain-decomposed (MPI-parallel) topographies."
            )
        self.parent_topography = topography
        self._communicator = self.parent_topography.communicator

    def __getstate__(self):
        """is called and the returned object is pickled as the contents for
        the instance
        """
        state = super().__getstate__(), self.parent_topography
        return state

    def __setstate__(self, state):
        """Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self.parent_topography = state
        super().__setstate__(superstate)

    #: Name of this pipeline step in `processing_steps`, from the vocabulary
    #: of `SurfaceTopography.IO.processing`
    _processing_step_name = "other"

    def _processing_step_parameters(self) -> dict:
        """
        Parameters of this pipeline step for `processing_steps`. The default
        names the operation after the class; derived classes report what
        they do to the heights.
        """
        return {"operation": type(self).__name__}

    def _processing_step_call(self):
        """
        The call that repeats this pipeline step on another topography, as
        the name of the pipeline function, its positional and its keyword
        arguments; `None` if unknown. The default is the call that created
        the step. Derived classes whose parameters can change afterwards
        report the current ones.
        """
        return self.__dict__.get("_pipeline_call")

    def _processing_step(self):
        """The entry of this pipeline step in `processing_steps`"""
        step = {
            "name": self._processing_step_name,
            "applied_by": "software",
            "software": "SurfaceTopography",
            "parameters": _plain(self._processing_step_parameters()),
        }
        call = self._processing_step_call()
        if call is not None:
            step["call"] = _call_entry(*call)
        return step

    @property
    def processing_steps(self) -> list:
        # Computed on access: a step whose parameters change (e.g.
        # `detrend_mode`) reports the current ones
        return self.parent_topography.processing_steps + [self._processing_step()]

    @property
    def info(self) -> dict:
        """
        Return the info dictionary of the parent topography, updated with
        the entries of this decorator.
        """
        info = self.parent_topography.info
        info.update(self._info.model_dump(exclude_none=True))
        return info

    @property
    def nb_subdomain_grid_pts(self):
        return self.parent_topography.nb_subdomain_grid_pts

    def pipeline(self):
        """
        Return the list of topography objects that make up the processing
        pipeline, starting with the object that owns the data and ending
        with this object.
        """
        return self.parent_topography.pipeline() + [self]


class TopographyInterface(object):
    """
    Registry of analysis and pipeline functions shared by all topographies
    of one kind (uniform or nonuniform).
    """

    @classmethod
    def register_function(cls, name, function, deprecated=False, domain_decomposition=False):  # noqa: N805
        """
        Register `function` under `name` for this class and its subclasses.
        The function is afterwards callable as a method
        `topography.name(*args, **kwargs)` and receives the topography as
        first argument. Pipeline functions are classes derived from
        `DecoratedTopography` whose constructor takes the parent topography
        as first argument.

        Parameters
        ----------
        name : str
            Name of the method.
        function : callable
            Analysis function or pipeline class.
        deprecated : bool, optional
            Emit a `DeprecationWarning` whenever the function is called.
            (Default: False)
        domain_decomposition : bool, optional
            The function supports domain-decomposed (MPI-parallel)
            topographies. Otherwise, calling it on such a topography raises
            `NotImplementedError`. Ignored for pipeline classes, which
            declare support with `_supports_domain_decomposition`.
            (Default: False)
        """
        # Pipeline classes check support for domain decomposition themselves
        is_pipeline_class = isinstance(function, type)
        if deprecated:
            function = deprecation_warning()(function)
        if not getattr(function, '__has_doi__', False):
            # We want the `dois` argument for all pipeline functions. If no
            # doi has been specified, we simply wrap it in an empty decorator.
            # (Note: the doi decorator marks its wrappers with `__has_doi__`;
            # checking the function name would be defeated by
            # functools.wraps.)
            function = doi()(function)
        if not domain_decomposition and not is_pipeline_class:
            function = _serial_only(name, function)
        if '_functions' not in cls.__dict__:
            # Copy on write: registering a function on a subclass (e.g. a
            # 2D-only analysis on `Topography`) must not leak into the
            # shared registry of the base class, where it would become
            # visible on line scans as well.
            cls._functions = {}
        cls._functions[name] = function

    @classmethod
    def _all_functions(cls):  # noqa: N805
        """
        Return the merged registry of analysis and pipeline functions
        registered on this class and its bases.
        """
        functions = {}
        for klass in reversed(cls.__mro__):
            functions.update(klass.__dict__.get('_functions', {}))
        return functions


class UniformTopographyInterface(TopographyInterface, metaclass=abc.ABCMeta):
    """
    Interface of topographies on a uniform grid: line scans
    (`UniformLineScan`) and topography maps (`Topography`).
    """

    _functions = {}

    @property
    def is_uniform(self):
        return True

    @property
    def is_reentrant(self):
        return False  # Uniform datasets cannot be reentrant

    @property
    def is_domain_decomposed(self):
        """True if this MPI process holds only part of the grid."""
        return self.nb_grid_pts != self.nb_subdomain_grid_pts

    @property
    def communicator(self):
        # default value is COMM_SELF because sometimes NON-MPI readers that
        # do not set the communicator value are used in MPI Programs.
        # See discussion in issue #166
        return MPI.COMM_SELF

    @property
    @abc.abstractmethod
    def nb_grid_pts(self):
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def nb_subdomain_grid_pts(self):
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def pixel_size(self):
        return NotImplementedError

    @property
    @abc.abstractmethod
    def area_per_pt(self):
        return NotImplementedError

    @property
    @abc.abstractmethod
    def has_undefined_data(self):
        return NotImplementedError

    @abc.abstractmethod
    def positions(self):
        """
        Returns array containing the lateral positions.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def heights(self):
        """
        Returns array containing the topography data.
        """
        return NotImplementedError

    def positions_and_heights(self, **kwargs):
        """
        Returns array containing the lateral positions and the topography
        data.
        """
        p = self.positions(**kwargs)
        h = self.heights()
        try:
            x, y = p
            return x, y, h
        except ValueError:
            return p, h

    def __eq__(self, other):
        if not isinstance(other, UniformTopographyInterface):
            return NotImplemented
        if self.nb_grid_pts != other.nb_grid_pts:
            return False
        return Reduction(self._communicator).all(
            self.unit == other.unit
            and self.info == other.info
            and self.is_periodic == other.is_periodic
            and np.allclose(self.positions(), other.positions())
            and np.allclose(self.heights(), other.heights())
        )

    # Height containers compare by value but are mutable in principle;
    # identity-based hashing nevertheless allows them to be used in sets
    # and as dictionary keys. (Defining `__eq__` without `__hash__` would
    # make them unhashable.)
    __hash__ = object.__hash__

    def __getitem__(self, i):
        return self.heights()[i]


class NonuniformLineScanInterface(TopographyInterface, metaclass=abc.ABCMeta):
    """
    Interface of line scans with arbitrary, nonuniform positions. Heights
    between data points are obtained by linear interpolation.
    """

    _functions = {}

    @property
    def is_uniform(self):
        return False

    @property
    def is_reentrant(self):
        """
        True if the positions are not strictly increasing, i.e. the profile
        has overhangs and is not a single-valued function :math:`h(x)`.
        """
        positions = self.positions()
        if len(positions) < 2:
            # A line scan with less than two points cannot be reentrant
            return False
        return np.min(np.diff(positions)) <= 0

    @property
    @abc.abstractmethod
    def nb_grid_pts(self):
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def x_range(self):
        """Return the first and last position, :math:`(x_0, x_{N-1})`."""
        raise NotImplementedError

    @abc.abstractmethod
    def positions(self):
        """
        Returns array containing the lateral positions.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def heights(self):
        """
        Returns array containing the topography data.
        """
        raise NotImplementedError

    def positions_and_heights(self, **kwargs):
        """
        Returns array containing the lateral positions and the topography
        data.
        """
        return self.positions(**kwargs), self.heights()

    @property
    def is_MPI(self):
        return False

    @property
    def has_undefined_data(self):
        return False

    def __eq__(self, other):
        if not isinstance(other, NonuniformLineScanInterface):
            return NotImplemented
        if self.nb_grid_pts != other.nb_grid_pts:
            return False
        return Reduction(self._communicator).all(
            self.unit == other.unit
            and self.info == other.info
            and self.is_periodic == other.is_periodic
            and np.allclose(self.positions_and_heights(), other.positions_and_heights())
        )

    # See note on `UniformTopographyInterface.__hash__`
    __hash__ = object.__hash__

    def __getitem__(self, i):
        return self.positions()[i], self.heights()[i]
