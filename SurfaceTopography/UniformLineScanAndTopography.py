#
# Copyright 2019-2022, 2024 Lars Pastewka
#           2019-2021, 2023 Antoine Sanner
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
Topographies on uniform grids: line scans (`UniformLineScan`), topography
maps (`Topography`) and the pipeline steps for unit conversion, scaling,
transposition, translation and superposition.
"""

import numpy as np
from NuMPI import MPI
from NuMPI.Tools import Reduction

from .HeightContainer import (
    AbstractTopography,
    DecoratedTopography,
    UniformTopographyInterface,
)
from .Support.UnitConversion import get_unit_conversion_factor


#: Number of values that `HeightsView.materialize` evaluates at a time
_VIEW_BLOCK_SIZE = 2**16


class HeightsView:
    """
    The heights of a uniform line scan or topography as an array that is
    evaluated only where it is indexed with slices::

        heights = topography.heights_view()
        block = heights[1024:2048]             # rows 1024 to 2047
        window = heights[::2, 512:1024]

    A pipeline keeps the heights of its data and computes those of each step
    from them. `topography.heights()` returns the result as a whole, which
    takes the memory of all heights for every call. Of the steps that are
    computed point by point (rescaling, removing a polynomial trend), this
    object evaluates the window asked for only, so that a consumer that works
    through the heights block by block needs the memory of a block.

    Indexing with slices, one per dimension at most, returns the heights of
    the window: an array, or a masked array where points may be undefined.
    Whether it is masked may differ from window to window; use `np.ma`
    functions on it. Any other index evaluates all heights first.

    This base class wraps an array that exists already.
    """

    def __init__(self, parent):
        """
        Parameters
        ----------
        parent : np.ndarray or HeightsView
            The heights this object is computed from.
        """
        self._parent = parent

    @property
    def shape(self):
        return self._parent.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self._parent.dtype

    def __len__(self):
        return self.shape[0]

    def _evaluate(self, block, key):
        """The heights of the window `key` (a tuple of one slice per
        dimension), given those of the parent, `block`."""
        return block

    def _window(self, key):
        """`key` as a tuple of one slice per dimension; None if it is not
        made of slices only"""
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) > self.ndim or not all(isinstance(k, slice) for k in key):
            return None
        return key + (slice(None),) * (self.ndim - len(key))

    def __getitem__(self, key):
        window = self._window(key)
        if window is None:
            return self.materialize()[key]
        return self._evaluate(self._parent[window], window)

    def materialize(self):
        """
        All heights, evaluated block by block: nothing but the result has
        their size.

        Returns
        -------
        heights : np.ndarray or np.ma.MaskedArray
            Masked if any window is.
        """
        if type(self) is HeightsView:
            parent = self._parent
            return parent.materialize() if isinstance(parent, HeightsView) else parent
        shape = self.shape
        result = np.empty(shape, dtype=self.dtype)
        mask = None
        fill_value = None
        rows = max(1, _VIEW_BLOCK_SIZE // max(1, int(np.prod(shape[1:]))))
        for start in range(0, shape[0], rows):
            block = self[start:start + rows]
            result[start:start + rows] = np.ma.getdata(block)
            if np.ma.isMaskedArray(block):
                fill_value = block.fill_value
                if np.ma.getmask(block) is not np.ma.nomask:
                    if mask is None:
                        mask = np.zeros(shape, dtype=bool)
                    mask[start:start + rows] = np.ma.getmaskarray(block)
        if fill_value is not None:
            result = np.ma.masked_array(result, mask=np.ma.nomask if mask is None else mask)
            result.fill_value = fill_value
        return result

    def __array__(self, dtype=None, copy=None):
        """
        All heights as a plain array, with NaN at undefined points.

        Heights that are stored, have no undefined points and already have
        the type asked for are returned as they are unless `copy` is true.
        Anything else is a new array, which is an error if `copy` is false.
        """
        view = self
        while type(view) is HeightsView and isinstance(view._parent, HeightsView):
            view = view._parent
        heights = self.materialize()
        # Whether `heights` is an array of its own rather than the stored one
        new = type(view) is not HeightsView
        if np.ma.isMaskedArray(heights):
            heights = np.ma.filled(heights.astype(float), np.nan)
            new = True
        result = np.asarray(heights, dtype=dtype)
        if not new and np.may_share_memory(result, heights):
            return result.copy() if copy else result
        if copy is False:
            raise ValueError("These heights are evaluated, have undefined points or are of another type: they "
                             "cannot be turned into an array without a copy.")
        return result


class _ScaledHeights(HeightsView):
    """Heights times a factor"""

    def __init__(self, parent, factor):
        super().__init__(parent)
        self._factor = factor

    @property
    def dtype(self):
        # That of a window, whatever the types of heights and factor are: an
        # empty window is scaled, since masked heights are not promoted as
        # plain ones are
        return (self._factor * self._parent[(slice(0, 0),) * self.ndim]).dtype

    def _evaluate(self, block, key):
        return self._factor * block


class UniformLineScan(AbstractTopography, UniformTopographyInterface):
    """
    Line scan that lives on a uniform one-dimensional grid.
    """

    def __init__(
        self,
        heights,
        physical_sizes,
        periodic=False,
        unit=None,
        info={},
        communicator=MPI.COMM_SELF,
    ):
        """
        Parameters
        ----------
        heights : array_like
            Data containing the height information. Needs to be a
            one-dimensional array. Non-finite values (NaN, inf) are
            converted to masked (undefined) data points.
        physical_sizes : float or tuple of one float
            Physical length :math:`L` of the line scan.
        periodic : bool, optional
            The line scan is periodic. None is interpreted as False.
            (Default: False)
        unit : str, optional
            The length unit. (Default: None)
        info : dict, optional
            The info dictionary containing auxiliary data. (Default: {})
        communicator : mpi4py communicator or NuMPI stub communicator, optional
            The MPI communicator object. Line scans are never domain
            decomposed. (Default: MPI.COMM_SELF)
        """
        if not hasattr(heights, "ndim"):
            heights = np.array(heights)

        if heights.ndim != 1:
            raise ValueError("Heights array must be one-dimensional.")

        super().__init__(unit=unit, info=info, communicator=communicator)

        # Automatically turn this into a masked array if it is not already a
        # masked array and there is data missing
        if not np.ma.is_masked(heights) and np.sum(~np.isfinite(heights)) > 0:
            heights = np.ma.masked_invalid(heights)
        self._heights = np.asanyarray(heights, dtype=float)
        self._size = np.asarray(physical_sizes).item()
        self._periodic = bool(periodic)

    def __getstate__(self):
        state = super().__getstate__(), self._heights, self._size, self._periodic
        return state

    def __setstate__(self, state):
        superstate, self._heights, self._size, self._periodic = state
        super().__setstate__(superstate)

    # Implement abstract methods of AbstractHeightContainer

    @property
    def dim(self):
        return 1

    @property
    def physical_sizes(self):
        if self._size is None:
            return None
        return (self._size,)

    @property
    def is_periodic(self):
        return self._periodic

    # Implement uniform line scan interface

    @property
    def nb_grid_pts(self):
        return (len(self._heights),)

    @property
    def nb_subdomain_grid_pts(self):
        return self.nb_grid_pts

    @property
    def is_domain_decomposed(self):
        return False

    @property
    def pixel_size(self):
        return (self.physical_sizes[0] / self.nb_grid_pts[0],)

    @property
    def area_per_pt(self):
        return self.pixel_size[0]

    @property
    def has_undefined_data(self):
        return np.ma.getmaskarray(self._heights).sum() > 0

    def positions(self, meshgrid=True):
        r"""
        Return grid positions :math:`x_i = i \Delta x`.

        Arguments
        ---------
        meshgrid : bool, optional
            Ignored, for compatibility with two-dimensional topographies.

        Returns
        -------
        x : np.ndarray
            X-positions
        """
        (r,) = self.nb_grid_pts
        (p,) = self.pixel_size
        return np.arange(r) * p

    def heights(self):
        """Return the array of heights (masked array if data is undefined)."""
        return self._heights

    def save(self, fname, compress=True):
        """
        Save the heights as a text file with `np.savetxt`. Warning: This only
        saves the heights; physical size, unit and periodicity are not
        contained in the file.

        Parameters
        ----------
        fname : str
            File name.
        compress : bool, optional
            Append `.gz` to the file name (if not present), which makes
            `np.savetxt` write a gzip-compressed file. (Default: True)
        """
        if compress:
            if not fname.endswith(".gz"):
                fname = fname + ".gz"
        np.savetxt(fname, self.heights())

    def heights_view(self):
        """
        The heights as an array that is evaluated window by window, see
        :class:`HeightsView`. This object owns its heights: nothing is
        computed.
        """
        return HeightsView(self.heights())

    def squeeze(self):
        """Return this object; it already owns its data."""
        return self


class Topography(AbstractTopography, UniformTopographyInterface):
    """
    Topography that lives on a uniform two-dimensional grid, i.e. a
    topography map.
    """

    def __init__(
        self,
        heights,
        physical_sizes,
        periodic=False,
        nb_grid_pts=None,
        subdomain_locations=None,
        nb_subdomain_grid_pts=None,
        unit=None,
        info={},
        decomposition="serial",
        communicator=MPI.COMM_SELF,
    ):
        """
        Parameters
        ----------
        heights : np.ndarray
            Data containing the height information. Needs to be a
            two-dimensional array (lists are not converted); the first
            index is the x-direction. Non-finite values (NaN, inf) are
            converted to masked (undefined) data points.
        physical_sizes : tuple of floats
            Physical size :math:`(L_x, L_y)` of the topography map.
        periodic : bool, optional
            The topography is periodic. None is interpreted as False.
            (Default: False)
        nb_grid_pts : tuple of ints, optional
            Number of grid points for the full topography. This is only
            required if decomposition is set to 'subdomain'.
            (Default: None)
        subdomain_locations : tuple of ints, optional
            Origin (location) of the subdomain handled by the present MPI
            process. Required for parallel runs. (Default: None)
        nb_subdomain_grid_pts : tuple of ints, optional
            Number of grid points within the subdomain handled by the present
            MPI process. This is only required if decomposition is set to
            'domain'. (Default: None)
        unit : str, optional
            The length unit. (Default: None)
        info : dict, optional
            The info dictionary containing auxiliary data. (Default: {})
        decomposition : str, optional
            Specification of the data decomposition of the heights array. If
            set to 'subdomain', the heights array contains only the part of
            the full topography local to the present MPI process. If set to
            'domain', the heights array contains the global array and the
            local subdomain is cut out of it. 'serial' raises an error if
            the communicator has more than one process. For a single process,
            the value is ignored. (Default: 'serial')
        communicator : mpi4py communicator or NuMPI stub communicator, optional
            The MPI communicator object. The default is COMM_SELF such that
            readers that do not set a communicator return serial topographies
            also when used within MPI programs (see issue #166).
            (Default: MPI.COMM_SELF)

        Examples
        --------
        Serial code::

            Topography(heights, physical_sizes, periodic=False, info={})

        Parallel code, providing local data::

            Topography(local_heights, physical_sizes,
                       decomposition='subdomain',
                       nb_grid_pts=nb_grid_pts,
                       subdomain_locations=subdomain_locations,
                       communicator=comm)

        Parallel code, providing the full data::

            Topography(global_heights, physical_sizes,
                       decomposition='domain',
                       subdomain_locations=subdomain_locations,
                       nb_subdomain_grid_pts=nb_subdomain_grid_pts,
                       communicator=comm)
        """
        if not hasattr(heights, "ndim"):
            heights = np.array(heights)
        if heights.ndim != 2:
            raise ValueError("Heights array must be two-dimensional.")

        super().__init__(unit=unit, info=info, communicator=communicator)

        # Automatically turn this into a masked array if there is data missing
        if not np.ma.is_masked(heights) and np.sum(~np.isfinite(heights)) > 0:
            heights = np.ma.masked_invalid(heights)

        if communicator.Get_size() == 1:
            # case 1. : no parallelization
            if nb_grid_pts is not None and tuple(nb_grid_pts) != heights.shape:
                raise ValueError(
                    "This is a serial run but `nb_grid_pts` (= {}) does not "
                    "equal the shape of the `heights` (= {}) array.".format(
                        nb_grid_pts, heights.shape
                    )
                )
            if subdomain_locations is not None and tuple(subdomain_locations) != (0, 0):
                raise ValueError(
                    "This is a serial run but `subdomain_locations` (= {}) "
                    "is not the origin.".format(subdomain_locations)
                )
            if (
                nb_subdomain_grid_pts is not None
                and tuple(nb_subdomain_grid_pts) != heights.shape
            ):
                raise ValueError(
                    "This is a serial run but `nb_subdomain_grid_pts` "
                    "(= {}) does not equal the shape "
                    "of the `heights` (= {}) array.".format(
                        nb_subdomain_grid_pts, heights.shape
                    )
                )
            self._nb_grid_pts = heights.shape
            self._subdomain_locations = (0, 0)
            self._heights = np.asanyarray(heights, dtype=float)
        elif decomposition == "subdomain":
            # Case 2.: parallelized and local data provided
            if nb_grid_pts is None:
                raise ValueError(
                    "This is a parallel run with 'subdomain' decomposition; '"
                    "'please specify `nb_grid_pts` since it cannot be "
                    "inferred."
                )
            if subdomain_locations is None:
                raise ValueError(
                    "This is a parallel run; please specify " "`subdomain_locations`."
                )
            if (
                nb_subdomain_grid_pts is not None
                and tuple(nb_subdomain_grid_pts) != heights.shape
            ):
                raise ValueError(
                    "This is a parallel run with 'subdomain' decomposition "
                    "but `nb_subdomain_grid_pts` (= {}) does not equal the "
                    "shape of the `heights` (= {}) array.".format(
                        nb_subdomain_grid_pts, heights.shape
                    )
                )
            self._nb_grid_pts = nb_grid_pts
            self._subdomain_locations = subdomain_locations
            self._heights = np.asanyarray(heights, dtype=float)
        elif decomposition == "domain":
            # Case 3: parallelized but global data provided
            if nb_grid_pts is not None and tuple(nb_grid_pts) != heights.shape:
                raise ValueError(
                    "This is a parallel run with 'domain' decomposition but "
                    "`nb_grid_pts` (= {}) does not equal the shape of the "
                    "`heights` (= {}) array.".format(nb_grid_pts, heights.shape)
                )
            if subdomain_locations is None:
                raise ValueError(
                    "This is a parallel run; please specify `subdomain_locations`."
                )
            if nb_subdomain_grid_pts is None:
                raise ValueError(
                    "This is a parallel run with 'domain' decomposition; "
                    "please specify `nb_subdomain_grid_pts` since it cannot "
                    "be inferred."
                )
            if any(
                s < 0 or n < 0 or s + n > N
                for s, n, N in zip(subdomain_locations, nb_subdomain_grid_pts, heights.shape)
            ):
                # Slicing would silently return a smaller subdomain
                raise ValueError(
                    "The subdomain at `subdomain_locations` (= {}) with "
                    "`nb_subdomain_grid_pts` (= {}) does not lie within the "
                    "`heights` (= {}) array.".format(
                        subdomain_locations, nb_subdomain_grid_pts, heights.shape
                    )
                )
            self._nb_grid_pts = heights.shape
            self._subdomain_locations = subdomain_locations
            self._heights = np.asanyarray(
                heights[
                    tuple(
                        slice(s, s + n)
                        for s, n in zip(subdomain_locations, nb_subdomain_grid_pts)
                    )
                ],
                dtype=float,
            )
        elif decomposition == "serial":
            raise ValueError("`decomposition` is 'serial' but this is a parallel run.")
        else:
            raise ValueError("`decomposition` can be either 'domain' or 'subdomain'.")

        self._size = physical_sizes
        self._periodic = bool(periodic)

    def __getstate__(self):
        state = (
            super().__getstate__(),
            self._heights,
            self._size,
            self._periodic,
            self._subdomain_locations,
            self._nb_grid_pts,
        )
        return state

    def __setstate__(self, state):
        (
            superstate,
            self._heights,
            self._size,
            self._periodic,
            self._subdomain_locations,
            self._nb_grid_pts,
        ) = state
        super().__setstate__(superstate)

    # Implement abstract methods of AbstractHeightContainer

    @property
    def dim(self):
        return 2

    @property
    def is_periodic(self):
        return self._periodic

    @property
    def physical_sizes(self):
        return self._size

    @property
    def nb_grid_pts(self):
        return self._nb_grid_pts

    @property
    def nb_subdomain_grid_pts(self):
        """Number of grid points stored by the present MPI process."""
        return self._heights.shape

    @property
    def subdomain_locations(self):
        """Grid indices of the first point of the local subdomain."""
        return self._subdomain_locations

    @property
    def subdomain_slices(self):
        """Slices that cut the local subdomain out of the global grid."""
        return tuple(
            slice(s, s + n)
            for s, n in zip(self.subdomain_locations, self.nb_subdomain_grid_pts)
        )

    # Implement topography interface

    @property
    def pixel_size(self):
        return np.asanyarray(self.physical_sizes, dtype=float) / np.asanyarray(
            self.nb_grid_pts
        )

    @property
    def area_per_pt(self):
        return np.prod(self.pixel_size)

    @property
    def has_undefined_data(self):
        return (
            Reduction(self._communicator).sum(np.ma.getmaskarray(self._heights).sum())
            > 0
        )

    def positions(self, meshgrid=True):
        r"""
        Return grid positions :math:`x_i = i \Delta x`,
        :math:`y_j = j \Delta y` of the local subdomain.

        Arguments
        ---------
        meshgrid : bool, optional
            If True, return the position on the same grid as the heights.
            Otherwise, return one-dimensional position arrays. (Default: True)

        Returns
        -------
        x : np.ndarray
            X-positions
        y : np.ndarray
            Y-positions
        """
        # FIXME: Write test for this method
        nx, ny = self.nb_grid_pts
        lnx, lny = self.nb_subdomain_grid_pts
        sx, sy = self.physical_sizes
        x = (self.subdomain_locations[0] + np.arange(lnx)) * sx / nx
        y = (self.subdomain_locations[1] + np.arange(lny)) * sy / ny
        if meshgrid:
            x, y = np.meshgrid(x, y, indexing="ij")
        return x, y

    def heights(self):
        """
        Return the array of heights of the local subdomain (masked array if
        data is undefined).
        """
        return self._heights

    def positions_and_heights(self, **kwargs):
        x, y = self.positions(**kwargs)
        return x, y, self.heights()

    @property
    def communicator(self):
        return self._communicator

    def heights_view(self):
        """
        The heights as an array that is evaluated window by window, see
        :class:`HeightsView`. This object owns its heights: nothing is
        computed.
        """
        return HeightsView(self.heights())

    def squeeze(self):
        """Return this object; it already owns its data."""
        return self


class DecoratedUniformTopography(DecoratedTopography, UniformTopographyInterface):
    """
    Base class of pipeline steps on uniform topographies. Geometry, unit,
    periodicity and positions are passed through from the parent; derived
    classes override `heights` (and, if they change the geometry,
    `nb_grid_pts` and `physical_sizes`).
    """

    @property
    def has_undefined_data(self):
        return self.parent_topography.has_undefined_data

    @property
    def is_domain_decomposed(self):
        # The parent may be a nonuniform line scan (e.g. for `to_uniform`)
        return getattr(self.parent_topography, "is_domain_decomposed", False)

    @property
    def is_periodic(self):
        return self.parent_topography.is_periodic

    @property
    def dim(self):
        return self.parent_topography.dim

    @property
    def pixel_size(self):
        # Derive the pixel size from the physical sizes and number of grid
        # points of the decorated topography itself, not of the parent.
        # Decorators that change the geometry (e.g. transposition or
        # downsampling) override `physical_sizes` and `nb_grid_pts`, and the
        # pixel size must remain consistent with those.
        return tuple(
            s / n for s, n in zip(self.physical_sizes, self.nb_grid_pts)
        )

    @property
    def unit(self):
        if self._unit is None:
            return self.parent_topography.unit
        else:
            return self._unit

    # Note: `info` is merged with the parent topography's dictionary in the
    # `DecoratedTopography` base class

    @property
    def physical_sizes(self):
        return self.parent_topography.physical_sizes

    @property
    def nb_grid_pts(self):
        return self.parent_topography.nb_grid_pts

    @property
    def nb_subdomain_grid_pts(self):
        """needs to be testable to make sure that geometry and halfspace are
        compatible
        """
        return self.parent_topography.nb_subdomain_grid_pts

    @property
    def subdomain_locations(self):
        return self.parent_topography.subdomain_locations

    @property
    def subdomain_slices(self):
        return self.parent_topography.subdomain_slices

    @property
    def area_per_pt(self):
        return np.prod(self.pixel_size)

    def positions(self, **kwargs):
        return self.parent_topography.positions(**kwargs)

    def positions_and_heights(self, **kwargs):
        if self.dim == 1:
            return self.positions(**kwargs), self.heights()
        else:
            return (*self.positions(**kwargs), self.heights())

    def heights_view(self):
        """
        The heights as an array that is evaluated window by window, see
        :class:`HeightsView`. A pipeline step that cannot compute a window of
        its heights on its own (this default) evaluates all of them here.
        """
        return HeightsView(self.heights())

    def squeeze(self):
        """
        Evaluate the pipeline and return a `UniformLineScan` or
        `Topography` that owns the resulting heights. For domain-decomposed
        topographies, the result has the same decomposition and
        communicator.
        """
        if self.is_domain_decomposed:
            squeezed = Topography(
                self.heights(),
                self.physical_sizes,
                periodic=self.is_periodic,
                info=self.info,
                unit=self.unit,
                decomposition="subdomain",
                nb_grid_pts=self.nb_grid_pts,
                subdomain_locations=self.subdomain_locations,
                communicator=self.communicator,
            )
        elif self.dim == 1:
            squeezed = UniformLineScan(
                self.heights(),
                self.physical_sizes,
                periodic=self.is_periodic,
                info=self.info,
                unit=self.unit,
            )
        else:
            squeezed = Topography(
                self.heights(),
                self.physical_sizes,
                periodic=self.is_periodic,
                info=self.info,
                unit=self.unit,
            )
        # The new object owns the heights that the whole pipeline produced
        return squeezed._store_processing_steps(self.processing_steps)


class ScaledUniformTopography(DecoratedUniformTopography):
    """Convert heights and positions to a different length unit."""

    _supports_domain_decomposition = True

    def _processing_step_parameters(self):
        return {
            "operation": "scaling",
            "unit": self.unit,
            "height_scale_factor": self.height_scale_factor,
            "position_scale_factor": self.position_scale_factor,
        }

    def __init__(self, topography, unit=None, info={}):
        """
        This topography wraps a parent topography and rescales x, y and z
        coordinates by the conversion factor from the parent's unit to
        `unit`.

        Arguments
        ---------
        topography : :obj:`UniformTopographyInterface`
            Parent topography
        unit : str
            Target unit.
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """
        super().__init__(topography, unit=unit, info=info)

    @property
    def height_scale_factor(self):
        return get_unit_conversion_factor(self.parent_topography.unit, self.unit)

    @property
    def position_scale_factor(self):
        return get_unit_conversion_factor(self.parent_topography.unit, self.unit)

    @property
    def physical_sizes(self):
        """Compute rescaled physical sizes."""
        return tuple(self.position_scale_factor * s for s in super().physical_sizes)

    def positions(self, **kwargs):
        """Compute the rescaled positions."""
        if self.dim == 1:
            return self.position_scale_factor * super().positions(**kwargs)
        else:
            return tuple(
                self.position_scale_factor * p for p in super().positions(**kwargs)
            )

    def heights(self):
        """Computes the rescaled profile."""
        factor = self.height_scale_factor
        if factor == 1:
            # Nothing to rescale: no copy of the heights
            return self.parent_topography.heights()
        return factor * self.parent_topography.heights()

    def heights_view(self):
        """
        The rescaled heights as an array that is evaluated window by window,
        see :class:`HeightsView`.
        """
        if getattr(type(self), "heights") is not ScaledUniformTopography.heights:
            # A subclass that computes its heights differently
            return super().heights_view()
        heights = self.parent_topography.heights_view()
        factor = self.height_scale_factor
        if factor == 1:
            return heights
        return _ScaledHeights(heights, factor)


class StaticallyScaledUniformTopography(ScaledUniformTopography):
    """Scale heights, positions or both."""

    def __init__(
        self,
        topography,
        height_scale_factor,
        position_scale_factor=1,
        unit=None,
        info={},
    ):
        """
        This topography wraps a parent topography and multiplies heights by
        `height_scale_factor` and lateral positions by
        `position_scale_factor`.

        Arguments
        ---------
        topography : :obj:`UniformTopographyInterface`
            Parent topography
        height_scale_factor : float
            Factor to scale heights with.
        position_scale_factor : float, optional
            Factor to scale lateral positions (`physical_sizes`, etc.) with.
            (Default: 1)
        unit : str, optional
            Target unit. This is simply used to update the metadata, not for
            determining scale factors. (Default: None)
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """
        super().__init__(topography, unit=unit, info=info)
        self._height_scale_factor = height_scale_factor
        self._position_scale_factor = position_scale_factor

    def __getstate__(self):
        """is called and the returned object is pickled as the contents for
        the instance
        """
        state = (
            super().__getstate__(),
            self._height_scale_factor,
            self._position_scale_factor,
        )
        return state

    def __setstate__(self, state):
        """Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self._height_scale_factor, self._position_scale_factor = state
        super().__setstate__(superstate)

    @property
    def height_scale_factor(self):
        return self._height_scale_factor

    @property
    def position_scale_factor(self):
        return self._position_scale_factor


class TransposedUniformTopography(DecoratedUniformTopography):
    """
    Transposed topography: exchanges the x- and y-axes.
    """

    def _processing_step_parameters(self):
        return {"operation": "transposition"}

    def __init__(self, topography, info={}):
        """
        Parameters
        ----------
        topography : :obj:`UniformTopography`
            SurfaceTopography to transpose
        info : dict
            Additional entries for the info dictionary
        """
        super().__init__(topography, info=info)

    @property
    def nb_grid_pts(self):
        """Return number of points"""
        if self.dim == 1:
            return self.parent_topography.nb_grid_pts
        else:
            nx, ny = self.parent_topography.nb_grid_pts
            return ny, nx

    @property
    def physical_sizes(self):
        """Return physical physical_sizes"""
        if self.dim == 1:
            return self.parent_topography.physical_sizes
        else:
            sx, sy = self.parent_topography.physical_sizes
            return sy, sx

    @property
    def nb_subdomain_grid_pts(self):
        if self.dim == 1:
            return self.parent_topography.nb_subdomain_grid_pts
        else:
            nx, ny = self.parent_topography.nb_subdomain_grid_pts
            return ny, nx

    @property
    def subdomain_locations(self):
        if self.dim == 1:
            return self.parent_topography.subdomain_locations
        else:
            ix, iy = self.parent_topography.subdomain_locations
            return iy, ix

    def heights(self):
        """Return the transposed heights."""
        return self.parent_topography.heights().T

    def positions(self, **kwargs):
        if self.dim == 1:
            return self.parent_topography.positions(**kwargs)
        X, Y = self.parent_topography.positions(**kwargs)
        return Y.T, X.T


class TranslatedTopography(DecoratedUniformTopography):
    """
    Periodic topography that is shifted by an integer number of grid
    points (with periodic wrap-around).
    """

    name = "translated_topography"

    def _processing_step_parameters(self):
        return {"operation": "translation", "offset": self._offset}

    def _processing_step_call(self):
        # The offset can be changed after the step was created
        return "translate", (), {"offset": self._offset}

    def __init__(self, topography, offset=(0, 0), info={}):
        """
        Parameters
        ----------
        topography : :obj:`UniformTopographyInterface`
            Periodic topography to translate.
        offset : tuple of ints, optional
            Translation offset in number of grid points. (Default: (0, 0))
        info : dict, optional
            Additional entries for the info dictionary. (Default: {})
        """
        super().__init__(topography, info=info)
        if not isinstance(topography, UniformTopographyInterface):
            raise ValueError(
                f"Should provide an instance of UniformTopographyInterface "
                f"but {type(topography)} provided"
            )
        if not topography.is_periodic:
            raise ValueError("Only periodic topographies can be translated")

        self._offset = offset

    def __getstate__(self):
        return super().__getstate__(), self._offset

    def __setstate__(self, state):
        superstate, self._offset = state
        super().__setstate__(superstate)

    @property
    def offset(self):
        return self._offset

    @offset.setter
    def offset(self, offset):
        # Note: property setters receive exactly one value; a second
        # parameter would be unreachable
        self._offset = offset

    def heights(self):
        """Computes the translated profile."""
        if self.dim == 1:
            # Line scans have a single offset; accept scalars as well as
            # (possibly longer, from the default value) tuples
            offset = self.offset
            offsetx = offset[0] if np.ndim(offset) > 0 else offset
            return np.roll(self.parent_topography.heights(), offsetx, axis=0)
        offsetx, offsety = self.offset
        return np.roll(
            np.roll(self.parent_topography.heights(), offsetx, axis=0), offsety, axis=1
        )


def _check_same_decomposition(topography_a, topography_b):
    """
    Raise `ValueError` unless both topographies hold the same subdomain on
    every process, i.e. their local heights refer to the same grid points.
    """
    decomposed_a = getattr(topography_a, "is_domain_decomposed", False)
    decomposed_b = getattr(topography_b, "is_domain_decomposed", False)
    if not decomposed_a and not decomposed_b:
        return
    if decomposed_a != decomposed_b:
        raise ValueError("Cannot combine a domain-decomposed topography with one that is not decomposed.")
    if topography_a.communicator.Compare(topography_b.communicator) not in (MPI.IDENT, MPI.CONGRUENT):
        raise ValueError("Cannot combine domain-decomposed topographies on different communicators.")
    same_subdomain = (
        tuple(topography_a.subdomain_locations) == tuple(topography_b.subdomain_locations)
        and tuple(topography_a.nb_subdomain_grid_pts) == tuple(topography_b.nb_subdomain_grid_pts)
    )
    # All processes must raise, also if only some subdomains differ
    if not topography_a.communicator.allreduce(same_subdomain, op=MPI.LAND):
        raise ValueError("Cannot combine domain-decomposed topographies with different decompositions.")


class CompoundTopography(DecoratedUniformTopography):
    """
    Sum of the heights of two topographies with identical grids.
    """

    _supports_domain_decomposition = True

    name = "compound_topography"

    def _processing_step_parameters(self):
        # The heights of a second topography are added; its own steps are
        # part of the parameters
        return {
            "operation": "superposition",
            "processing_steps": self.parent_topography_b.processing_steps,
        }

    def __getstate__(self):
        return super().__getstate__(), self.parent_topography_b

    def __setstate__(self, state):
        superstate, self.parent_topography_b = state
        super().__setstate__(superstate)
        self.parent_topography_a = self.parent_topography

    def __init__(self, topography_a, topography_b, info={}):
        """
        Parameters
        ----------
        topography_a : :obj:`UniformTopographyInterface`
            First topography of the compound. Geometry, unit and info are
            taken from this topography.
        topography_b : :obj:`UniformTopographyInterface`
            Second topography of the compound. Must have the same
            dimension and number of grid points and the same physical
            sizes (to a relative tolerance of :math:`10^{-10}`).
        info : dict, optional
            Additional entries for the info dictionary. (Default: {})
        """

        super().__init__(topography_a, info=info)

        def check_combined_val(prop_a, prop_b, propname):
            """
            topographies can have a fixed or dynamic, adaptive nb_grid_pts (or
            other attributes). This function assures that -- if this function
            is called for two topographies with fixed nb_grid_ptss --
            the nb_grid_pts are identical
            Parameters:
            prop_a   -- field of one topography
            prop_b   -- field of other topography
            propname -- field identifier (for error messages only)
            """
            # Note: raise a proper exception; an `assert` would vanish under
            # `python -O` and allow silent superposition of incompatible
            # grids
            if prop_a is not None and prop_b is not None and prop_a != prop_b:
                raise ValueError(
                    "{} incompatible: {} <-> {}".format(propname, prop_a, prop_b)
                )

        check_combined_val(topography_a.dim, topography_b.dim, "dim")
        check_combined_val(
            topography_a.nb_grid_pts, topography_b.nb_grid_pts, "nb_grid_pts"
        )
        # Physical sizes are compared with a relative tolerance, since they
        # typically result from floating-point operations (e.g. unit
        # conversions)
        if not np.allclose(topography_a.physical_sizes, topography_b.physical_sizes, rtol=1e-10, atol=0):
            raise ValueError(
                "physical_sizes incompatible: {} <-> {}".format(
                    topography_a.physical_sizes, topography_b.physical_sizes
                )
            )
        _check_same_decomposition(topography_a, topography_b)
        self.parent_topography_a = topography_a
        self.parent_topography_b = topography_b

    def heights(self):
        """Computes the combined profile"""
        return self.parent_topography_a.heights() + self.parent_topography_b.heights()


# Register analysis functions from this module
UniformTopographyInterface.register_function(
    "mean", lambda this: Reduction(this._communicator).mean(this.heights()), domain_decomposition=True
)
UniformTopographyInterface.register_function(
    "min", lambda this: Reduction(this._communicator).min(this.heights()), domain_decomposition=True
)
UniformTopographyInterface.register_function(
    "max", lambda this: Reduction(this._communicator).max(this.heights()), domain_decomposition=True
)

# Register pipeline functions from this module
UniformTopographyInterface.register_function("to_unit", ScaledUniformTopography)
UniformTopographyInterface.register_function("scale", StaticallyScaledUniformTopography)
UniformTopographyInterface.register_function("transpose", TransposedUniformTopography)
UniformTopographyInterface.register_function("translate", TranslatedTopography)

UniformTopographyInterface.register_function("superpose", CompoundTopography)
