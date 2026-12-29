#
# Copyright 2018-2022 Lars Pastewka
#           2019-2021 Antoine Sanner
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
Bin for small common helper function and classes for uniform
topographies.
"""

import numpy as np

from ..FFTTricks import make_fft
from ..HeightContainer import UniformTopographyInterface
from ..Support.UnitConversion import suggest_length_unit
from ..UniformLineScanAndTopography import DecoratedUniformTopography


def check_profile_decomposition(topography, analysis="Profile analyses"):
    """
    Raise `NotImplementedError` unless every process holds complete profiles
    along x, i.e. a domain-decomposed topography is decomposed along y only.
    The check is collective: if any process holds incomplete profiles, all
    processes raise (rather than some of them waiting in a subsequent
    collective operation).
    """
    if topography.dim != 2:
        return
    complete_profiles = not topography.is_domain_decomposed or (
        topography.subdomain_locations[0] == 0
        and topography.nb_subdomain_grid_pts[0] == topography.nb_grid_pts[0])
    communicator = topography.communicator
    if communicator.size > 1:
        from NuMPI import MPI
        complete_profiles = communicator.allreduce(complete_profiles, op=MPI.LAND)
    if not complete_profiles:
        raise NotImplementedError(f"{analysis} of domain-decomposed topographies require a "
                                  "decomposition along y.")


def sum_over_profiles(topography, values):
    """
    Sum of `values` (with the profiles along x in the last axis) over all
    profiles of the topography, including those of other processes for
    domain-decomposed topographies, which must be decomposed along y only.
    Arrays of line scans are returned unchanged.
    """
    if topography.dim == 1:
        return values
    check_profile_decomposition(topography)
    if topography.is_domain_decomposed:
        from NuMPI import MPI
        return topography.communicator.allreduce(np.sum(values, axis=-1), op=MPI.SUM)
    return np.sum(values, axis=-1)


def mean_over_profiles(topography, values):
    """
    Mean of `values` (with the profiles along x in the last axis) over all
    profiles; see `sum_over_profiles`.
    """
    if topography.dim == 1:
        return values
    return sum_over_profiles(topography, values) / topography.nb_grid_pts[1]


def bandwidth(self):
    """
    Computes lower and upper bound of bandwidth, i.e. of the wavelengths or
    length scales occurring on a topography. The lower end of the bandwidth is
    given by the pixel size, the upper end by the physical dimension. For
    topographies with an aspect ratio that is not unity, this function returns
    the mean value of the two Cartesian directions.

    Returns
    -------
    lower_bound : float
        Lower bound of the bandwidth.
    upper_bound : float
        Upper bound of the bandwidth.
    """
    lower_bound = np.mean(self.pixel_size)
    upper_bound = np.mean(self.physical_sizes)

    return lower_bound, upper_bound


def domain_decompose(
    self, subdomain_locations, nb_subdomain_grid_pts, communicator=None
):
    """
    Turn a topography that is defined over the whole domain into one that is
    decomposed for each individual MPI process.

    Parameters
    ----------
    self : :obj:`Topography`
        Two-dimensional topography that holds the heights of the whole
        domain on every process.
    subdomain_locations : tuple of ints
        Origin (location) of the subdomain handled by the present MPI
        process.
    nb_subdomain_grid_pts : tuple of ints
        Number of grid points within the subdomain handled by the present
        MPI process.
    communicator : mpi4py communicator or NuMPI stub communicator, optional
        Communicator object. Use communicator from topography object if not
        present. (Default: None)

    Returns
    -------
    decomposed_topography : :obj:`Topography`
        Topography that holds only the data of the subdomain of the present
        MPI process.
    """
    if communicator is None and self.communicator is None:
        raise RuntimeError("Please provide an MPI communicator.")
    return self.__class__(
        self.heights(),
        self.physical_sizes,
        periodic=self.is_periodic,
        decomposition="domain",
        subdomain_locations=subdomain_locations,
        nb_subdomain_grid_pts=nb_subdomain_grid_pts,
        communicator=self.communicator if communicator is None else communicator,
        unit=self.unit,
        info=self.info,
    )


def plot_2d(topography, subplot_location=111, axes_in_grid_points=False):
    """
    Plot an image of the topography using matplotlib.

    Parameters
    ----------
    topography : :obj:`SurfaceTopography`
        Height information
    subplot_location : int, optional
        Matplotlib subplot location. (Default: 111)
    axes_in_grid_points : bool, optional
        If True, label axes by grid point indices instead of physical
        positions. (Default: False)
    """
    # We import here because we don't want a global dependence on matplotlib
    import matplotlib.pyplot as plt

    nx, ny = topography.nb_grid_pts

    if axes_in_grid_points:
        # Label axes by grid point indices
        try:
            topography_m = topography.to_unit("m")
            sx_m, sy_m = topography_m.physical_sizes
            unit = suggest_length_unit("linear", 0, max(sx_m, sy_m))
            topography = topography.to_unit(unit)
        except TypeError:
            unit = "a.u."

        ax = plt.subplot(subplot_location, aspect=ny / nx)
        mesh = ax.imshow(topography[...].T, extent=(0, nx, ny, 0))
        plt.colorbar(mesh, ax=ax, label=f"Height ({unit})")
        ax.set_xlabel("Grid point $i$")
        ax.set_ylabel("Grid point $j$")
    else:
        # Label axes by physical position
        try:
            sx, sy = topography.to_unit("m").physical_sizes
            unit = suggest_length_unit("linear", 0, max(sx, sy))
            topography = topography.to_unit(unit)
            (
                sx,
                sy,
            ) = topography.physical_sizes
        except TypeError:
            sx, sy = topography.nb_grid_pts
            unit = "a.u."

        ax = plt.subplot(subplot_location, aspect=1)
        mesh = ax.imshow(topography[...].T, extent=(0, sx, sy, 0))
        plt.colorbar(mesh, ax=ax, label=f"Height ({unit})")
        ax.set_xlabel(f"Position $x$ ({unit})")
        ax.set_ylabel(f"Position $y$ ({unit})")
    return ax


def plot(topography, subplot_location=111, axes_in_grid_points=False):
    """
    Plot topography.

    Parameters
    ----------
    topography : :obj:`SurfaceTopography`
        Height information
    subplot_location : int, optional
        Matplotlib subplot location. (Default: 111)
    axes_in_grid_points : bool, optional
        If True, label axes by grid point indices instead of physical
        positions. (Default: False)
    """
    if topography.dim == 2:
        return plot_2d(
            topography,
            subplot_location=subplot_location,
            axes_in_grid_points=axes_in_grid_points,
        )
    else:
        return topography.to_nonuniform().plot(
            axes_in_grid_points=axes_in_grid_points
        )


class FilledTopography(DecoratedUniformTopography):
    _supports_domain_decomposition = True

    _processing_step_name = "interpolation"

    def _processing_step_parameters(self):
        return {"method": "constant", "fill_value": self.fill_value}

    def _processing_step_call(self):
        # The fill value can be changed after the step was created
        return "fill_undefined_data", (), {"fill_value": self.fill_value}

    def __init__(self, topography, fill_value=-np.inf, info={}):
        """
        masked (undefined) data is replaced with `fill_value`.

        Parameters
        ----------
        topography: Topography or UniformLineScan instance
        fill_value: float or array of floats
            masked value in topography will be replaced
        """
        super().__init__(topography, info=info)
        self.fill_value = fill_value

    def __getstate__(self):
        return super().__getstate__(), self.fill_value

    def __setstate__(self, state):
        if isinstance(state[1], UniformTopographyInterface):
            # Pickled before version 1.33: the state is that of the base
            # class and the fill value was not stored
            superstate, self.fill_value = state, -np.inf
        else:
            superstate, self.fill_value = state
        super().__setstate__(superstate)

    def heights(self):
        return np.ma.filled(
            self.parent_topography.heights(), fill_value=self.fill_value
        )

    @property
    def has_undefined_data(self):
        return False


# Register analysis functions from this module
UniformTopographyInterface.register_function("make_fft", make_fft, domain_decomposition=True)
UniformTopographyInterface.register_function("bandwidth", bandwidth, domain_decomposition=True)
UniformTopographyInterface.register_function("domain_decompose", domain_decompose, domain_decomposition=True)
UniformTopographyInterface.register_function("plot", plot)
UniformTopographyInterface.register_function("fill_undefined_data", FilledTopography)
