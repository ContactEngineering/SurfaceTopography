#
# Copyright 2020-2022 Lars Pastewka
#           2020-2021 Antoine Sanner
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

import numpy as np
from NuMPI import MPI
from NuMPI.Tools import Reduction
import scipy

from ..FFTTricks import get_window_2D
from ..HeightContainer import UniformTopographyInterface
from ..UniformLineScanAndTopography import DecoratedUniformTopography


class DownsampledUniformTopography(DecoratedUniformTopography):
    r"""
    Downsample topography by picking each n-th point or taking averages over
    rectangular patches.

    With factors :math:`f_x, f_y`, the downsampled topography has
    :math:`\lfloor N_x/f_x \rfloor \times \lfloor N_y/f_y \rfloor` grid
    points with spacing :math:`f_x \Delta x, f_y \Delta y`. Trailing grid
    points that do not fill a complete patch are discarded. Mode 'nth' keeps
    :math:`h_{f_x i, f_y j}`; mode 'average' replaces each
    :math:`f_x \times f_y` patch by its arithmetic mean.
    """

    _processing_step_name = "filter"

    def _processing_step_parameters(self):
        return {"type": "downsampling", "factor": self._factor, "mode": self._mode}

    def __init__(self, topography, factor, mode='nth', info={}):
        """
        Parameters
        ----------
        topography : :obj:`UniformTopographyInterface`
            Parent topography
        factor : int or tuple of ints
            Downsampling factor. If an integer is given, the same factor is
            used for all dimensions.
        mode : str, optional
            Downsampling mode. 'nth' picks each n-th point, 'average' takes
            the average over n x n patches. (Default: 'nth')
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """
        if topography.dim != 2:
            raise ValueError("Downsampling is only supported for 2D topographies.")

        super().__init__(topography, info=info)

        if isinstance(factor, int):
            self._factor = (factor, factor)
        else:
            self._factor = tuple(factor)

        if len(self._factor) != 2:
            raise ValueError("Factor must be an integer or a tuple of two integers.")

        self._mode = mode
        if self._mode not in ['nth', 'average']:
            raise ValueError("Mode must be either 'nth' or 'average'.")

    def __getstate__(self):
        state = super().__getstate__(), self._factor, self._mode
        return state

    def __setstate__(self, state):
        superstate, self._factor, self._mode = state
        super().__setstate__(superstate)

    @property
    def nb_grid_pts(self):
        return tuple(n // f for n, f in zip(self.parent_topography.nb_grid_pts, self._factor))

    @property
    def physical_sizes(self):
        # The downsampled grid has a pixel size of `factor` times the parent
        # pixel size. If the downsampling factor does not divide the number
        # of grid points, trailing points are discarded and the physical size
        # shrinks accordingly. (The pixel size reported by the base class is
        # physical_sizes / nb_grid_pts, which then remains consistent with
        # the actual sample spacing.)
        return tuple(
            n * f * p
            for n, f, p in zip(
                self.nb_grid_pts, self._factor, self.parent_topography.pixel_size
            )
        )

    def heights(self):
        heights = self.parent_topography.heights()
        fx, fy = self._factor
        nx, ny = self.nb_grid_pts
        if self._mode == 'nth':
            return heights[::fx, ::fy][:nx, :ny]
        elif self._mode == 'average':
            # We use reshape and mean to compute the average over patches
            # This is more efficient than manual looping
            return heights[:nx * fx, :ny * fy].reshape(nx, fx, ny, fy).mean(axis=(1, 3))

    def positions(self, meshgrid=True):
        # We need to override positions because the grid has changed
        # The physical size remains the same, but nb_grid_pts has changed.
        # DecoratedUniformTopography.positions calls parent_topography.positions
        # which uses parent's nb_grid_pts.
        nx, ny = self.nb_grid_pts
        sx, sy = self.physical_sizes
        # The new grid points are located at the same positions as the old ones
        # if mode is 'nth'.
        # If mode is 'average', the new grid points are at the centers of the patches.
        # HOWEVER, in SurfaceTopography, uniform topographies usually have grid points
        # starting at 0 and ending at (nb_grid_pts - 1) * pixel_size.
        # Let's follow the convention in Topography.positions:
        # x = (self.subdomain_locations[0] + np.arange(lnx)) * sx / nx
        # Here nx is the new nb_grid_pts.
        x = np.arange(nx) * sx / nx
        y = np.arange(ny) * sy / ny
        if meshgrid:
            x, y = np.meshgrid(x, y, indexing="ij")
        return x, y


class WindowedUniformTopography(DecoratedUniformTopography):
    r"""
    Construct a topography with a window function applied to it.

    The heights are multiplied by a window :math:`w` that is normalized such
    that its mean square over the grid is unity, :math:`\langle w^2\rangle = 1`.
    """

    _supports_domain_decomposition = True

    name = 'windowed_topography'

    _processing_step_name = "filter"

    def _processing_step_parameters(self):
        return {"type": "window", "window": self._window_name, "direction": self._direction}

    def __init__(self, topography, window=None, direction=None, info={}):
        """
        Parameters
        ----------
        topography : :obj:`UniformLineScan` or :obj:`Topography`
            Parent topography.
        window : str, optional
            Window for eliminating edge effect. For 'x' and 'y', see
            scipy.signal.get_window; for 'radial', only 'hann' is supported.
            (Default: no window for periodic Topographies, "hann" window for
            nonperiodic Topographies)
        direction : str, optional
            Direction in which the window is applied. Possible options are
            'x', 'y' and 'radial'. If set to None, it chooses 'x' for line
            scans and 'radial' for topographies. (Default: None)
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """
        super().__init__(topography, info=info)

        # (scipy takes a window with parameters as a tuple; a list is what
        # is left of one in stored processing steps)
        self._window_name = tuple(window) if isinstance(window, list) else window
        self._direction = direction

        self._window_data = None

    def _make_window(self):
        self._window_data = None

        n = self.parent_topography.nb_grid_pts

        try:
            nx, ny = n
        except ValueError:
            nx, = n

        window_name = self._window_name
        if not self.parent_topography.is_periodic and window_name is None:
            window_name = "hann"

        direction = self._direction
        if direction is None:
            direction = 'x' if self.parent_topography.dim == 1 else 'radial'

        # Construct window
        if window_name is not None and window_name != 'None':
            if direction == 'x':
                # Get window from scipy.signal
                win = scipy.signal.get_window(window_name, nx)
                # Normalize window
                win *= np.sqrt(nx / (win ** 2).sum())
            elif direction == 'y':
                if self.parent_topography.dim == 1:
                    raise ValueError("Direction 'y' does not make sense for line scans.")
                # Get window from scipy.signal
                win = scipy.signal.get_window(window_name, ny)
                # Normalize window
                win *= np.sqrt(ny / (win ** 2).sum())
            elif direction == 'radial':
                if self.parent_topography.dim == 1:
                    raise ValueError("Direction 'radial' does not make sense for line scans.")
                # Domain-decomposed topographies construct the window of
                # their subdomain only
                decomposed = self.is_domain_decomposed
                win = get_window_2D(window_name, nx, ny, self.parent_topography.physical_sizes,
                                    subdomain_locations=self.subdomain_locations if decomposed else None,
                                    nb_subdomain_grid_pts=self.nb_subdomain_grid_pts if decomposed else None)
                # Normalize window; the norm is summed over processes only if
                # the grid is distributed (and not if every process holds the
                # full grid). The decision must be the same on all processes.
                norm = (win ** 2).sum()
                communicator = self.communicator
                if communicator.size > 1 and communicator.allreduce(decomposed, op=MPI.LOR):
                    norm = Reduction(communicator).sum(norm)
                win *= np.sqrt(nx * ny / norm)
            else:
                raise ValueError(f"Unknown direction '{self._direction}'.")

            self._window_data = win

    def __getstate__(self):
        """ is called and the returned object is pickled as the contents for
            the instance
        """
        state = super().__getstate__(), \
            self._window_name, self._direction
        return state

    def __setstate__(self, state):
        """ Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self._window_name, self._direction = state
        super().__setstate__(superstate)
        # The window is computed on first use
        self._window_data = None

    @property
    def window_data(self):
        if self._window_data is None:
            self._make_window()
        return self._window_data

    def heights(self):
        """ Computes the windowed topography.
        """
        if self.window_data is None:
            return self.parent_topography.heights()
        else:
            direction = self._direction
            if direction is None:
                direction = 'x' if self.parent_topography.dim == 1 else 'radial'
            # The window is constructed for the global grid; domain-decomposed
            # topographies use the part of their subdomain
            slices = self.subdomain_slices if self.is_domain_decomposed else (slice(None), slice(None))
            if direction == 'x':
                return (self.window_data[slices[0]] * self.parent_topography.heights().T).T
            elif direction == 'y':
                return self.window_data[slices[1]] * self.parent_topography.heights()
            elif direction == 'radial':
                # The radial window is constructed for the subdomain
                return self.window_data * self.parent_topography.heights()
            else:
                raise ValueError(f"Unknown direction '{self._direction}'.")


class FourierFilteredUniformTopography(DecoratedUniformTopography):
    r"""
    Multiply the Fourier transform of a periodic topography with a transfer
    function :math:`F` and transform back,

    .. math::

        h'_{ij} = \mathcal{F}^{-1}\left[ F(\mathbf q)\, \tilde h(\mathbf q) \right]_{ij},

    with wavevectors :math:`q_k = 2\pi k / L` (rad per length unit). The
    transforms are real-to-complex FFTs.

    Note that for an odd number of grid points along the last axis (`y` for
    topographies, `x` for line scans) the returned heights have one grid
    point less along this axis.
    """

    name = 'filtered_topography'

    _processing_step_name = "filter"

    def _processing_step_parameters(self):
        return {
            "type": "Fourier filter",
            "filter_function": self._filter_function,
            "isotropic": self._is_filter_isotropic,
        }

    def __init__(self, topography,
                 filter_function=lambda q: q <= 1,
                 isotropic=True,
                 info={}):
        r"""
        Parameters
        ----------
        topography : :obj:`UniformLineScan` or :obj:`Topography`
            Parent topography. Must be periodic.
        filter_function : callable, optional
            Transfer function. Called as `filter_function(q)` with the
            magnitude of the wavevector for line scans and isotropic filters,
            and as `filter_function(qx, qy)` for anisotropic filters on
            topographies. Must accept numpy arrays and return values that
            broadcast against them. (Default: `lambda q: q <= 1`)
        isotropic : bool, optional
            Whether `filter_function` depends only on :math:`|\mathbf q|`.
            Ignored for line scans. (Default: True)
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})
        """

        if not topography.is_periodic:
            raise ValueError("only implemented for periodic topographies")
        super().__init__(topography, info=info)

        self._filter_function = filter_function
        self._is_filter_isotropic = isotropic
        # TODO: should be deductible from the filter function signature

    def __getstate__(self):
        """ is called and the returned object is pickled as the contents for
            the instance
        """
        state = super().__getstate__(), \
            self._filter_function, self._is_filter_isotropic
        return state

    def __setstate__(self, state):
        """ Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self._filter_function, self._is_filter_isotropic = state
        super().__setstate__(superstate)

    @property
    def is_filter_isotropic(self):
        return self._is_filter_isotropic

    def filter_function(self, *args):
        """
        Evaluate the transfer function.

        Parameters
        ----------
        *args : np.ndarray
            `qx, qy` for anisotropic filters on topographies, otherwise the
            wavevector magnitude `q`.
        """

        if self.dim == 2 and not self.is_filter_isotropic \
                and len(args) != 2:
            raise ValueError("qx, qy expected")
        elif self.dim == 1 and len(args) != 1:
            raise ValueError("q expected")

        return self._filter_function(*args)

    def heights(self):
        if self.dim == 2:
            nx, ny = self.parent_topography.nb_grid_pts
            sx, sy = self.parent_topography.physical_sizes

            qx = np.arange(0, nx, dtype=float).reshape(-1, 1)
            qx = np.where(qx <= nx // 2, qx / sx,  (qx - nx) / sx)
            qx *= 2 * np.pi

            qy = np.arange(0, ny // 2 + 1, dtype=float).reshape(1, -1)
            qy *= 2 * np.pi / sy

            if self.is_filter_isotropic:
                h_qs = np.fft.irfftn(np.fft.rfftn(self.parent_topography.heights()) *
                                     self.filter_function(np.sqrt(qx ** 2 + qy ** 2)), s=(nx, ny))
            else:
                h_qs = np.fft.irfftn(np.fft.rfftn(self.parent_topography.heights()) *
                                     self.filter_function(qx, qy), s=(nx, ny))

            return h_qs
        elif self.dim == 1:
            s, = self.parent_topography.physical_sizes
            n, = self.parent_topography.nb_grid_pts
            q = abs(2 * np.pi * np.fft.rfftfreq(n, s / n))

            h = self.parent_topography.heights()
            h_q = np.fft.rfft(h)
            h_q_filtered = np.fft.irfft(h_q * self.filter_function(q), n=n)

            # Max_imaginary = np.max(np.imag(shifted_pot))
            # assert Max_imaginary < 1e-14 *np.max(np.real(shifted_pot)) ,
            # f"{Max_imaginary}"

            return np.real(h_q_filtered)


class ShortCutTopography(FourierFilteredUniformTopography):
    name = 'shortcut_filtered_topography'

    def _processing_step_parameters(self):
        return {"type": "short cut", "cutoff_wavelength": self._cutoff_wavelength, "kind": self._kind}

    def __init__(self, topography,
                 cutoff_wavevector=None, cutoff_wavelength=None,
                 kind="circular step",
                 info={}):
        r"""Applies a short wavelength cut filter to the topography using fft.

        For `kind=="circular step"` (default), parts of the spectrum with
        :math:`|\mathbf q| > q_c` are set to zero.

        For `kind=="square step"`, parts of the spectrum with
        :math:`|q_x| > q_c` or :math:`|q_y| > q_c` are set to zero.

        Either `cutoff_wavelength` :math:`\lambda_c` or
        `cutoff_wavevector` :math:`q_c = 2 \pi / \lambda_c`
        has to be provided.

        Parameters
        ----------
        topography : :obj:`UniformLineScan` or :obj:`Topography`
            Parent topography. Must be periodic.
        cutoff_wavevector : float, optional
            Highest wavevector that is kept. (Default: None)
        cutoff_wavelength : float, optional
            Shortest wavelength that is kept. (Default: None)
        kind : {"circular step", "square step"}, optional
            Shape of the filter in the :math:`(q_x, q_y)` plane; line scans
            require "circular step". (Default: "circular step")
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})

        Returns
        -------
        Topography with filtered heights

        Examples
        --------
        >>> topography.shortcut(cutoff_wavevector=2 * np.pi / l)
        >>> topography.shortcut(cutoff_wavelength=l) # equivalent

        """
        if not topography.is_periodic:
            raise ValueError("only implemented for periodic topographies")

        if cutoff_wavelength is None:
            if cutoff_wavevector is not None:
                cutoff_wavelength = 2 * np.pi / cutoff_wavevector
            else:
                raise ValueError("cutoff_wavevector "
                                 "or cutoff_wavelength should be provided")
        elif cutoff_wavevector is not None:
            raise ValueError("cutoff_wavevector "
                             "or cutoff_wavelength should be provided")

        self._cutoff_wavelength = cutoff_wavelength
        self._kind = kind

        def circular_step(q):
            return q <= self.cutoff_wavevector

        def square_step(qx, qy):
            return (np.abs(qx) <= self.cutoff_wavevector) * (
                    np.abs(qy) <= self.cutoff_wavevector)

        if self._kind == "circular step":
            super().__init__(topography, info=info,
                             filter_function=circular_step)
        elif self._kind == "square step":
            super().__init__(topography, info=info,
                             filter_function=square_step, isotropic=False)
        else:
            raise ValueError("Invalid kind")

    @property
    def cutoff_wavevector(self):
        return 2 * np.pi / self._cutoff_wavelength

    @property
    def cutoff_wavelength(self):
        return self._cutoff_wavelength

    def __getstate__(self):
        """ is called and the returned object is pickled as the contents for
            the instance
        """
        state = super().__getstate__(), self._filter_function, \
            self._kind, self._cutoff_wavelength
        return state

    def __setstate__(self, state):
        """ Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self._filter_function, self._kind, \
            self._cutoff_wavelength = state
        super().__setstate__(superstate)


class LongCutTopography(FourierFilteredUniformTopography):
    name = 'longcut_filtered_topography'

    def _processing_step_parameters(self):
        return {"type": "long cut", "cutoff_wavelength": self._cutoff_wavelength, "kind": self._kind}

    def __init__(self, topography,
                 cutoff_wavevector=None, cutoff_wavelength=None,
                 kind="circular step",
                 info={}):
        r"""Applies a long wavelength cut filter to the topography using fft.

        For `kind=="circular step"` (default), parts of the spectrum with
        :math:`|\mathbf q| < q_c` are set to zero. This includes the
        :math:`\mathbf q = 0` component, i.e. the mean height.

        For `kind=="square step"`, parts of the spectrum with
        :math:`|q_x| < q_c` or :math:`|q_y| < q_c` are set to zero.

        Either `cutoff_wavelength` :math:`\lambda_c` or
        `cutoff_wavevector` :math:`q_c = 2 \pi / \lambda_c`
        has to be provided.

        Parameters
        ----------
        topography : :obj:`UniformLineScan` or :obj:`Topography`
            Parent topography. Must be periodic.
        cutoff_wavevector : float, optional
            Lowest wavevector that is kept. (Default: None)
        cutoff_wavelength : float, optional
            Longest wavelength that is kept. (Default: None)
        kind : {"circular step", "square step"}, optional
            Shape of the filter in the :math:`(q_x, q_y)` plane; line scans
            require "circular step". (Default: "circular step")
        info : dict, optional
            Updated entries to the info dictionary. (Default: {})

        Returns
        -------
        Topography with filtered heights

        Examples
        --------
        >>> topography.longcut(cutoff_wavevector=2 * np.pi / l)
        >>> topography.longcut(cutoff_wavelength=l) # equivalent

        """
        if not topography.is_periodic:
            raise ValueError("only implemented for periodic topographies")

        if cutoff_wavelength is None:
            if cutoff_wavevector is not None:
                cutoff_wavelength = 2 * np.pi / cutoff_wavevector
            else:
                raise ValueError("cutoff_wavevector "
                                 "or cutoff_wavelength should be provided")
        elif cutoff_wavevector is not None:
            raise ValueError("cutoff_wavevector "
                             "or cutoff_wavelength should be provided")

        self._cutoff_wavelength = cutoff_wavelength
        self._kind = kind

        def circular_step(q):
            return q >= self.cutoff_wavevector

        def square_step(qx, qy):
            return (np.abs(qx) >= self.cutoff_wavevector) * (
                    np.abs(qy) >= self.cutoff_wavevector)

        if self._kind == "circular step":
            super().__init__(topography, info=info,
                             filter_function=circular_step)
        elif self._kind == "square step":
            super().__init__(topography, info=info,
                             filter_function=square_step, isotropic=False)
        else:
            raise ValueError("Invalid kind")

    @property
    def cutoff_wavevector(self):
        return 2 * np.pi / self._cutoff_wavelength

    @property
    def cutoff_wavelength(self):
        return self._cutoff_wavelength

    def __getstate__(self):
        """ is called and the returned object is pickled as the contents for
            the instance
        """
        state = super().__getstate__(), self._filter_function, \
            self._kind, self._cutoff_wavelength
        return state

    def __setstate__(self, state):
        """ Upon unpickling, it is called with the unpickled state
        Keyword Arguments:
        state -- result of __getstate__
        """
        superstate, self._filter_function, self._kind, \
            self._cutoff_wavelength = state
        super().__setstate__(superstate)


UniformTopographyInterface.register_function("window", WindowedUniformTopography)
UniformTopographyInterface.register_function("filter", FourierFilteredUniformTopography)
UniformTopographyInterface.register_function("shortcut", ShortCutTopography)
UniformTopographyInterface.register_function("longcut", LongCutTopography)
UniformTopographyInterface.register_function("downsample", DownsampledUniformTopography)
