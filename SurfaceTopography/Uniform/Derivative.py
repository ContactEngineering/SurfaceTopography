#
# Copyright 2018-2021 Lars Pastewka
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

"""Compute derivatives of uniform line scans and topographies"""

import itertools
import math

import numpy as np

from ..Exceptions import UndefinedDataError
from ..HeightContainer import UniformTopographyInterface
from ..Support import toiter


class FourierDerivative:
    """
    Fourier derivative operator.

    Computes the derivative in Fourier space by multiplication with
    i * 2π * f, where f is the frequency component (in cycles per scaled grid
    spacing) in the specified direction. This is the spectrally exact
    derivative of the Fourier interpolation of periodic data.
    """

    def __init__(self, dim, direction, shift=None):
        """
        Initialize a Fourier derivative operator.

        Parameters
        ----------
        dim : int
            Dimension of the field.
        direction : int
            Direction of the derivative (0 for x, 1 for y, etc.).
        shift : array_like, optional
            Shift vector (in units of the scaled grid spacing) at which the
        derivative is evaluated. Default is no shift.
        """
        self.dim = dim
        self.direction = direction
        self.shift = np.zeros(dim) if shift is None else np.asarray(shift)

    def fourier(self, phase):
        """
        Return the Fourier multiplier for the derivative.

        Parameters
        ----------
        phase : array_like
            Phase array (frequency * scale_factor).

        Returns
        -------
        multiplier : complex array
            The Fourier multiplier i * 2π * phase[direction] * exp(i * 2π * shift · phase).
        """
        result = 1j * 2 * np.pi * phase[self.direction]
        if np.any(self.shift != 0):
            shift_dot_phase = sum(
                self.shift[i] * phase[i] for i in range(self.dim)
            )
            result = result * np.exp(1j * 2 * np.pi * shift_dot_phase)
        return result


class DiscreteDerivative:
    """
    Finite-differences derivative operator defined by a stencil.

    The stencil coefficient ``stencil[k]`` multiplies the value at the grid
    point displaced by ``lbounds + k`` from the point where the derivative is
    computed. The coefficients do not include the grid spacing; `derivative`
    divides the result by the (scaled) grid spacing to the power of the
    derivative order.
    """

    def __init__(self, lbounds, stencil):
        """
        Initialize a discrete derivative operator.

        Parameters
        ----------
        lbounds : array_like
            Lower bounds of the stencil (offset).
        stencil : array_like
            The stencil array (coefficients).
        """
        self._lbounds = np.array(lbounds, dtype=int)
        self._stencil = np.array(stencil, dtype=float)
        if self._lbounds.ndim != 1 or self._stencil.ndim != len(self._lbounds):
            raise ValueError(
                "Stencil of shape {} does not match lower bounds {}.".format(
                    self._stencil.shape, self._lbounds
                )
            )
        # Operators are shared module-level objects; protect them from
        # modification through the properties below
        self._lbounds.flags.writeable = False
        self._stencil.flags.writeable = False

    @property
    def lbounds(self):
        """Return the lower bounds (offset) of the stencil."""
        return self._lbounds

    @property
    def stencil(self):
        """Return the stencil (coefficients) array."""
        return self._stencil

    @property
    def shape(self):
        """Return the shape of the stencil."""
        return self._stencil.shape

    def fourier(self, phase):
        """
        Return the Fourier multiplier for the discrete derivative.

        Parameters
        ----------
        phase : array_like
            Phase array (frequency * scale_factor) of shape (dim, ...).

        Returns
        -------
        multiplier : complex array
            The Fourier multiplier
            sum_k stencil[k] * exp(i * 2π * (lbounds + k) · phase),
            of shape phase.shape[1:].
        """
        phase = np.asarray(phase)
        if len(phase) != len(self._lbounds):
            raise ValueError(
                "Phase has {} components, but the stencil is {}-dimensional.".format(
                    len(phase), len(self._lbounds)
                )
            )
        result = np.zeros(phase.shape[1:], dtype=complex)
        for k, coefficient in np.ndenumerate(self._stencil):
            if coefficient != 0:
                displacement = self._lbounds + np.array(k)
                result += coefficient * np.exp(
                    2j * np.pi * np.tensordot(displacement, phase, axes=1)
                )
        return result


def _operator_direction(op):
    """
    Return the Cartesian axis an axis-aligned derivative operator acts
    along, or None if the direction cannot be determined (e.g. for mixed
    stencils).
    """
    direction = getattr(op, 'direction', None)
    if direction is not None:
        return direction
    try:
        stencil = np.asarray(op.stencil)
    except AttributeError:
        return None
    # An axis-aligned operator has nonzero coefficients that vary along a
    # single axis only. (The stencil array itself may be zero-padded, so
    # its shape is not a reliable indicator.)
    nonzero = np.nonzero(stencil)
    axes = [axis for axis, indices in enumerate(nonzero) if len(set(indices)) > 1]
    if len(axes) == 1:
        return axes[0]
    return None


#
# Stencils for first, second and third derivatives. The truncation order is
# given with respect to the grid point at which the derivative is reported;
# the upwind stencils are second order accurate at the center of the stencil,
# which is displaced by half a grid spacing.
#

# First order upwind differences: h(x + dx) - h(x)
first_1d = DiscreteDerivative([0], [-1, 1])

# Second order central differences of the first derivative
first_central_1d = DiscreteDerivative([-1], [-1 / 2, 0, 1 / 2])

# second order central differences of the second derivative
second_1d = DiscreteDerivative([-1], [1, -2, 1])

# first order upwind differences of the third derivative (stencil points
# x - dx, ..., x + 2 dx)
third_1d = DiscreteDerivative([-1], [-1, 3, -3, 1])

# second order central differences of the third derivative
third_central_1d = DiscreteDerivative([-2], [-1 / 2, 1, 0, -1, 1 / 2])

# First order upwind differences
first_2d_x = DiscreteDerivative([0, 0], [[-1, 0], [1, 0]])
first_2d_y = DiscreteDerivative([0, 0], [[-1, 1], [0, 0]])
first_2d = (first_2d_x, first_2d_y)

# Second order central differences of the first derivative
first_central_2d_x = DiscreteDerivative([-1, 0], [[-1 / 2], [0], [1 / 2]])
first_central_2d_y = DiscreteDerivative([0, -1], [[-1 / 2, 0, 1 / 2]])
first_central_2d = (first_central_2d_x, first_central_2d_y)

# second order central differences of the second derivative
second_2d_x = DiscreteDerivative([-1, -1], [[0, 1, 0], [0, -2, 0], [0, 1, 0]])
second_2d_y = DiscreteDerivative([-1, -1], [[0, 0, 0], [1, -2, 1], [0, 0, 0]])
second_2d = (second_2d_x, second_2d_y)

# first order upwind differences of the third derivative
third_2d_x = DiscreteDerivative([-1, -1], [[-1], [3], [-3], [1]])
third_2d_y = DiscreteDerivative([-1, -1], [[-1, 3, -3, 1]])

third_2d = (third_2d_x, third_2d_y)


def _get_default_derivative_operator(n, dim):
    """
    Return a default set of (finite-differences) derivative operators:
    first-order upwind differences for n = 1, second-order central
    differences for n = 2 and first-order upwind differences for n = 3.

    Parameters
    ----------
    n : int
        Order of derivative.
    dim : int
        Dimension of the underlying field. (For dim > 1, this returns a
        representation of the nabla-operator.)
    """
    if dim == 1:
        if n == 1:
            return first_1d
        elif n == 2:
            return second_1d
        elif n == 3:
            return third_1d
        else:
            raise ValueError(
                "Don't know how to compute derivative of order " "{}.".format(n)
            )
    elif dim == 2:
        if n == 1:
            return first_2d
        elif n == 2:
            return second_2d
        elif n == 3:
            return third_2d
        else:
            raise ValueError(
                "Don't know how to compute derivative of order " "{}.".format(n)
            )
    else:
        raise ValueError(
            "Don't know how to compute the derivative of a "
            "topography of dimension {}.".format(dim)
        )


def _nonperiodic_slices(scale_factor, op):
    """
    Slices (one per dimension) of the points at which the scaled stencil of
    `op` stays inside the data; see `trim_nonperiodic`.
    """
    if not isinstance(op, DiscreteDerivative):
        raise ValueError("Can only trim edges for discrete derivatives.")

    lbounds = np.array(op.lbounds)
    rbounds = lbounds + np.array(op.shape)

    # Loop over dimension and add slicing information to `trimmed_slice`
    trimmed_slice = []
    for left, right, s in zip(lbounds, rbounds, scale_factor):
        # This is the leftmost distance in the stencil from the point where the derivative is computed
        # This value is always positive (or zero), i.e. it truncates the start of the array
        left = np.ceil(-s * min(left, 0))
        # This is the rightmost distance in the stencil from the point where the derivative is computed
        # This value is always negative (or zero), i.e. it truncates the end of the array
        right = np.floor(-s * max(0, right - 1))
        # If right is zero, we set it to None to indicate that nothing is truncated from the end of the array
        if right == 0:
            right = None
        trimmed_slice += [slice(int(left), None if right is None else int(right))]

    return tuple(trimmed_slice)


def trim_nonperiodic(arr, scale_factor, op):
    """
    Trim the outer edges of an array that contains derivatives computed under
    the assumption of periodicity. (These values at the outer edge will simply
    be wrong.)

    Parameters
    ----------
    arr : np.ndarray
        Array to be trimmed.
    scale_factor : np.ndarray
        Factor that scales the stencil in each Cartesian direction.
    op : DiscreteDerivative
        Derivative operator that contains information about the size of the
        stencil.
    """
    return arr[_nonperiodic_slices(scale_factor, op)]


def _linear_interpolation_weights(shift):
    """
    Grid offsets and weights that yield the linearly interpolated heights at
    a fixed displacement `shift` (in pixels, one entry per dimension) from
    every grid point. The triangulation is that of `interpolate_linear`.

    Each weight is returned as a tuple of summands rather than as their sum.
    A weight close to one is one minus a small distance; the weights of a
    stencil can cancel this one, and the distance is lost if it has been
    rounded away before. The caller sums all summands of a grid offset with
    `math.fsum`. The distances to both edges of the cell are computed from
    the displacement independently for the same reason.
    """
    base = np.floor(shift).astype(int)
    # Distances to the lower and to the upper edge of the cell
    lower, upper = shift - base, (base + 1) - shift
    if len(shift) == 1:
        (i,), (fx,), (gx,) = base, lower, upper
        if fx > 0.5:
            return [((i,), (gx,)), ((i + 1,), (1, -gx))]
        return [((i,), (1, -fx)), ((i + 1,), (fx,))]
    (i, j), (fx, fy), (gx, gy) = base, lower, upper
    if fx + fy > 1:
        return [((i + 1, j + 1), (1, -gx, -gy)), ((i, j + 1), (gx,)), ((i + 1, j), (gy,))]
    return [((i, j), (1, -fx, -fy)), ((i + 1, j), (fx,)), ((i, j + 1), (fy,))]


def _periodic_ranges(start, stop, nb_grid_pts):
    """
    Split the indices `start` to `stop`, wrapped periodically into the grid,
    into contiguous pieces. Yields slices into the range and into the grid.
    """
    position = start
    while position < stop:
        i = position % nb_grid_pts
        length = min(stop - position, nb_grid_pts - i)
        yield slice(position - start, position - start + length), slice(i, i + length)
        position += length


def _apply_stencil(heights, terms, region, reference=None, undefined=None, nb_block_pts=2 ** 17):
    """
    Weighted sum of periodically shifted copies of the heights.

    The sum is computed block by block (in all dimensions), so that the
    result is the only array of the size of the heights that is allocated.

    Parameters
    ----------
    heights : np.ndarray
        Heights on the full grid.
    terms : dict
        Weight of the height at each grid offset (a tuple of int).
    region : tuple of slice
        Grid points at which the sum is evaluated.
    reference : tuple of int, optional
        Grid offset of a height that is subtracted from all heights before
        they are summed. For weights that add up to zero, this yields the same
        sum without the rounding error of the absolute heights, and exactly
        zero for constant heights. (Default: None)
    undefined : np.ndarray of bool, optional
        Grid points whose height is undefined. The sum is NaN wherever one of
        these heights enters. (Default: None)
    nb_block_pts : int, optional
        Approximate number of grid points in a block. (Default: 2**17)

    Returns
    -------
    result : np.ndarray
        Array of the shape of `region`.
    """
    ranges = [range(n)[r] for n, r in zip(heights.shape, region)]
    result = np.zeros([len(r) for r in ranges])
    if result.size == 0:
        return result
    # Shape of the blocks: as many points of the last dimension as fit, then
    # of the one before
    block_shape = []
    nb_remaining_pts = nb_block_pts
    for n in reversed(result.shape):
        block_shape.insert(0, max(1, min(n, nb_remaining_pts)))
        nb_remaining_pts //= block_shape[0]
    scratch = np.empty(block_shape)
    reference_heights = None if reference is None else np.empty(block_shape)
    undefined_sum = None if undefined is None else np.empty(block_shape, dtype=bool)
    for corner in itertools.product(*(range(0, n, b) for n, b in zip(result.shape, block_shape))):
        block = result[tuple(slice(c, c + b) for c, b in zip(corner, block_shape))]
        # Grid indices of the points in this block
        bounds = [(r.start + c, r.start + c + n) for r, c, n in zip(ranges, corner, block.shape)]

        def shifted(offset):
            """Slices into the block and into the heights displaced by `offset`"""
            pieces = [list(_periodic_ranges(start + o, stop + o, n))
                      for (start, stop), o, n in zip(bounds, offset, heights.shape)]
            for piece in itertools.product(*pieces):
                yield tuple(t for t, _ in piece), tuple(g for _, g in piece)

        if undefined is not None:
            undefined_sum[...] = False
        if reference is not None:
            for target, source in shifted(reference):
                reference_heights[target] = heights[source]
                if undefined is not None:
                    undefined_sum[target] |= undefined[source]
        for offset, weight in terms.items():
            for target, source in shifted(offset):
                if reference is None:
                    np.multiply(weight, heights[source], out=scratch[target])
                else:
                    np.subtract(heights[source], reference_heights[target], out=scratch[target])
                    scratch[target] *= weight
                block[target] += scratch[target]
                if undefined is not None:
                    undefined_sum[target] |= undefined[source]
        if undefined is not None:
            block[undefined_sum[tuple(slice(0, n) for n in block.shape)]] = np.nan
    return result


def derivative(
    self,
    n,
    scale_factor=None,
    distance=None,
    operator=None,
    periodic=None,
    mask_function=None,
    interpolation="linear",
    progress_callback=None,
):
    r"""
    Compute derivative of topography or line scan stored on a uniform grid.

    A finite-differences stencil with coefficients :math:`c_k` at offsets
    :math:`k` is applied with a grid spacing scaled by the factor :math:`s`,

    .. math::

        h^{(n)}(x_i) \approx \frac{1}{(s\Delta x)^n} \sum_k c_k\, h(x_i + k s \Delta x).

    Heights at positions between grid points (non-integer :math:`s`) are
    obtained by linear or Fourier interpolation. The stencil is evaluated as
    if the data were periodic; for nonperiodic data, values whose stencil
    extends beyond the data are removed.

    Parameters
    ----------
    self : :obj:`Topography` or :obj:`UniformLineScan`
        Surface topography object containing height information.
    n : int
        Order of the derivative.
    scale_factor : float or list of floats or list of tuples of floats, optional
        Factor that scales the stencil difference, i.e. specifying 2 will
        compute the derivative using a discrete step of 2 * px. Non-integer
        values require interpolation. Either `scale_factor` or `distance` can
        be specified.
            - Single number: Returns a single derivative scaled in all
              directions with this value
            - List of numbers: Returns multiple derivatives, each scaled in all
              direction with the respective value from the list
            - List of tuples: Each tuple contains a scale factor in the two
              Cartesian (x- and y-) directions. Return multiple derivatives,
              scaled with different factors in both directions.
        (Default: None, which corresponds to a scale factor of 1)
    distance : float or list of floats, optional
        Explicit distance scale for computation of the derivative. Either
        `scale_factor` or `distance` can be specified. Note that the distance
        specifies the overall length of the stencil of lowest truncation
        order, not the effective grid spacing used by this stencil. The scale
        factor is then given by distance / (n * px) where n is the order of the
        derivative and px the grid spacing.
        (Default: None)
    operator : :obj:`DiscreteDerivative` or :obj:`FourierDerivative` object or tuple of these objects, optional
        Derivative operator used to compute the derivative. If unspecified,
        first-order upwind differences (n = 1 and n = 3) or second-order
        central differences (n = 2) are used. A tuple contains the gradient,
        i.e. the derivative operators in the Cartesian directions for
        multidimensional fields. :obj:`FourierDerivative` operators require
        Fourier interpolation and periodic data. (Default: None)
    periodic : bool, optional
        Override periodic flag from topography. (Default: None)
    mask_function : function, optional
        A function that takes as argument the frequencies of the Fourier grid
        (array of shape (dim, ...), in units of 1/length, i.e. q / 2π) and
        returns a mask that will be multiplied with the Fourier transformed
        topography. This can be used to implement Fourier filtering before
        computing the derivative. This only works if interpolation is set to
        'fourier'. (Default: None)
    interpolation : str, optional
        Interpolation method to use for fractional scale factors. Use
        'linear' for a local linear interpolation or 'fourier' for global
        Fourier interpolation. Set to 'disable' to raise an error when
        interpolation is necessary. Note that Fourier interpolation carries
        large errors for nonperiodic topographies and should not be used with
        windowing. (Default: 'linear')
    progress_callback : func, optional
        Function taking iteration and the total number of iterations as
        arguments for progress reporting. (Default: None)

    Returns
    -------
    derivative : array or tuple of arrays
        Array with derivative values. If dimension of the topography is
        unity (line scan), then an array of the same shape as the
        topography is returned. Otherwise, the first array index contains
        the direction of the derivative. If the topography is nonperiodic,
        then the returned arrays are trimmed at the boundary where the
        derivative stencil sticks out of the data region; the number of
        trimmed points is the stencil extent times the scale factor. If
        multiple scale factors or distances are given, a list with one entry
        per scale is returned (for each direction).
    """
    if self.physical_sizes is None:
        raise ValueError(
            "SurfaceTopography does not have physical size information, but "
            "this is required to be able to compute a derivative."
        )

    if mask_function is not None and interpolation != "fourier":
        raise ValueError("Mask function can only be used with Fourier interpolation.")

    if operator is None:
        operator = _get_default_derivative_operator(n, self.dim)

    pixel_size = np.array(self.pixel_size)

    if interpolation in ("linear", "disable"):
        # Derivatives that involve an undefined data point become NaN. The heights are not copied for this;
        # the values stored at undefined points are overwritten in the result.
        heights = self.heights()
        undefined = None
        if np.ma.isMaskedArray(heights):
            if np.ma.is_masked(heights):
                undefined = np.ma.getmaskarray(heights)
            heights = np.ma.getdata(heights)
    elif interpolation == "fourier":
        # Return FFT object (this will only be initialized once and reused in subsequent calls)
        fft = self.make_fft()

        # These fields are reused when this function is called multiple times
        real_field = fft.real_space_field("real_temporary")
        fourier_field = fft.fourier_space_field("complex_temporary")
        real_field.p[...] = self.heights()
        fft.fft(real_field, fourier_field)

        # Apply mask function
        if mask_function is not None:
            fourier_field.p[...] *= mask_function(
                (fft.fftfreq.T / pixel_size).T
            )

        fourier_array = fourier_field.p
        fourier_copy = fourier_array.copy()
    else:
        raise ValueError(
            "`interpolation` argument must be either 'linear', 'fourier' or 'disable'."
        )

    nb_scale_factors = 1
    scale_factor_is_array = False
    if scale_factor is None:
        if distance is None:
            # This is the default behavior
            scale_factor = [1]
        else:
            # Convert distance to scale factor
            if self.dim == 1:
                (px,) = pixel_size
                try:
                    scale_factor = [d / (n * px) for d in distance]
                    nb_scale_factors = len(scale_factor)
                    scale_factor_is_array = True
                except TypeError:
                    scale_factor = [distance / (n * px)]
            else:
                px, py = pixel_size
                try:
                    scale_factor = [(d / (n * px), d / (n * py)) for d in distance]
                    nb_scale_factors = len(scale_factor)
                    scale_factor_is_array = True
                except TypeError:
                    scale_factor = [(distance / (n * px), distance / (n * py))]
    elif distance is not None:
        raise ValueError("Please specify either `scale_factor` or `distance`")
    else:
        try:
            iter(scale_factor)
            nb_scale_factors = len(scale_factor)
            scale_factor_is_array = True
        except TypeError:
            scale_factor = [scale_factor]

    is_periodic = self.is_periodic if periodic is None else periodic

    # Apply derivative operator in Fourier space
    derivatives = []
    operators = toiter(operator)
    for i, op in enumerate(operators):
        if isinstance(op, FourierDerivative) and not interpolation == "fourier":
            raise ValueError(
                "Operator is a FourierDerivative but interpolation is not set "
                "to 'fourier'."
            )

        der = []
        for j, s in enumerate(scale_factor):
            if progress_callback is not None:
                progress_callback(
                    i * nb_scale_factors + j, len(operators) * nb_scale_factors
                )
            s = np.array(s) * np.ones_like(pixel_size)
            scaled_pixel_size = s * pixel_size
            interpolation_required = (
                np.any(s - s.astype(int) != 0) or interpolation == "fourier"
            )
            if interpolation_required and interpolation == "disable":
                raise ValueError(
                    "Interpolation is required to compute derivative at the "
                    "desired scale but is explicitly disabled through the "
                    "`interpolation` argument."
                )

            if interpolation == "fourier":
                # We use Fourier interpolation
                if self.has_undefined_data:
                    raise UndefinedDataError(
                        "This topography has undefined data (missing data points). "
                        "Derivatives cannot be computed via Fourier interpolation "
                        "for topographies with missing data points."
                    )

                # We can use the Fourier trick to compute the derivative; this gives the exact stencil derivative if
                # interpolation is not required and the Fourier-interpolated derivative for fractional scale factors
                fourier_array[...] = fourier_copy * op.fourier((fft.fftfreq.T * s).T)
                fft.ifft(fourier_field, real_field)
                _der = np.squeeze(real_field.p * fft.normalisation)
                if not is_periodic:
                    _der = trim_nonperiodic(_der, s, op)
            else:
                # The displacement of a stencil point is the same at every grid point, and so are the weights
                # of the linear interpolation. The derivative is hence a weighted sum of shifted heights.
                if op.stencil.ndim != self.dim:
                    raise ValueError(f"The derivative operator has {op.stencil.ndim} dimensions, but the "
                                     f"topography has {self.dim}.")
                summands = {}
                for stencil_coordinate, stencil_value in np.ndenumerate(op.stencil):
                    if stencil_value:
                        shift = (op.lbounds + stencil_coordinate) * s
                        for offset, weights in _linear_interpolation_weights(shift):
                            summands.setdefault(offset, []).extend(stencil_value * weight for weight in weights)
                # A height of zero weight does not enter the derivative; if it is undefined, the derivative
                # is not. This includes weights that cancel, such as the central height of a central
                # difference at half the grid spacing.
                terms = {offset: math.fsum(values) for offset, values in summands.items()}
                terms = {offset: weight for offset, weight in terms.items() if weight != 0}
                # Heights are wrapped periodically; for nonperiodic data, only
                # points that need no wrapping are computed
                region = (slice(None),) * self.dim if is_periodic else _nonperiodic_slices(s, op)
                reference = None
                if terms and np.sum(op.stencil) == 0:
                    # The weights add up to zero (up to rounding): sum differences to the height with the
                    # largest weight, so that the rounding error does not scale with the absolute heights
                    reference = max(terms, key=lambda offset: abs(terms[offset]))
                    del terms[reference]
                with np.errstate(invalid="ignore", over="ignore"):
                    # (The values stored at undefined points are arbitrary)
                    _der = _apply_stencil(heights, terms, region, reference, undefined)

            # We need to divide by the grid spacing to make this a
            # derivative. The grid spacing is that of the direction the
            # operator acts along; the operator index only coincides with
            # the direction for the default one-operator-per-direction case
            # (e.g. a single y-direction operator must not be normalized by
            # the x grid spacing).
            direction = _operator_direction(op)
            if direction is None:
                direction = i
            _der /= scaled_pixel_size[direction] ** n

            # Mask array if it has NaNs
            with np.errstate(invalid="ignore", over="ignore"):
                # The sum is finite only if all values are (and needs no temporary array)
                all_finite = np.isfinite(np.sum(_der))
                if not all_finite:
                    # The sum of finite values may overflow; the extrema are NaN if any value is
                    all_finite = np.isfinite(np.min(_der)) and np.isfinite(np.max(_der))
            if not all_finite:
                _der = np.ma.masked_invalid(_der, copy=False)

            if scale_factor_is_array:
                der += [_der]
            else:
                der = _der
        try:
            iter(operator)
            derivatives += [der]
        except TypeError:
            derivatives = der
    if progress_callback is not None:
        progress_callback(
            len(operators) * nb_scale_factors, len(operators) * nb_scale_factors
        )
    return derivatives


def fourier_derivative(self, scale_factor=None, distance=None, mask_function=None):
    r"""
    First derivatives of the Fourier interpolation of the topography.

    For example in x direction:

    .. math::

        \left[ \frac{\partial h }{\partial x}\right]_{x_i, y_j} =
        \frac{1}{L_x L_y}
        \sum_{kl} i q_x^k \tilde h_{kl} e^{i (q_x^k x_i + q_y^l y_j)}

    with :math:`\tilde h_{kl}` the Fourier transform of the heights
    :math:`h_{ij}`. For an even number of points, the interpretation of the
    components at the Nyquist frequency is ambiguous (we are free to choose
    amplitude or phase). Following https://math.mit.edu/~stevenj/fft-deriv.pdf,
    we assume it is cosinusoidal, i.e. its derivative vanishes on the grid
    points. The Fourier derivative is spectrally accurate for periodic data
    and requires a periodic topography.

    Parameters
    ----------
    self : :obj:`Topography` or :obj:`UniformLineScan`
        Periodic surface topography object containing height information.
    scale_factor : float or list of floats or list of tuples of floats, optional
        Factor that scales the derivative operator; see `derivative`. For the
        Fourier derivative, this multiplies the shift of the operator and the
        normalization, i.e. the result is the same for all scale factors
        unless a shift is used. (Default: None)
    distance : float or list of floats, optional
        Explicit distance scale for computation of the derivative. Either
        `scale_factor` or `distance` can be specified. The scale factor is
        then given by distance / px where px the grid spacing.
        (Default: None)
    mask_function : function, optional
        A function that takes as argument the frequencies of the Fourier grid
        (in units of 1/length) and returns a mask that will be multiplied with
        the Fourier transformed topography. This can be used to implement
        Fourier filtering before computing the derivative. (Default: None)

    Returns
    -------
    derivative : array or tuple of arrays
        Array with derivative values. If dimension of the topography is
        unity (line scan), then an array of the same shape as the
        topography is returned. Otherwise, the first array index contains
        the direction of the derivative.

    Raises
    ------
    ValueError
        If the topography is nonperiodic.
    """
    dim = self.dim
    return self.derivative(
        1,
        operator=(FourierDerivative(dim, i) for i in range(dim)),
        interpolation="fourier",
        scale_factor=scale_factor,
        distance=distance,
        mask_function=mask_function,
    )


# Register analysis functions from this module. Note: `fourier_derivative`
# is registered on the interface (it is dimension-agnostic); registering on
# `Topography` would make it unavailable on decorated topographies.
UniformTopographyInterface.register_function("derivative", derivative)
UniformTopographyInterface.register_function("fourier_derivative", fourier_derivative)
