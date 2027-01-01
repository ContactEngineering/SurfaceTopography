#
# Copyright 2021 Lars Pastewka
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
Automatic determination of the reliability of the underlying data
"""

from ..HeightContainer import NonuniformLineScanInterface, UniformTopographyInterface
from ..Support.UnitConversion import get_unit_conversion_factor


def _length(parameter, unit):
    """
    The length an instrument parameter (a dictionary with `value` and `unit`)
    gives, in `unit`. None if it gives none: a value without a unit, as left
    behind by a form that was filled in half, or no value, says nothing.
    """
    try:
        value, parameter_unit = parameter.get('value'), parameter.get('unit')
    except AttributeError:
        return None
    if value is None or value == '' or not parameter_unit or unit is None:
        return None
    return float(value) * get_unit_conversion_factor(parameter_unit, unit)


def short_reliability_cutoff(self, other_cutoff=None):
    """
    Determine down to which distance scale the data is reliable, i.e. below
    which distance it may be affected by instrumental artifacts. Supported
    are tip radius artifacts and a user specified resolution.

    The cutoff is determined from the instrument parameters in
    `info['instrument']['parameters']`:

    - `tip_radius`: the cutoff is obtained from
      `scanning_probe_reliability_cutoff` with this radius.
    - `resolution`: the cutoff is the resolution.

    Both values are dictionaries with `value` and `unit` keys and are
    converted to the unit of the topography.

    Parameters
    ----------
    other_cutoff : float, optional
        Additional cutoff, e.g. specified by the user. If given, the larger
        of this value and the cutoff determined from the instrument
        parameters is returned. (Units: length, Default: None)

    Returns
    -------
    short_cutoff : float or None
        All data below this length scale is unreliable. For tip radius
        analysis, this is the length of the stencil for the second derivative
        used to compute the reliability cutoff. None if no cutoff can be
        determined. (Units: length)
    """
    info = self.info
    if 'instrument' in info:
        instrument = info['instrument']
        if 'parameters' in instrument:
            parameters = instrument['parameters']
            if 'tip_radius' in parameters:
                # We are carrying out a scanning probe analysis, get tip radius in correct units
                r = _length(parameters['tip_radius'], self.unit)
                if r is None:
                    return other_cutoff
                scanning_probe_cutoff = self.scanning_probe_reliability_cutoff(r)
                return scanning_probe_cutoff if other_cutoff is None else \
                    other_cutoff if scanning_probe_cutoff is None else \
                    max(scanning_probe_cutoff, other_cutoff)
            elif 'resolution' in parameters:
                # This topography just has a lateral resolution specified
                cutoff = _length(parameters['resolution'], self.unit)
                return cutoff if other_cutoff is None else \
                    other_cutoff if cutoff is None else \
                    max(cutoff, other_cutoff)
            else:
                # Don't know what type of instrument this is and how to carry out a reliability analysis
                return other_cutoff
        else:
            # This instrument has no parameters, we cannot carry out a reliability analysis
            return other_cutoff
    else:
        # We cannot say anything about reliability if we do not know the
        # instrument and its parameters
        return other_cutoff


UniformTopographyInterface.register_function('short_reliability_cutoff', short_reliability_cutoff,
                                             domain_decomposition=True)
NonuniformLineScanInterface.register_function('short_reliability_cutoff', short_reliability_cutoff)
