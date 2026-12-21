#
# Copyright 2019-2023 Lars Pastewka
#           2019 Antoine Sanner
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


from ..UniformLineScanAndTopography import Topography
from .common import OpenFromAny, check_hdf5_self_contained, check_hdf5_size, visit_hdf5
from .Reader import ChannelInfo, MagicMatch, ReaderBase


class H5Reader(ReaderBase):
    _format = 'h5'
    _mime_types = ['application/x-hdf']
    _file_extensions = ['h5']

    _name = 'Hierarchical data format (HDF5)'
    _description = '''
Import filter for generic [HDF5](https://support.hdfgroup.org/HDF5/) files,
such as those provided within the contact mechanics challenge. The reader
presents every two-dimensional numerical dataset in the file as a separate
channel; the first index of the dataset runs along x, the second along y.
HDF5 files do not store units or physical sizes. These need to be manually
provided by the user.

The original contact mechanics challenge data can be downloaded
[here](https://www.lmp.uni-saarland.de/index.php/research-topics/contact-mechanics-challenge-announcement/).
    '''  # noqa: E501

    # HDF5 magic bytes
    _MAGIC_HDF5 = b'\x89HDF\r\n\x1a\n'

    @classmethod
    def can_read(cls, buffer: bytes) -> MagicMatch:
        if len(buffer) < len(cls._MAGIC_HDF5):
            return MagicMatch.MAYBE  # Buffer too short to determine
        if buffer.startswith(cls._MAGIC_HDF5):
            # Generic HDF5 - return MAYBE so specific HDF5 readers can be tried first
            return MagicMatch.MAYBE
        return MagicMatch.NO

    def __init__(self, fobj):
        # h5py raises OSError for truncated files
        with OpenFromAny(fobj, 'rb') as f:
            check_hdf5_size(f)
        import h5py

        self._h5 = h5py.File(fobj, 'r')
        try:
            check_hdf5_self_contained(self._h5)
        except Exception:
            self._h5.close()
            raise
        self._channels = []
        channel_index = 0

        def visit(name, node):
            # Note: this visits groups as well as datasets; only
            # two-dimensional datasets are candidate topographies. (Groups
            # have no `shape`.)
            # Only datasets with real numbers can be interpreted as heights;
            # strings, compound types (e.g. complex numbers) or references
            # are ignored, as are empty datasets.
            nonlocal channel_index
            if isinstance(node, h5py.Dataset) and len(node.shape) == 2 \
                    and min(node.shape) > 0 \
                    and node.dtype.kind in 'biuf':
                # This looks like a topography
                self._channels += [ChannelInfo(self,
                                               channel_index,  # channel index
                                               name=name,
                                               dim=len(node.shape),
                                               uniform=True,
                                               nb_grid_pts=node.shape)]
                channel_index += 1

        visit_hdf5(self._h5, visit)

    def close(self):
        if self._h5 is not None:
            self._h5.close()

    @property
    def channels(self):
        return self._channels

    def topography(self, channel_index=None, physical_sizes=None, height_scale_factor=None, unit=None, info={},
                   periodic=False, subdomain_locations=None, nb_subdomain_grid_pts=None):
        if subdomain_locations is not None or \
                nb_subdomain_grid_pts is not None:
            raise RuntimeError(
                'This reader does not support MPI parallelization.')
        if channel_index is None:
            channel_index = self._default_channel_index
        channel = self._channels[channel_index]
        size = self._check_physical_sizes(physical_sizes)
        t = Topography(self._h5[channel.name][...], size, unit=unit, info=info, periodic=periodic)
        if height_scale_factor is not None:
            t = t.scale(height_scale_factor)
        return t

    channels.__doc__ = ReaderBase.channels.__doc__
    topography.__doc__ = ReaderBase.topography.__doc__
