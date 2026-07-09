"""Local modified Otsu thresholding.

The main API is ``getMask(img, window_size=(3, 3, 3), delta=...)``. For
Park-style 2D+time movies, use ``window_size=(1, s, s)``. A larger z window
is a 3D volumetric extension.
"""

from .core import getMask, getThreshold

__version__ = "0.1.2"
__author__ = "John Rick Manzanares"
__email__ = "jdolormanzanares@impan.pl"

DEFAULT_WINDOW_SIZE = (3, 3, 3)

__all__ = [
    "DEFAULT_WINDOW_SIZE",
    "getMask",
    "getThreshold",
]
