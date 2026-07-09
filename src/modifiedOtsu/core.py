"""Park-style local modified Otsu thresholding.

This module implements the local Otsu thresholding step described by
Park et al. for 2D+time microscopy movies:

1. For each pixel/voxel, compute an Otsu threshold in a local window.
2. Accept the threshold only when the two Otsu classes have sufficient
   relative class-mean separation.
3. Produce the binary mask using the strict rule ``image > threshold``.

For an exact 2D+time use case, pass a 3D array with shape ``(t, y, x)`` and
use ``window_size=(1, s, s)``. The package default is ``(3, 3, 3)``
for volumetric use; set the first window entry to 1 for the exact 2D+time
local-window form.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit, prange


@njit
def _pad_symmetric_3d(
    img: np.ndarray,
    pad_width: Tuple[int, int, int],
) -> np.ndarray:
    """Symmetric edge-repeating padding for 3D arrays.

    This is equivalent to NumPy's ``mode="symmetric"`` for the supported
    case where each padding radius is not larger than its corresponding
    input dimension.
    """
    z_pad, y_pad, x_pad = pad_width
    z_max, y_max, x_max = img.shape

    padded = np.zeros(
        (z_max + 2 * z_pad, y_max + 2 * y_pad, x_max + 2 * x_pad),
        dtype=img.dtype,
    )

    padded[
        z_pad : z_pad + z_max,
        y_pad : y_pad + y_max,
        x_pad : x_pad + x_max,
    ] = img

    for i in range(z_pad):
        padded[
            z_pad - 1 - i,
            y_pad : y_pad + y_max,
            x_pad : x_pad + x_max,
        ] = img[i, :, :]
        padded[
            z_pad + z_max + i,
            y_pad : y_pad + y_max,
            x_pad : x_pad + x_max,
        ] = img[z_max - 1 - i, :, :]

    for j in range(y_pad):
        padded[:, y_pad - 1 - j, x_pad : x_pad + x_max] = padded[
            :, y_pad + j, x_pad : x_pad + x_max
        ]
        padded[:, y_pad + y_max + j, x_pad : x_pad + x_max] = padded[
            :, y_pad + y_max - 1 - j, x_pad : x_pad + x_max
        ]

    for k in range(x_pad):
        padded[:, :, x_pad - 1 - k] = padded[:, :, x_pad + k]
        padded[:, :, x_pad + x_max + k] = padded[:, :, x_pad + x_max - 1 - k]

    return padded


@njit
def getThreshold(values: np.ndarray, delta: float = 0.2) -> int:
    """Compute the modified Otsu threshold for one 1D local window.

    Parameters
    ----------
    values:
        One-dimensional integer array containing the local window values.
    delta:
        Minimum accepted relative class-mean separation. The split is accepted
        only when ``abs(mu_foreground - mu_background) / abs(mu_background)``
        is strictly greater than ``delta``. If ``mu_background == 0`` and the
        two class means differ, the relative separation is treated as infinite.

    Returns
    -------
    int
        The Otsu threshold. If the local class separation is insufficient,
        returns ``max(values) + 1`` so that the strict mask rule ``image > T``
        rejects the center pixel/voxel.
    """
    mn = values.min()
    mx = values.max()

    if mx == mn:
        return int(mx)

    binned_values = (values - mn).astype(np.int64)
    hist = np.bincount(binned_values, minlength=int(mx - mn + 1))
    bin_edges = np.arange(len(hist)) + mn

    total = values.size
    sum_total = np.sum(bin_edges * hist)

    sum_background = 0.0
    count_background = 0
    best_score = -1.0
    best_threshold = int(mn)
    best_background_mean = 0.0
    best_foreground_mean = 0.0

    for i in range(len(hist)):
        count_background += hist[i]

        if count_background == 0:
            continue

        count_foreground = total - count_background

        if count_foreground == 0:
            break

        sum_background += bin_edges[i] * hist[i]
        background_mean = sum_background / count_background
        foreground_mean = (sum_total - sum_background) / count_foreground
        difference = background_mean - foreground_mean
        between = count_background * count_foreground * difference * difference

        # Strict comparison deliberately keeps the earliest maximizing threshold.
        if between > best_score:
            best_score = between
            best_threshold = int(bin_edges[i])
            best_background_mean = background_mean
            best_foreground_mean = foreground_mean

    mean_difference = abs(best_background_mean - best_foreground_mean)

    if best_background_mean == 0.0:
        relative_separation = np.inf if mean_difference > 0.0 else 0.0
    else:
        relative_separation = mean_difference / abs(best_background_mean)

    if relative_separation <= delta:
        return int(mx + 1)

    return int(best_threshold)


@njit(parallel=True)
def _get_mask_impl(
    img: np.ndarray,
    window_size: Tuple[int, int, int],
    delta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Numba implementation. Inputs are assumed to be validated."""
    z_win, y_win, x_win = window_size
    z_pad = z_win // 2
    y_pad = y_win // 2
    x_pad = x_win // 2

    padded = _pad_symmetric_3d(img, (z_pad, y_pad, x_pad))
    threshold_map = np.zeros_like(img, dtype=np.int32)
    binary_mask = np.zeros(img.shape, dtype=np.bool_)

    z_max, y_max, x_max = img.shape

    for z in prange(z_max):
        for y in range(y_max):
            for x in range(x_max):
                window = padded[z : z + z_win, y : y + y_win, x : x + x_win].ravel()
                threshold = getThreshold(window, delta)
                threshold_map[z, y, x] = threshold
                binary_mask[z, y, x] = img[z, y, x] > threshold

    return threshold_map, binary_mask


def _validate_inputs(
    img: np.ndarray,
    window_size: Tuple[int, int, int],
    delta: float,
) -> Tuple[np.ndarray, Tuple[int, int, int], float]:
    """Validate public API inputs and normalize types."""
    if not isinstance(img, np.ndarray):
        raise ValueError(f"img must be a NumPy array, got {type(img)}")

    if img.ndim != 3:
        raise ValueError(
            f"Expected a 3D image with shape (z/t, y, x), got {img.ndim}D array "
            f"with shape {img.shape}"
        )

    if img.size == 0:
        raise ValueError("Input image is empty")

    if not np.issubdtype(img.dtype, np.integer):
        raise ValueError(
            f"Expected integer dtype such as uint8, uint16, or int32; got {img.dtype}"
        )

    if not isinstance(window_size, (tuple, list)):
        raise ValueError(f"window_size must be a tuple or list, got {type(window_size)}")

    if len(window_size) != 3:
        raise ValueError(
            f"window_size must have 3 elements (z/t, y, x), got {len(window_size)}"
        )

    if not all(isinstance(value, (int, np.integer)) for value in window_size):
        raise ValueError(f"window_size elements must be integers, got {window_size}")

    normalized_window = tuple(int(value) for value in window_size)

    if any(value <= 0 for value in normalized_window):
        raise ValueError(f"window_size elements must be positive, got {window_size}")

    if any(value % 2 == 0 for value in normalized_window):
        raise ValueError(
            f"window_size elements must be odd for centered windows, got {window_size}"
        )

    if any(size > dim for size, dim in zip(normalized_window, img.shape)):
        raise ValueError(
            f"window_size {normalized_window} is larger than image dimensions {img.shape}"
        )

    if not isinstance(delta, (int, float, np.integer, np.floating)):
        raise ValueError(f"delta must be a number, got {type(delta)}")

    normalized_delta = float(delta)

    if not np.isfinite(normalized_delta) or normalized_delta < 0.0:
        raise ValueError(f"delta must be finite and non-negative, got {delta}")

    return np.ascontiguousarray(img), normalized_window, normalized_delta


def getMask(
    img: np.ndarray,
    window_size: Tuple[int, int, int] = (3, 3, 3),
    delta: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply local modified Otsu thresholding to a 3D image/movie.

    Parameters
    ----------
    img:
        Integer 3D array with shape ``(z/t, y, x)``. For a 2D+time movie,
        the first axis is time. For a volume, the first axis is z.
    window_size:
        Local window size as ``(z/t, y, x)``. The default is ``(3, 3, 3)``.
        Use ``(1, s, s)`` for the exact Park et al. 2D+time local-window
        form. Use ``(z, y, x)`` with ``z > 1`` when applying the 3D
        volumetric extension.
    delta:
        Relative class-mean contrast cutoff. A local Otsu split is accepted
        only when the accepted score is strictly greater than ``delta``.
        Use ``delta=0`` for ordinary local Otsu without extra contrast
        rejection, except uniform windows still produce no foreground under
        the strict ``image > threshold`` rule.

    Returns
    -------
    threshold_map, binary_mask:
        ``threshold_map`` is an ``int32`` array with the same shape as ``img``.
        ``binary_mask`` is a boolean array equal to ``img > threshold_map``.
    """
    validated_img, validated_window, validated_delta = _validate_inputs(
        img,
        window_size,
        delta,
    )

    return _get_mask_impl(validated_img, validated_window, validated_delta)
