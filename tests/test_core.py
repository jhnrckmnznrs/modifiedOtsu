import math

import numpy as np
import pytest

from modifiedOtsu import DEFAULT_WINDOW_SIZE, getMask, getThreshold


def test_default_window_is_3d_volume_default():
    assert DEFAULT_WINDOW_SIZE == (3, 3, 3)


def test_get_mask_returns_thresholds_and_strict_binary():
    img = np.array(
        [
            [[0, 0, 0], [0, 10, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 20, 0], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )

    thresholds, mask = getMask(img, window_size=(1, 3, 3), delta=0.0)

    assert thresholds.shape == img.shape
    assert thresholds.dtype == np.int32
    assert mask.shape == img.shape
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, img > thresholds)


def test_strict_greater_than_not_greater_equal():
    img = np.array([[[0, 1, 2]]], dtype=np.uint8)
    thresholds, mask = getMask(img, window_size=(1, 1, 3), delta=0.0)

    assert np.array_equal(mask, img > thresholds)
    assert not np.array_equal(mask, img >= thresholds)


def test_zero_background_with_foreground_is_not_rejected():
    values = np.array([0, 0, 0, 100, 100], dtype=np.uint8)

    threshold = getThreshold(values, delta=1_000_000.0)

    assert threshold == 0


def test_uniform_window_is_background_under_strict_rule():
    img = np.full((1, 3, 3), 7, dtype=np.uint8)
    thresholds, mask = getMask(img, window_size=(1, 3, 3), delta=0.0)

    assert np.all(thresholds == 7)
    assert not mask.any()


@pytest.mark.parametrize(
    "bad_delta",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_delta_is_rejected(bad_delta):
    img = np.zeros((1, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        getMask(img, window_size=(1, 3, 3), delta=bad_delta)


@pytest.mark.parametrize(
    "window_size",
    [(0, 3, 3), (1, 2, 3), (2, 3, 3), (1, 3), (1, 9, 9)],
)
def test_invalid_window_is_rejected(window_size):
    img = np.zeros((1, 5, 5), dtype=np.uint8)

    with pytest.raises(ValueError):
        getMask(img, window_size=window_size, delta=0.0)


def test_float_image_is_rejected():
    img = np.zeros((3, 3, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        getMask(img)


def test_get_mask_default_window_runs_on_3d_volume():
    img = np.zeros((3, 3, 3), dtype=np.uint8)

    thresholds, mask = getMask(img, delta=0.0)

    assert thresholds.shape == img.shape
    assert mask.shape == img.shape
