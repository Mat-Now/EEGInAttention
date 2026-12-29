import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest

# Update this import path if the function lives in a different module
from scripts.fun import get_indexes_of_sweeps_with_artifacts


def test_true_positive_artifacts_detection():
    """Detects sweeps where all channels hit the >= 90 threshold (positive and negative)."""
    data = np.zeros((100, 21, 100))
    data[10, :, 0] = 90    # exact positive threshold
    data[20, :, 50] = -95  # negative artifact beyond threshold

    indexes = get_indexes_of_sweeps_with_artifacts(data)

    assert indexes.ndim == 1
    assert np.array_equal(indexes, np.array([0, 50]))


def test_true_negative_artifacts_detection():
    """Returns an empty 1D array when no artifacts exist."""
    rng = np.random.default_rng(42)
    data = rng.normal(0, 1, size=(100, 21, 100))

    indexes = get_indexes_of_sweeps_with_artifacts(data)

    assert indexes.size == 0
    assert indexes.ndim == 1


def test_channel_threshold_boundary():
    """Requires artifacts in at least 8 distinct channels in the same sweep."""
    data = np.zeros((100, 21, 3))
    data[10, :7, 0] = 100   # 7 channels -> should NOT be detected
    data[10, :8, 1] = 100   # 8 channels -> SHOULD be detected
    data[10, :8, 2] = -90   # 8 channels at exact -90 -> SHOULD be detected

    indexes = get_indexes_of_sweeps_with_artifacts(data)

    assert np.array_equal(indexes, np.array([1, 2]))


def test_multiple_artifacts_in_same_channel_count_once():
    """Many artifact samples inside fewer than 8 channels must NOT flag the sweep."""
    data = np.zeros((100, 21, 2))
    # 50 artifact samples in sweep 0, but only across 5 channels
    data[:50, :5, 0] = 120

    indexes = get_indexes_of_sweeps_with_artifacts(data)

    assert indexes.size == 0
    assert indexes.ndim == 1


@pytest.mark.parametrize("bad_shape", [(100, 21), (10, 100, 21, 5)])
def test_invalid_ndim_raises_value_error(bad_shape):
    """Raises ValueError if input is not a 3D array."""
    data = np.zeros(bad_shape)
    with pytest.raises(ValueError, match="array of 3 dims"):
        get_indexes_of_sweeps_with_artifacts(data)