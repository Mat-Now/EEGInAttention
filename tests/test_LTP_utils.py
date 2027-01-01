import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest 
import numpy as np

from scripts.fun import get_indexes_above_threshold_LTP

def test_get_indexes_above_threshod_LTP():

    data = np.array([
        [0, 0, 0, 4],
        [0, 0, 4, 0],
        [0, 4, 0, 0]
    ])

    threshold = 4

    # Get indexes where values are above the threshold
    indexes = get_indexes_above_threshold_LTP(data, threshold)
    
    assert type(indexes) == np.ndarray
    np.testing.assert_array_equal(indexes, np.array([1,2,3]))


def test_get_indexes_above_threshod_LTP_returns_empty():

    data = np.array([
        [0, 0, 0, 4],
        [0, 0, 4, 0],
        [0, 4, 0, 0]
    ])

    threshold = 5

    # Get indexes where values are above the threshold
    indexes = get_indexes_above_threshold_LTP(data, threshold)
    
    np.testing.assert_array_equal(indexes, np.array([]))


