import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest 
import numpy as np

from scripts.fun import _get_indexes_above_threshold_LTP, _add_samples, clean_artefacts_30s
import scripts.fun as fun
 
def test_get_indexes_above_threshod_LTP():

    data = np.array([
        [0, 0, 0, 4],
        [0, 0, 4, 0],
        [0, 4, 0, 0]
    ])

    threshold = 4

    # Get indexes where values are above the threshold
    indexes = _get_indexes_above_threshold_LTP(data, threshold)
    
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
    indexes = _get_indexes_above_threshold_LTP(data, threshold)
    
    np.testing.assert_array_equal(indexes, np.array([]))



def test_add_samples_correc_addition():

    # Arange
    sweep = np.zeros((10,3))
    buffer = np.zeros((100, 3))
    sweep[0,:] = 5
    threshold = 3

    # Act
    sweep = _add_samples(sweep, buffer, threshold, 12)

    # Assert

    except_output = np.zeros((12,3))
    
    np.testing.assert_array_equal(sweep, except_output)
    

def test_add_samples_nan_values():

    # Arange
    sweep = np.zeros((10,3))
    buffer = np.zeros((3, 3))
    sweep[0,:] = 5
    threshold = 3

    # Act
    sweep = _add_samples(sweep, buffer, threshold, 12)

    # Assert

    assert np.isnan(sweep)



def test_add_samples_handling_artefacts_in_buffer():

    # Arange
    sweep = np.zeros((10,3))
    buffer = np.zeros((100, 3))
    buffer[11::2,:] = 5

    sweep[0,:] = 5
    threshold = 3

    # Act
    sweep = _add_samples(sweep, buffer, threshold, 12)

    # Assert
    except_output = np.zeros((12,3))
    np.testing.assert_array_equal(sweep, except_output)



def test_clean_artefacts_30s_no_artefacts_shape(monkeypatch):
    fs = 512
    chunk_samples = 30 * fs
    n_channels = 4
    n_samples = 60 * fs  # 60 sekund danych, żeby bez problemu zmieścić bufor 29.2s

    data = np.random.randn(n_samples, n_channels)
    target_sweeps = np.array([35 * fs, 45 * fs, 55 * fs])
    threshold = 10.0

    # Mockujemy funkcję pomocniczą: brak artefaktów
    monkeypatch.setattr(
        fun,
        "_get_indexes_above_threshold_LTP",
        lambda sweep, thr: np.array([], dtype=int),
    )

    result = fun.clean_artefacts_30s(data, target_sweeps, threshold, fs=fs)

    assert result.ndim == 3
    assert result.shape == (chunk_samples, n_channels, len(target_sweeps))


def test_clean_artefacts_30s_with_artefacts(monkeypatch):
    fs = 512
    chunk_samples = 30 * fs
    n_channels = 3
    n_samples = 60 * fs

    data = np.ones((n_samples, n_channels))
    target_sweeps = np.array([35 * fs, 50 * fs])
    threshold = 5.0

    # Symulujemy 5 artefaktów w każdym sweepie
    monkeypatch.setattr(
        fun,
        "_get_indexes_above_threshold_LTP",
        lambda sweep, thr: np.array([10, 20, 30, 40, 50]),
    )

    # Symulujemy uzupełnienie usuniętych próbek do wymaganej długości CHUNK_SAMPLES
    def fake_add_samples(sweep, buffer, thr, target_len):
        missing = target_len - sweep.shape[0]
        return np.vstack([buffer[-missing:], sweep])

    monkeypatch.setattr(fun, "_add_samples", fake_add_samples)

    result = fun.clean_artefacts_30s(data, target_sweeps, threshold, fs=fs)

    assert result.ndim == 3
    assert result.shape == (chunk_samples, n_channels, len(target_sweeps))


def test_clean_artefacts_30s_invalid_ndim():
    # Tablica 3D powinna rzucić ValueError (funkcja wymaga 2D)
    bad_data = np.zeros((100, 4, 2))
    target_sweeps = np.array([50])

    with pytest.raises(ValueError):
        fun.clean_artefacts_30s(bad_data, target_sweeps, threshold=5.0, fs=512)