import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


import numpy as np
import pytest
from scripts.fun import compute_erp


def create_mock_signal(N_samples, N_channels, N_sweeps, t0, A, fs):
    """
    Create a mock signal for ERP testing.

    Parameters:
    - N_samples (int): Number of samples in the signal.
    - N_channels (int): Number of channels.
    - N_sweeps (int): Number of sweeps (epochs).
    - t0 (float): Time in seconds where the peak occurs.
    - A (float): Amplitude of the peak.
    - fs (int): Sampling frequency in Hz.

    Returns:
    - np.array: Mock signal of shape (N_samples, N_channels, N_sweeps).
    """
    # Create a flat signal (zeros)
    signal = np.zeros((N_sweeps, N_samples, N_channels))

    # Calculate the sample index corresponding to time t0
    t0_sample = int(round(t0 * fs))

    # Add a peak of amplitude A at t0_sample for all channels and sweeps
    if 0 <= t0_sample < N_samples:
        signal[:, t0_sample, :] = A

    return signal

def create_mock_plateau(N_samples, N_channels, N_sweeps, onset_s, A, fs, width_ms=200):
    """
    NOWY generator: fragment o stałej wartości A (plateau) zamiast jednej próbki.

    onset_s  : początek plateau w SEKUNDACH od początku tablicy
    width_ms : długość plateau w ms
    [tylko wtedy średnia z okna wynosi dokładnie A]
    """
    signal = np.zeros((N_sweeps, N_samples, N_channels))
    start = int(round(onset_s * fs))
    stop = start + int(round(width_ms * fs / 1000))
    signal[:, start:stop, :] = A
    return signal

def test_ksztalt_wyniku():
    epochs = np.zeros((10, 1000, 3))
    amp = compute_erp(epochs, (0, 100), "P", t0=-100)
    assert amp.shape == (1, 3)

def test_compute_erp_invalid_epochs_ndim():
    # Test case 1: Check if ValueError is raised for incorrect epochs.ndim
    epochs = np.random.rand(100, 200)  # 2D array instead of 3D
    window = [0, 100]
    mode = "mean"
    t0 = 0
    fs = 512

    with pytest.raises(ValueError, match="epochs musi mieć kształt"):
        compute_erp(epochs, window, mode, t0, fs)

def test_compute_erp_invalid_mode():
    # Test case 2: Check if ValueError is raised for invalid mode
    epochs = np.random.rand(10, 200, 5)  # 3D array
    window = [0, 100]
    mode = "invalid_mode"  # Invalid mode
    t0 = 0
    fs = 512

    with pytest.raises(ValueError, match="mode musi być 'P', 'N' lub 'mean'"):
        compute_erp(epochs, window, mode, t0, fs)


def test_compute_erp_returns_expected_amplitudes():
    # Parameters for the mock signal
    N_samples = 666
    N_channels = 3
    N_sweeps = 10
    t0_s = 0.5  # plateau at 0.5 seconds
    A = 1.0   # Amplitude of the plateau
    fs = 512  # Sampling frequency

    # Create mock signal
    mock_signal = create_mock_plateau(N_samples, N_channels, N_sweeps, t0_s, A, fs,width_ms=200)

    # Parameters for compute_erp
    t0=0
    window = [520, 600]  # Window in ms
    mode = "mean"  # Compute mean
    baseline = None  # No baseline subtraction
    n_frames = 1
    frame_ms = 800
    return_latency = False
    t0 = 800

    # Call compute_erp
    erp_result = compute_erp(mock_signal, window, mode, t0, fs, baseline, n_frames, frame_ms, return_latency)

    # Expected result: Since the mock signal has a flat baseline with a single peak of amplitude A,
    # the ERP result should also have the same amplitude A for all channels.
    expected_amplitude = A

    # Assert that the ERP result matches the expected amplitude
    assert np.allclose(erp_result, expected_amplitude), f"Expected amplitude {expected_amplitude}, but got {erp_result}"