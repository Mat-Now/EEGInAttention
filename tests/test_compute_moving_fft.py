import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np 
import pytest

from scipy.signal import periodogram
from scripts.fun import _trim_data_into_chunks, _compute_fft_on_chunks


def test_triming_int_right_shape():

    data = np.random.normal(0,1,(1_000, 10, 10))

    data_out = _trim_data_into_chunks(data, 200, 100, 1)

    assert data_out.shape == (8, 200, 10, 10)


def _make_sine_chunks(fs, n_samples, freqs=[0,0], n_chunks=5, n_channels=2, n_trials=3):

    if len(freqs) != n_channels:
        raise ValueError("Not enough freqs - number of freqs should match number of channels") 

    t = np.arange(n_samples) / fs
    data = np.zeros((n_chunks, n_samples, n_channels, n_trials))
    
    tau = np.broadcast_to(t[None, :, None], (n_chunks, n_samples,n_trials))

    for i,f in enumerate(freqs):
        data[:, :, i, :] = np.sin(2*np.pi*f*tau)

    return data



# def _make_sine_chunks(fs, n_samples, freqs_per_chunk, n_ch=2, n_trials=3):
    # """
    # Generuje tablicę o kształcie (n_chunks, n_samples, n_ch, n_trials),
    # gdzie każdy chunk ma sinusoidę o zadanej częstości.
    # """
    # t = np.arange(n_samples) / fs
    # n_chunks = len(freqs_per_chunk)
    # data = np.zeros((n_chunks, n_samples, n_ch, n_trials))
# 
    # for i, f in enumerate(freqs_per_chunk):
        # sine = np.sin(2 * np.pi * f * t)
        # for ch in range(n_ch):
            # for tr in range(n_trials):
                # amp = 1.0 + 0.5 * ch + 0.1 * tr
                # data[i, :, ch, tr] = amp * sine
    # return data


def test_single_frequency_exact_match():
    """Sprawdza wybór pojedynczej częstości (len(window) == 1) oraz kształt wyjścia."""
    fs = 100.0
    n_samples = 100  # rozdzielczość df = 1.0 Hz -> 10.0 Hz i 20.0 Hz są dokładnie w siatce
    freqs = [10.0, 20.0, 10.0]
    n_chunks, n_channels, n_trials = 10, 3,4
    data = _make_sine_chunks(fs, n_samples, freqs, n_chunks=n_chunks, n_channels=n_channels, n_trials=n_trials)

    out = _compute_fft_on_chunks(data, window=[10], fs=fs)
    out_pxx = 20*np.abs(out)

    # 1. Kształt musi być (n_chunks, n_samples, n_channels, n_trials)
    assert out.shape == (n_chunks, n_channels, n_trials)

    # 2. Channel 0 i Channel 2 mają 10 Hz -> wysoka moc; Channel 1 ma 20 Hz -> moc bliska 0
    assert out_pxx[0,0,0] > 1.0
    assert out_pxx[0,2,0] > 1.0
    assert np.allclose(out_pxx[0,1,0], 0.0, atol=1e-10)

    # 3. Wartości muszą się zgadzać z bezpośrednim periodogramem
    f_ref, p_ref = periodogram(data, fs, axis=1)
    idx_10 = np.where(f_ref == 10.0)[0][0]
    np.testing.assert_allclose(out, p_ref[:, idx_10, :, :])


def test_single_frequency_repeated_window_values():
    """Sprawdza przypadek window = [f, f] (window[0] == window[1])."""
    fs = 100.0
    n_samples = 100
    data = _make_sine_chunks(fs, n_samples, [10.0, 25.0],n_chunks=8, n_channels=2, n_trials=2)

    out_single = _compute_fft_on_chunks(data, window=[10.0], fs=fs)
    out_double_same = _compute_fft_on_chunks(data, window=[10.0, 10.0], fs=fs)

    assert out_double_same.shape == (8, 2, 2)
    np.testing.assert_allclose(out_double_same, out_single)


def test_frequency_band_mean_and_shape():
    """Sprawdza uśrednianie po paśmie (len(window) == 2) oraz poprawne sklejenie."""
    fs = 100.0
    n_samples = 1000  # df = 1.0 Hz
    # Chunk 0 ma 10 Hz (w paśmie 8-12), Chunk 1 ma 30 Hz (poza pasmem)
    data = _make_sine_chunks(fs, n_samples, [10.0, 30.0], n_chunks=8,n_channels=2, n_trials=5)

    window = [8.0, 12.0]  # ostre nierówności: > 8 i < 12 -> bierze 9, 10, 11 Hz
    out = _compute_fft_on_chunks(data, window=window, fs=fs)

    assert out.shape == (8, 2, 5)
    assert np.all(out[0,0,0] > 0.1)
    assert np.allclose(out[0,1,0], 0.0, atol=1e-10)

    # Porównanie z ręcznym wyliczeniem średniej po paśmie
    f_ref, p_ref = periodogram(data, fs, axis=1)
    mask = (f_ref >= min(window)) & (f_ref <= max(window))
    expected = np.mean(p_ref[:, mask, :, :], axis=1)
    np.testing.assert_allclose(out, expected)


def test_frequency_band_reversed_order():
    """Sprawdza czy window = [12.0, 8.0] działa tak samo jak [8.0, 12.0]."""
    fs = 100.0
    data = _make_sine_chunks(fs, 100, [10.0, 20.0], n_chunks=10, n_channels=2, n_trials=3)

    out_normal = _compute_fft_on_chunks(data, window=[8.0, 12.0], fs=fs)
    out_reversed = _compute_fft_on_chunks(data, window=[12.0, 8.0], fs=fs)

    np.testing.assert_allclose(out_reversed, out_normal)


def test_invalid_window_length_raises():
    """Sprawdza, czy błędna długość okna rzuca ValueError."""
    data = np.zeros((2, 100, 3, 4))
    with pytest.raises(ValueError, match="Window can only have two values"):
        _compute_fft_on_chunks(data, window=[1.0, 2.0, 3.0], fs=100.0)

    with pytest.raises(ValueError, match="Window can only have two values"):
        _compute_fft_on_chunks(data, window=[], fs=100.0)


if __name__ == "__main__":
    # Pozwala uruchomić testy również przez: python tests/test_...py
    pytest.main([__file__, "-v"])