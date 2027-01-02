import numpy as np
import math 
import sys
import tqdm

from pathlib import Path
from scipy.signal import periodogram

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from pathlib import Path
from typing import Optional, Union, Tuple, List
import tifffile

def get_indexes_of_sweeps_with_artifacts(data_to_look_onot : np.ndarray,
                                         threshold : float = 90): 

    """
    Takes an array of shape (N_samples, N_channels, N_sweeps)
    and returns indexes of sweeps containing artifacts.

    Parameters
    ----------
    data_to_look_onot : np.ndarray
        Data of shape (N_samples, N_channels, N_sweeps).

    Returns
    -------
    indexes : np.ndarray
        1D array containing indexes of sweeps with artifacts.
    """

    if data_to_look_onot.ndim != 3:
        raise ValueError(
            "Input of detectc_sweeps_with_artifacts shall be an array of 3 dims"
        )

    N_samples, N_channels, N_sweeps = data_to_look_onot.shape

    # Create a binary mask marking samples where the signal amplitude exceeds the artifact threshold.
    data_to_mask = np.zeros_like(data_to_look_onot)
    mask = np.where(np.abs(data_to_look_onot) >= threshold)
    data_to_mask[mask] = 1

    # Sum across samples to identify channels containing at least one artifact in each sweep.
    data_to_mask = np.sum(data_to_mask, axis=0)

    # Convert the counts into binary values (artifact present or absent).
    data_to_mask[data_to_mask > 0] = 1

    # Count the number of channels containing artifacts in each sweep.
    numbers_of_artefacts_in_channels_across_all_sweeps = np.sum(data_to_mask, axis=0)

    # Select sweeps where artifacts were detected in at least 8 channels.
    indexes = np.argwhere(numbers_of_artefacts_in_channels_across_all_sweeps >= 8).flatten()

    return indexes


def trimData(
    data: np.ndarray,
    tags: pd.DataFrame,
    fs: float,
    start_time: float,
    end_time: float
) -> Tuple[np.ndarray, pd.DataFrame]:

    # Check that the input EEG signal has the expected shape (N_samples, N_channels).
    if data.ndim != 2:
        raise ValueError("data must have shape (N_samples, N_channels)")

    # Check that the tags DataFrame contains all columns required for epoch extraction and classification.
    required_columns = {"position", "is_target", "wynik"}
    missing_columns = required_columns - set(tags.columns)

    if missing_columns:
        raise ValueError(f"tags is missing required columns: {missing_columns}")

    # Ensure that the epoch start time is earlier than the epoch end time.
    if start_time >= end_time:
        raise ValueError("start_time must be smaller than end_time")

    tags = tags.copy()

    # Convert string representations of boolean values into actual booleans.
    if tags["is_target"].dtype != bool:
        tags["is_target"] = (
            tags["is_target"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

    # Stop if the target information contains missing or invalid values.
    if tags["is_target"].isna().any():
        raise ValueError("Column 'is_target' contains invalid values")

    # Identify rows corresponding to target stimuli.
    target_mask = tags["is_target"].to_numpy(dtype=bool)
    target_indices = np.flatnonzero(target_mask)

    # Convert Polish behavioral response labels into standard classification labels.
    wynik_map = {
        "trafienie": "TP",
        "target_bez_reakcji": "FN",
        "falszywy_alarm": "FP",
        "poprawne_bez_reakcji": "TN",
    }

    wynik = tags["wynik"].replace(wynik_map).to_numpy()

    # Extract the original behavioral results for target stimuli.
    target_results = wynik[target_indices].copy()

    # Correct delayed responses: assign a TP recorded during the next non-target
    # stimulus to the preceding target if its original result was FN.
    for i, target_index in enumerate(target_indices):

        if target_results[i] == "FN":

            next_index = target_index + 1

            if (next_index < len(tags) and not target_mask[next_index]):
                target_results[i] = "TP"

    # Keep only target rows and add their corrected classification labels.
    target_tags = tags.iloc[target_indices].copy()
    target_tags["condition"] = target_results

    tags = target_tags

    # Convert epoch boundaries from seconds to samples.
    start_offset = round(start_time * fs)
    end_offset = round(end_time * fs)

    # Calculate the number of samples in each epoch.
    n_samples_epoch = end_offset - start_offset

    epochs = []
    accepted_indices = []

    # Extract an epoch around each target stimulus.
    for tag_index, tag in tags.iterrows():

        position = tag["position"]

        # Skip tags with missing or invalid positions.
        if pd.isna(position) or not np.isfinite(position):
            continue

        # Convert the stimulus position from seconds to a sample index.
        tag_sample = round(position * fs)

        # Calculate the start and end sample indexes of the epoch.
        start_sample = tag_sample + start_offset
        end_sample = tag_sample + end_offset

        # Skip epochs extending beyond the available EEG recording.
        if start_sample < 0 or end_sample > data.shape[0]:
            continue

        # Extract the epoch, keeping all EEG channels.
        epoch = data[start_sample:end_sample, :]

        epochs.append(epoch)
        accepted_indices.append(tag_index)

    # Stack extracted epochs along the third axis: (N_samples, N_channels, N_epochs).
    if epochs:
        trimmed_data = np.stack(epochs, axis=2)
    else:
        # Return an empty array with the expected dimensions if no epochs were accepted.
        trimmed_data = np.empty((n_samples_epoch, data.shape[1], 0), dtype=data.dtype)

    # Keep only metadata corresponding to successfully extracted epochs.
    accepted_tags = tags.loc[accepted_indices].copy()

    return trimmed_data, accepted_tags


def _cut_window(wind, offset, t0, fs, erp):
    start_probki = int(round((wind[0] + offset - t0) * fs / 1000))
    koniec_probki = int(round((wind[1] + offset - t0) * fs / 1000))
    # if start_probki < 0 or koniec_probki > erp.shape[0] or start_probki >= koniec_probki:
        # raise ValueError(f"okno i offset  wychodza poza dane")

    return start_probki, erp[start_probki:koniec_probki, :]



def compute_erp(epochs, window, mode, t0, fs=512, baseline=None,
                n_frames=1, frame_ms=800, return_latency=False):
    
    """
    epochs   : (n_epok, n_samples, n_ch), epoki jednej grupy (hit/miss)
    window   : (start_ms, end_ms) okna komponentu względem początku bodźca
    mode     : "P" (maksimum), "N" (minimum), "mean" (średnia z okna)
    t0       : czas [ms] pierwszej próbki epoki względem targetu
    baseline : (start_ms, end_ms) okna odniesienia albo None
    n_frames : ile bodźców (immediate 1, short-term 5, long-term 40)
    frame_ms : odstęp między początkami bodźców
    return_latency : zwraca latencje
    zwraca   : (n_frames, n_ch)
    """

    if epochs.ndim != 3:
        raise ValueError("epochs musi mieć kształt (n_epok, n_samples, n_ch)")
    if mode not in ("P", "N", "mean"):
        raise ValueError("mode musi być 'P', 'N' lub 'mean'")

    erp = epochs.mean(axis=0) 
    n_ch = erp.shape[1]


    results = []
    latencja = []
    for k in range(n_frames):
        offset = -(n_frames - 1 - k) * frame_ms

        s, seg = _cut_window(window, offset, t0, fs, erp)

        if mode == "mean":
                value = seg.mean(axis=0)  
        else:
            if mode == "P":
                idx = seg.argmax(axis=0)
            else:
                idx = seg.argmin(axis=0)
            
            value = seg[idx, np.arange(n_ch)]  

            latencja.append((s + idx) * 1000 / fs + t0 - offset)

        if baseline is not None:
            value = value - _cut_window(baseline, offset, t0, fs, erp)[1].mean(axis=0) # odejmujemy srednia z okna przed bodzcem

        results.append(value)
    x = np.stack(results) 
    if return_latency and latencja:
        return x, np.stack(latencja)
    return x
 



def _trim_data_into_chunks(data, window_size, increment, fs):

    """
    Computes moving FFT over data 

    Parameters 
    ----------
    - data : np.array
        data of shape (N_sampels, N_channels, N_Sweeps)
    - windows_size : float
        Size of the window from which FFT will be computed (in seconds)
    - increments : float 
        Amount of time to move the windows 
    - fs : float
        Sampling frequency 

    Reutrns 
    ------
    - data : np.array 
        the trimed data into shape ((N_samples-winows_size)/(window_size - increment), window_size, N_chanenls, N_sweeps)
    """

    increment_in_samples = math.floor(increment*fs)
    window_size_in_samples = math.floor(window_size*fs)
    N_samples, N_channels, N_sweeps = data.shape

    start_indexes = np.arange(0, N_samples-window_size_in_samples, increment_in_samples)
    end_indexes = start_indexes + window_size_in_samples
    output_data_list = []
    for start_idx, end_idx in zip(start_indexes, end_indexes):

        output_data_list.append(data[start_idx:end_idx, :,:])

    output_data_arr = np.stack(output_data_list)

    return output_data_arr




def _compute_fft_on_chunks(data, window, fs):

    freq, data_fft = periodogram(data, fs, axis=1)

    if not window: raise ValueError("Window can only have two values")

    elif len(window) == 2:

        if window[0] == window[1]:

            indx_of_freqs_of_intrest = np.where(freq==window[0])[0]
            output_data = data_fft[:, indx_of_freqs_of_intrest, :,:]

            return output_data.reshape(-1, *output_data.shape[2:])
        
        else:
            indx_of_freqs_of_intrest = np.where((freq>=min(window)) & (freq<=max(window)))

            output_data_before_mean = data_fft[:, indx_of_freqs_of_intrest[0], : ,:]
            output_data = np.mean(output_data_before_mean, axis=1)

            return output_data

    elif len(window) == 1:

        indx_of_freqs_of_intrest = np.where(freq==window[0])[0]

        output_data = data_fft[:, indx_of_freqs_of_intrest, :,:]

        return output_data.reshape(-1, *output_data.shape[2:])


    else: raise ValueError("Window can only have two values")


def implement_fft(data : np.ndarray,
                  window_size : float,
                  increment : float,
                  freqs_interval : List[float],
                  fs : int) -> np.ndarray:

    """
    Computes the time eveolution of specific bandpass in signal  

    Parameeters 
    -----------
    - data : np.ndarray
        Input data. Must be of shape: (N_samples, N_channels, N_sweeps)
    - window_size : float
        Size of the window one will look at to, to compute the fft - in seconds
    - incremnet : float
        The step in seconds that window will move
    - freqs_interval : List[float]
        List containing the lower and upper limit of the band for which mean power of selected
        frequencies will be computed. Accepts up to 2 values in list. If one value is provided,
        computes the power only for this value
    - fs : int
        Sampling frequency 
    
    Returns 
    --------
    - output : np.ndarray 
        Computed power eveoluion of selected band. Shape of the output data depeneds on the selected window
        size and increment step. General output shape: (M_samples, N_channels, N_sweeps). In general M_samples <= N_samples

    """
    
    trimed_data = _trim_data_into_chunks(data, window_size, increment, fs)

    output = _compute_fft_on_chunks(trimed_data, freqs_interval, fs)

    return output



"""
LTP utils functions
"""


def _get_indexes_above_threshold_LTP(data: np.ndarray, threshold: float) -> np.ndarray:
    # Zwraca posortowane indeksy wierszy (próbek), w których którykolwiek kanał przekracza próg
    return np.flatnonzero(np.any(np.abs(data) > threshold, axis=1))



def _add_samples(sweep, buffer, threshold, target_samples):
    """
    Prepend artifact-free samples from a buffer to a sweep until it reaches the target length.

    Parameters
    ----------
    sweep : np.ndarray
        2D array of shape (n_samples, n_channels) representing the current (already cleaned) sweep.
    buffer : np.ndarray
        2D array of shape (n_buffer_samples, n_channels) containing preceding samples
        available to fill missing rows.
    threshold : float
        Amplitude threshold used to detect artifacts in the buffer.
    target_samples : int
        Desired number of samples (rows) along axis 0 in the returned sweep.

    Returns
    -------
    np.ndarray or float
        2D array of shape (target_samples, n_channels) with artifacts removed,
        or ``np.nan`` if the buffer does not contain enough clean samples.
    """
    samples_to_add = target_samples - sweep.shape[0]

    # Sweep already has enough samples
    if samples_to_add <= 0:
        return sweep[:target_samples]

    # Quick check before filtering: raw buffer is already too short
    if samples_to_add > buffer.shape[0]:
        return np.nan

    # Filter all artifacts out of the buffer in one pass
    indexes_of_artefacts = _get_indexes_above_threshold_LTP(buffer, threshold)
    if len(indexes_of_artefacts) > 0:
        mask = np.ones(buffer.shape[0], dtype=bool)
        mask[indexes_of_artefacts] = False
        clean_buffer = buffer[mask, :]
    else:
        clean_buffer = buffer

    # Check if enough clean samples remain after filtering
    if samples_to_add > clean_buffer.shape[0]:
        return np.nan

    # Prepend the last `samples_to_add` clean samples to the sweep
    return np.vstack([clean_buffer[-samples_to_add:], sweep])



def clean_artefacts_30s(
    data: np.ndarray,
    target_sweeps: np.ndarray,
    threshold: float,
    fs: int = 512,
):
    """
    Cleans the data out of artifacts for the 30s paradigm.

    Parameters
    ----------
    data : np.ndarray
        2D array to cut the sweeps from, of shape (N_samples, N_channels).
    target_sweeps : np.ndarray
        Array containing indices where targets are located.
    threshold : float
        Threshold for artifacts.
    fs : int
        Sampling frequency in Hz.

    Returns
    -------
    output_dataset : np.ndarray
        3D array of shape (30 * fs, N_channels, N_sweeps).
    """
    # Define time window parameters (in seconds) and convert them to sample counts
    SWEEP_DURATION = 0.8  # s
    CHUNK_DURATION = 32.4  # s
    # TIME_TO_LOOK_BACK_ONTO = CHUNK_DURATION - SWEEP_DURATION
    SAMPLES_TO_LOOK_BACK_ONTO = int(CHUNK_DURATION * fs)
    SAMPLES_TO_LOOK_FORWARD_TO = int(SWEEP_DURATION * fs)
    CHUNK_SAMPLES = SAMPLES_TO_LOOK_BACK_ONTO + SAMPLES_TO_LOOK_FORWARD_TO

    # Validate input dimensionality
    if data.ndim != 2:
        raise ValueError("Provided data has to be 2 dimensional")

    outputs = []

    for target_index in tqdm.tqdm(target_sweeps, desc="Removal of artefacts from sweeps…"):
        # Extract the 30s window around the current target index
        sweep = data[
            target_index - SAMPLES_TO_LOOK_BACK_ONTO : target_index + SAMPLES_TO_LOOK_FORWARD_TO,
            :,
        ]

        # Store preceding samples to backfill any removed artifacts
        buffer = data[: target_index - SAMPLES_TO_LOOK_BACK_ONTO, :]

        # Detect artifact sample indices exceeding the threshold
        indexes_of_artefacts = _get_indexes_above_threshold_LTP(sweep, threshold)

        if len(indexes_of_artefacts) == 0:
            # No artifacts found; keep the sweep as is
            outputs.append(sweep)
        else:
            # Create a boolean mask to drop rows containing artifacts
            mask = np.ones(sweep.shape[0], dtype=bool)
            mask[indexes_of_artefacts] = False
            sweep = sweep[mask, :]

            # Recursively prepend clean samples from the buffer to restore chunk length
            sweep = _add_samples(sweep, buffer, threshold, CHUNK_SAMPLES)
            outputs.append(sweep)

    # Stack all cleaned sweeps along the third axis -> (CHUNK_SAMPLES, N_channels, N_sweeps)
    outputs = [output for output in outputs if type(output)==np.ndarray]
    output_dataset = np.stack(outputs, axis=2)

    return output_dataset

def _smooth_p3_frames(
    p3_values: np.ndarray,
    window_size: int = 4,
    step: int = 2,
) -> np.ndarray:
    """Wygładza wektor wartości P3 (np. 40 klatek) przesuwnym oknem.

    Dla domyślnych parametrów (N=40, window_size=4, step=2) zwraca 19 punktów:
    średnie z przedziałów [0:4], [2:6], ..., [36:40].
    Ignoruje wartości NaN (klatki z artefaktami).
    """
    n_frames = len(p3_values)
    if n_frames < window_size:
        raise ValueError(
            f"Za mało klatek ({n_frames}) dla okna o rozmiarze {window_size}."
        )

    return np.array([
        np.nanmean(p3_values[i : i + window_size, :], axis=0)
        for i in range(0, n_frames - window_size + 1, step)
    ])