import numpy as np
import math 
import sys

from pathlib import Path
from scipy.signal import periodogram

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from pathlib import Path
from typing import Optional, Union, Tuple, List
import tifffile

import numpy as np
import math 
import sys

from pathlib import Path
from scipy.signal import periodogram

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from pathlib import Path
from typing import Optional, Union, Tuple, List
import tifffile


def get_indexes_of_sweeps_with_artifacts(data_to_look_onot: np.ndarray):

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
    mask = np.where(np.abs(data_to_look_onot) >= 90)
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
    if start_probki < 0 or koniec_probki > erp.shape[0] or start_probki >= koniec_probki:
        raise ValueError(f"okno i offset  wychodza poza dane")

    return start_probki, erp[start_probki:koniec_probki, :]



def compute_erp(epochs, window, mode, t0, fs=512, baseline=None,
                n_frames=1, frame_ms=800, return_latency=False):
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