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
import tifffile

def get_indexes_of_sweeps_with_artifacts(data_to_look_onot : np.ndarray): 

    """
    Takes the arrya of shape (N_samples, N_channels, N_sweeps) 
    And returns array with indexes of sweeps where artifacts exists

    Parameeters 
    -----------
    - data_to_look_onot : np.ndarray
        Data of shape (N_sampels, N_channels, N_sweeps)

    Retruns
    --------
    - indexes : np.ndarray
        1D numpy array with indeexs of sweeps that contian artifacts. If no artifacts where detected, returns empty data frame of ndim=0
    """
    if data_to_look_onot.ndim != 3:
        raise ValueError("Input of detectc_sweeps_with_artifacts shall be an array of 3 dims") 
    N_samples, N_channels, N_sweeps = data_to_look_onot.shape

    data_to_mask = np.zeros_like(data_to_look_onot)
    mask = np.where(np.abs(data_to_look_onot) >= 90)
    data_to_mask[mask] = 1
    data_to_mask = np.sum(data_to_mask, axis=0) #Result in array of shape (N_channels, N_sweeps)
    data_to_mask[data_to_mask>0] = 1 #previous operation will return the numbers of artefacts in single sweep. We will reject that information 
    # and worry only about the totall number of artefacts acrross different channels
    numbers_of_artefacts_in_channels_across_all_sweeps = np.sum(data_to_mask, axis=0) #Result in array of shape (N_sweeps), where values represent
    #number of artefacts detected in all channels in single sweep

    indexes = np.argwhere(numbers_of_artefacts_in_channels_across_all_sweeps >=8).flatten()

    return indexes


def trimData(
    data: np.ndarray,
    tags: pd.DataFrame,
    fs: float,
    start_time: float,
    end_time: float,
    behavior_csv: str | Path | None = None
) -> tuple[np.ndarray, pd.DataFrame]:

    if data.ndim != 2:
        raise ValueError("data must have shape (N_samples, N_channels)")

    if "position" not in tags.columns:
        raise ValueError("tags must contain a 'position' column")

    if start_time >= end_time:
        raise ValueError("start_time must be smaller than end_time")

    if behavior_csv is not None:

        behavior = pd.read_csv(behavior_csv)

        required_columns = {"wzor.started", "is_target", "wynik"}
        missing_columns = required_columns - set(behavior.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in behavioral CSV: {missing_columns}"
            )

        stimuli = (
            behavior[behavior["wzor.started"].notna()]
            .copy()
            .reset_index()
        )

        if len(stimuli) != len(tags):
            raise ValueError(
                f"Number of EEG tags ({len(tags)}) does not match "
                f"number of CSV stimuli ({len(stimuli)})."
            )

        target_mask = stimuli["is_target"].eq(True).to_numpy()
        target_indices = np.flatnonzero(target_mask)

        wynik_map = {
            "trafienie": "TP",
            "target_bez_reakcji": "FN",
            "falszywy_alarm": "FP",
            "poprawne_bez_reakcji": "TN",
        }

        wynik = stimuli["wynik"].replace(wynik_map).to_numpy()

        # Get original results for target stimuli
        target_results = wynik[target_indices].copy()

        # Correct delayed responses:
        # A TP registered during the following non-target
        # is assigned to the preceding target.

        for i, target_index in enumerate(target_indices):

            if target_results[i] == "FN":

                next_index = target_index + 1

                if (
                    next_index < len(stimuli)
                    and not target_mask[next_index]
                    and wynik[next_index] == "TP"
                ):
                    target_results[i] = "TP"

        # Select target tags ONCE, after processing all targets
        target_tags = tags.iloc[target_indices].copy()

        target_tags["condition"] = target_results

        target_tags["csv_time"] = (
            stimuli.iloc[target_indices]["wzor.started"].to_numpy()
        )

        target_tags["csv_row"] = (
            stimuli.iloc[target_indices]["index"].to_numpy()
        )

        tags = target_tags

    start_offset = round(start_time * fs)
    end_offset = round(end_time * fs)

    n_samples_epoch = end_offset - start_offset

    epochs = []
    accepted_indices = []

    for tag_index, tag in tags.iterrows():

        position = tag["position"]

        if pd.isna(position) or not np.isfinite(position):
            continue

        tag_sample = round(position * fs)

        start_sample = tag_sample + start_offset
        end_sample = tag_sample + end_offset

        if start_sample < 0 or end_sample > data.shape[0]:
            continue

        epoch = data[start_sample:end_sample, :]

        epochs.append(epoch)
        accepted_indices.append(tag_index)

    if epochs:
        trimmed_data = np.stack(epochs, axis=2)
    else:
        trimmed_data = np.empty(
            (n_samples_epoch, data.shape[1], 0),
            dtype=data.dtype
        )

    accepted_tags = tags.loc[accepted_indices].copy()

    return trimmed_data, accepted_tags


def trimData(
    data: np.ndarray,
    tags: pd.DataFrame,
    fs: float,
    start_time: float,
    end_time: float,
    behavior_csv: str | Path | None = None
) -> tuple[np.ndarray, pd.DataFrame]:

    if data.ndim != 2:
        raise ValueError("data must have shape (N_samples, N_channels)")

    if "position" not in tags.columns:
        raise ValueError("tags must contain a 'position' column")

    if start_time >= end_time:
        raise ValueError("start_time must be smaller than end_time")

    if behavior_csv is not None:

        behavior = pd.read_csv(behavior_csv)

        required_columns = {"wzor.started", "is_target", "wynik"}
        missing_columns = required_columns - set(behavior.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in behavioral CSV: {missing_columns}"
            )

        stimuli = (
            behavior[behavior["wzor.started"].notna()]
            .copy()
            .reset_index()
        )

        if len(stimuli) != len(tags):
            raise ValueError(
                f"Number of EEG tags ({len(tags)}) does not match "
                f"number of CSV stimuli ({len(stimuli)})."
            )

        target_mask = stimuli["is_target"].eq(True).to_numpy()
        target_indices = np.flatnonzero(target_mask)

        wynik_map = {
            "trafienie": "TP",
            "target_bez_reakcji": "FN",
            "falszywy_alarm": "FP",
            "poprawne_bez_reakcji": "TN",
        }

        wynik = stimuli["wynik"].replace(wynik_map).to_numpy()

        # Get original results for target stimuli
        target_results = wynik[target_indices].copy()

        # Correct delayed responses:
        # A TP registered during the following non-target
        # is assigned to the preceding target.

        for i, target_index in enumerate(target_indices):

            if target_results[i] == "FN":

                next_index = target_index + 1

                if (
                    next_index < len(stimuli)
                    and not target_mask[next_index]
                    and wynik[next_index] == "TP"
                ):
                    target_results[i] = "TP"

        # Select target tags ONCE, after processing all targets
        target_tags = tags.iloc[target_indices].copy()

        target_tags["condition"] = target_results

        target_tags["csv_time"] = (
            stimuli.iloc[target_indices]["wzor.started"].to_numpy()
        )

        target_tags["csv_row"] = (
            stimuli.iloc[target_indices]["index"].to_numpy()
        )

        tags = target_tags

    start_offset = round(start_time * fs)
    end_offset = round(end_time * fs)

    n_samples_epoch = end_offset - start_offset

    epochs = []
    accepted_indices = []

    for tag_index, tag in tags.iterrows():

        position = tag["position"]

        if pd.isna(position) or not np.isfinite(position):
            continue

        tag_sample = round(position * fs)

        start_sample = tag_sample + start_offset
        end_sample = tag_sample + end_offset

        if start_sample < 0 or end_sample > data.shape[0]:
            continue

        epoch = data[start_sample:end_sample, :]

        epochs.append(epoch)
        accepted_indices.append(tag_index)

    if epochs:
        trimmed_data = np.stack(epochs, axis=2)
    else:
        trimmed_data = np.empty(
            (n_samples_epoch, data.shape[1], 0),
            dtype=data.dtype
        )

    accepted_tags = tags.loc[accepted_indices].copy()

    return trimmed_data, accepted_tags





def compute_erp(epochs, window, mode, t0, fs=512, baseline=None,
                n_frames=1, frame_ms=800, return_latency=False):
    if epochs.ndim != 3:
        raise ValueError("epochs musi mieć kształt (n_epok, n_samples, n_ch)")
    if mode not in ("P", "N", "mean"):
        raise ValueError("mode musi być 'P', 'N' lub 'mean'")

    erp = epochs.mean(axis=0) 
    n_ch = erp.shape[1]
    def cut_window(wind, offset):
        start_probki = int(round((wind[0] + offset - t0) * fs / 1000))
        koniec_probki = int(round((wind[1] + offset - t0) * fs / 1000))
        if start_probki < 0 or koniec_probki > erp.shape[0] or start_probki >= koniec_probki:
            raise ValueError(f"okno i offset  wychodza poza dane")
        return start_probki, erp[start_probki:koniec_probki, :]

    results = []
    latencja = []
    for k in range(n_frames):
        offset = -(n_frames - 1 - k) * frame_ms

        s, seg = cut_window(window, offset)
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
            value = value - cut_window(baseline, offset)[1].mean(axis=0) # odejmujemy srednia z okna przed bodzcem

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


def implement_fft(data, window_size, increment, freqs_interval, fs):
    
    trimed_data = _trim_data_into_chunks(data, window_size, increment, fs)

    output = _compute_fft_on_chunks(trimed_data, freqs_interval, fs)

    return output