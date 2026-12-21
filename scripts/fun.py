import numpy as np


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
 


