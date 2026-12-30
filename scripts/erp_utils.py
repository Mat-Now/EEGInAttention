import numpy as np
import matplotlib.pyplot as plt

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

    erp = epochs.mean(axis=0)  # (n_samples, n_ch)-> usrednianie po epokach 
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
        '''if mode == "P":
            value = seg.max(axis=0) # srednia po czasie-> jena liczba na kanal
        elif mode == "N":
            value = seg.min(axis=0)
        else:
            value = seg.mean(axis=0)'''
        if mode == "mean":
                value = seg.mean(axis=0)  
        else:
            if mode == "P":
                idx = seg.argmax(axis=0)
            else:
                idx = seg.argmin(axis=0)
            
            value = seg[idx, np.arange(n_ch)]  # wartość szczytu każdego kanału

            # latencja: numer próbki szczytu -> ms od początku epoki
            latencja.append((s + idx) * 1000 / fs + t0 - offset)

        if baseline is not None:
            value = value - cut_window(baseline, offset)[1].mean(axis=0) # odejmujemy srednia z okna przed bodzcem

        results.append(value) # kazad ramkja dostaje wiersz o dlugosci n_channels 
    x = np.stack(results) # przy stack skladamy w rozmiar (n_frmaes,nchannel)
    if return_latency and latencja:
        return x, np.stack(latencja)
    return x
 


