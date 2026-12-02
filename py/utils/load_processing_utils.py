import numpy as np
import pandas as pd
import scipy.signal as ss

from typing import List
from pathlib import Path
from load_utils import parse_calibration_params

def apply_calibration(data : pd.DataFrame,
                      path : Path):

    calibration_params = parse_calibration_params(path)

    new_syg = data.to_numpy()* calibration_params["gain"].to_numpy()[np.newaxis, :]
    new_syg = data.to_numpy()+calibration_params["offset"].to_numpy()[np.newaxis, :]

    return pd.DataFrame.from_records(new_syg, columns=data.columns, index=data.index)
    

def apply_montage(data : pd.DataFrame,
                    montage : List[str]):
    syg = data.to_numpy()

    if len(montage)==2:
        mean = ((data[montage[0]] + data[montage[1]])/2).to_numpy()
        new_syg = syg.T -  mean[:, np.newaxis]
    else:
        new_syg = syg.T - data[montage[0]].to_numpy()[:, np.newaxis]
    
    return pd.DataFrame.from_records(new_syg, columns=data.columns, index=data.index)



def filter_signal(data : pd.DataFrame, 
                  higpass_cutoff : float = None,
                  lowpass_cutoff : float = None,
                  notch : float = None,
                  fs : int = 512
                  ):


    syg_filtered = data.to_numpy()

    if higpass_cutoff is not None:
        b_hp, a_hp = ss.butter(
            N=4,
            Wn=higpass_cutoff,
            btype="highpass",
            fs=fs
        )
        syg_filtered = ss.filtfilt(b_hp, a_hp, syg_filtered, axis=0)

    if lowpass_cutoff is not None:
        b_lp, a_lp = ss.butter(
            N=4,
            Wn=lowpass_cutoff,
            btype="lowpass",
            fs=fs
        )
        syg_filtered = ss.filtfilt(b_lp, a_lp, syg_filtered, axis=0)
    
    
    
    # Preforimng notch
    if notch is not None:

        b,a = ss.iirnotch(notch, 5, fs)
        syg_filtered = ss.filtfilt(b,a, syg_filtered, axis=0)
        
    return pd.DataFrame.from_records(syg_filtered, 
                                     columns=data.columns,
                                     index=data.index)
