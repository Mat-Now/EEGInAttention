import argparse 
import numpy as np
import pandas as pd
import math

from pathlib import Path
from loguru import logger
from typing import List, Optional

"""
Usunąć tą podmiankę z średniej na nan

"""


def detectc_sweeps_with_artifacts(data_to_look_onot : np.ndarray): 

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


def swap_artefacts_for_mean(data : np.array,
                            window_size_samples : int = 10,
                            threshold : float = 90
                            ):

    indexes_to_swap = np.argwhere(np.abs(data)>=threshold)
    
    start_indexes_to_calculate_mean = indexes_to_swap[0,:,:] - window_size_samples
    end_indexes_to_calculate_mean = indexes_to_swap[0,:,:] + window_size_samples

    data[indexes_to_swap] = np.mean(data[
        start_indexes_to_calculate_mean: end_indexes_to_calculate_mean, :, :
    ], axis=0)


    return data



def main(argv: Optional[List[str]] = None):


    pareser = argparse.ArgumentParser()
    pareser.add_argument("--input", type=Path, required=True)
    pareser.add_argument("--input_csv", type=Path, required=True)
    pareser.add_argument("--mode", type=str, required=True)
    
    ## Input data to path do npy z np.array o shape (N, N_channels, N_runs) 
    args = pareser.parse_args(argv)

    ## Open the data
    with open(args.input, "rb") as f:
        data = np.load(f)

    tags = pd.read_csv(args.input_csv) #Should have columns: "ITI" (one column based on which the correctance was assested and one to determine the t0 of each trial)
    
    ind_120 = np.where(data==120)
    
    fs = 512 # later add a config class that wil take this output     
      
    if args.mode == "short":
        tk_s = 1.12 # time from the time 0 to end of the sweep
        t_a = 4 # time we look back on frome time 0 to look for artefacts

        n_k_s = math.ceil(tk_s * fs) # samples from the time 0 to end of the sweep
        n_a =  math.ceil(t_a * fs) # samples we look back on frome time 0 to look for artefacts
    
        data_to_look_onot = data[-int(n_a+n_k_s):-int(n_k_s), :,:] 
        indexes = detectc_sweeps_with_artifacts(data_to_look_onot) 

        output_data = np.delete(data, indexes, axis=2)

        return output_data

    if args.mode == "long":
         
        tk_s = 1.12 # time from the time 0 to end of the sweep
        t_a = 4 # time we look back on frome time 0 to look for artefacts

        n_k_s = math.ceil(tk_s * fs) # samples from the time 0 to end of the sweep
        n_a =  math.ceil(t_a * fs) # samples we look back on frome time 0 to look for artefacts


    if indexes.size > 0:
        logger.info(f"We discovered {len(indexes)} artefacts")

    return indexes




if __name__ == "__main__":

    results = main()
        

