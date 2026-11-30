import argparse 
import numpy as np
import pandas as pd

from loguru import logger

from pathlib import Path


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



def process_npy_file(data, args):

    fs = 512 # later add a config class that wil take this output 
    N_samples, N_channels, N_sweeps = data.shape #Get the basic properties of the loaded array 

    # Divide the data into ITI groups
    # the output of this part should be an array of shape (N, N_channesl, N_runs-K, K)
    # where K shall be the number of runs corresponding to proper ITI duration 
    
      
    if args.mode == "short":
        tk_s = 1.12 # time from the time 0 to end of the sweep
        t_a = 4 # time we look back on frome time 0 to look for artefacts

        n_k_s = tk_s * fs # samples from the time 0 to end of the sweep
        n_a = t_a * fs # samples we look back on frome time 0 to look for artefacts
        

    data_to_look_onot = data[-(n_a+n_k_s):-n_k_s, :,:] 

    indexes = detectc_sweeps_with_artifacts(data_to_look_onot)

    if indexes.size > 0:
        logger.info(f"We discovered {len(indexes)} artefacts")





def main():

    pareser = argparse.ArgumentParser()
    pareser.add_argument("--input", type=Path, required=True)
    pareser.add_argument("--input_csv", type=Path, required=True)
    pareser.add_argument("--mode", type=str, required=True)
    
    ## Input data to path do npy z np.array o shape (N, N_channels, N_runs) 
    args = pareser.parse_args()

    ## Open the data
    with open(args.input, "rb") as f:
        data = np.load(f)
    tags = pd.read_csv(args.input_csv) #Should have columns: "ITI" (one column based on which the correctance was assested and one to determine the t0 of each trial)


    indexes = process_npy_file(data, args)

    return indexes

if __name__ == "__main__":

    results = main()
        


        
            
            


            

        
        





    
    # Set the preprocessing mode:
    if args.mode == "long": 
        
        tk = 30 # time in seconds back to which one will check the occurances of the artefacts



    else: tk=4 