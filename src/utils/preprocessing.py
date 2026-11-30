import argparse 
import numpy as np
import pandas as pd

from pathlib import Path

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

    N_samples, N_channels, N_sweeps = data.shape #Get the basic properties of the loaded array 
    tags = pd.read_csv(args.input_csv) #Should have columns: "ITI" (one column based on which the correctance was assested and one to determine the t0 of each trial)

    # Divide the data into ITI groups
    # the output of this part should be an array of shape (N, N_channesl, N_runs-K, K)
    # where K shall be the number of runs corresponding to proper ITI duration 

    if tags["ITI"].dtype != int: # The values of tags["ITI"] shall be int
        raise ValueError(f"ITI values in tags should be intiger. Got: {tags["ITI"].dtype}")
    
    iti_durations_unique_values = np.unique(tags["ITI"].to_numpy()) # Extrac all unique values of ITI

    data_of_different_ITI_inverals = []
    indexes_coresponding_to_ITI_value = {} # str ITI values as keys and numpy arrays represneing indexes as values 

    ## Extract the sweeps that correspond to specific ITI value 
    for iti_duration in iti_durations_unique_values:  

        idx = tags.loc[tags["ITI"] == iti_duration, "ITI"].index.to_numpy()
        indexes_coresponding_to_ITI_value[str(iti_duration)] = idx

        data_of_different_ITI_inverals.append(data[:,:,idx])


    ## Check what is the smallest correct K value across diffrent ITI durations
    N_different_ITI_intervals = len(data_of_different_ITI_inverals)
    K = np.min([len(data_ITI_chunk) for data_ITI_chunk in data_of_different_ITI_inverals])
    
    if K<20: # that condition is yet to be validated
        raise ValueError(f"The minimum correct number of ITI chunks is lowerr then 20")
    
    ## Concating the data into the (N, N_channels, N_sweeps-K, K) arrays
    data_of_different_ITI_inverals_K_long = [data[:,:,:K] for data in data_of_different_ITI_inverals] 
    data_concated = np.concatenate(data_of_different_ITI_inverals_K_long, axis=4)

    # Clearing the data out of the artifacts that exeeceds the 90uV 
    N_sampels, N_channels, N_sweeps, N_iti_paradigms = data_concated.shape
    
    for i in range(N_sweeps):

        





    
    # Set the preprocessing mode:
    if args.mode == "long": 
        
        tk = 30 # time in seconds back to which one will check the occurances of the artefacts



    else: tk=4 