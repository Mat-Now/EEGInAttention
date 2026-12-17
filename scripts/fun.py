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
