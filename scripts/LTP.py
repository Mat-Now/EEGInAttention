import fun
import tifffile
import numpy as np
import pandas as pd
import scipy.signal as ss
import matplotlib.pyplot as plt


path_to_data = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/RAW/BADANY_1.tiff"
path_to_tags = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/TAGS/BADANY_1.csv"
fs = 512

tags = pd.read_csv(path_to_tags)

data = tifffile.imread(path_to_data)

# Filtering
sos_low = ss.iirdesign(wp=30, ws=33, gpass=0.5, gstop=3, ftype="butter", output="sos", fs=fs)
sos_high = ss.iirdesign(wp=0.5, ws=0.3, gpass=0.5, gstop=3, ftype="butter", output="sos", fs=fs)
b,a = ss.iirnotch(50,0.5,512)
data = ss.sosfilt(sos_low, data, axis=0)
data = ss.sosfilt(sos_high, data, axis=0)
data = ss.filtfilt(b,a, data, axis=0)
# data *= 0.1 # Wygląda jakby wszystko było przeskalowane o x10 więc zmniejszam ten dane  

times_of_targets = tags.loc[tags["is_target"]==True]["position"].to_numpy()
samples_where_targets_begin = times_of_targets*fs
samples_where_targets_begin = samples_where_targets_begin.astype(int)



# Triming
# trimedData, aceptedTags = fun.trimData(data, tags, fs, start_time=-4, end_time=0.8)
# 
# indexes_of_sweeps_with_artefacts_in_4s = fun.get_indexes_of_sweeps_with_artifacts(trimedData, threshold=300)
# indexes_of_sweeps_withouth_artefats_in_4s = np.setdiff1d(np.arange(0, trimedData.shape[-1]), indexes_of_sweeps_with_artefacts_in_4s)
# 
# mask = np.isin(indexes_of_targets, indexes_of_sweeps_withouth_artefats_in_4s)
# indexes_of_clean_targets = indexes_of_targets[mask]



"""Tu zaczyna się już funkcja"""




    




clean_artefacts_30s(trimedData, indexes_of_clean_targets, 90, fs)

print(trimedData.shape)
print(aceptedTags.head())
