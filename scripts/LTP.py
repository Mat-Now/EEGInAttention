import numpy as np
import pandas as pd
import tifffile
import scipy.signal as ss
import fun

path_to_data = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/RAW/BADANY_1.tiff"
path_to_tags = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/TAGS/BADANY_1.csv"
fs = 512

tags = pd.read_csv(path_to_tags)

data = tifffile.imread(path_to_data)

sos = ss.iirdesign(wp=26, ws=27, gpass=0.5, gstop=3, ftype="butter", output="sos", fs=fs)
data = ss.sosfilt(sos, data, axis=0)

print(np.max(data))
print(np.mean(data))

trimedData, aceptedTags = fun.trimData(data, tags, fs, start_time=0.8, end_time=1)

indexes_of_sweeps_with_artefacts_in_4s = fun.get_indexes_of_sweeps_with_artifacts(trimedData, threshold=2000)

times_of_TP_events = tags.loc[tags["wynik"]=="TP"]["position"].to_numpy()
samples_of_TP_events = times_of_TP_events*fs
samples_of_TP_events = samples_of_TP_events.astype(int)

indexes_array = np.arange(0, samples_of_TP_events.shape[0])
indexes_of_sweeps_withouth_artefats_in_4s = np.setdiff1d(indexes_array, indexes_of_sweeps_with_artefacts_in_4s)


"""Tu zaczyna się już funkcja"""




print(trimedData.shape)
print(aceptedTags.head())
