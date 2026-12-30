import numpy as np
import pandas as pd
import tifffile

import fun

path_to_data = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/RAW/participant_1.tiff"
path_to_tags = "/home/mateusz/MyFolder/Studia/Pracowania_EEG/Projekt/scripts/data/TAGS/participant_1.csv"
fs = 512

tags = pd.read_csv(path_to_tags)

data = tifffile.imread(path_to_data)

print(data.shape)
print(tags.shape)

trimedData, aceptedTags = fun.trimData(data, tags, fs, start_time=0.8, end_time=1)

print(trimedData.shape)
print(aceptedTags.head())
