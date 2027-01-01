import os
import fun
import json
import argparse
import tifffile
import numpy as np
import pandas as pd
import scipy.signal as ss
import matplotlib.pyplot as plt

from scipy.ndimage import convolve1d 

def main():

    parser = argparse.ArgumentParser(description="Parser for cleaning of the tiff data for LTP")

    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--tag-path", type=str, required=True)
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--fs", type=int, default=512)

    args = parser.parse_args()

    with tifffile.TiffFile(args.data_path) as tif:
        raw_metadata = tif.pages[0].tags["ImageDescription"].value
        meta = json.loads(raw_metadata)

    tags = pd.read_csv(args.tag_path)

    data = tifffile.imread(args.data_path)

    # Filtering

    print("-----------------------------------")
    print("\t START FILTERING THE DATA")

    sos_low = ss.iirdesign(wp=30, ws=33, gpass=0.5, gstop=3, ftype="butter", output="sos", fs=args.fs)
    sos_high = ss.iirdesign(wp=0.5, ws=0.3, gpass=0.5, gstop=3, ftype="butter", output="sos", fs=args.fs)
    b,a = ss.iirnotch(50,0.5,512)
    
    
    data = ss.sosfilt(sos_low, data, axis=0)
    print("Low-pass: OK")
    data = ss.sosfilt(sos_high, data, axis=0)
    print("High-pass: OK")
    data = ss.filtfilt(b,a, data, axis=0)
    print("Notch: OK")
    print("-----------------------------------")
    
    # data *= 0.1 # Wygląda jakby wszystko było przeskalowane o x10 więc zmniejszam ten dane  



    print("\tSTART ARTEFACTS REMOVAL\n")
    times_of_targets = tags.loc[tags["is_target"]==True]["position"].to_numpy()
    samples_where_targets_begin = times_of_targets*args.fs
    samples_where_targets_begin = samples_where_targets_begin.astype(int)


    trimedData = fun.clean_artefacts_30s(data, samples_where_targets_begin, 500, args.fs)

    print("Finished artefact removal")
    print(f"\t -trimedData: {trimedData.shape}")
    print("-----------------------------------")


    ### Freqs analsysis
    print("\tSTART COMPUTING MOVING FFT\n")

    alpha_fft = fun.implement_fft(trimedData, 2, 1.6, [8,14], args.fs)
    ssvep_fft = fun.implement_fft(trimedData, 2, 1.6, [25], args.fs)
    
    alpha_fft = (alpha_fft[1:,:,:] + alpha_fft[:-1,:,:])/2
    ssvep_fft = (ssvep_fft[1:,:,:] + ssvep_fft[:-1,:,:])/2

    print("FFT computed")
    print(f"\t - Alpha: {alpha_fft.shape}")
    print(f"\t - SSVEP: {ssvep_fft.shape}")
    print("-----------------------------------")

    ### P300 analysis
    # tifffile.imwrite(
            # os.path.join(args.save_path, args.name + ".tiff"),
            # trimedData,
            # metadata = {
                # "calib" : meta["calib"],
                # "shape" : meta["shape"],
                # "dtype" : meta["dtype"],
                # }
    # )


if __name__ == "__main__":
    main()