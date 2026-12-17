import pandas as pd
import numpy as np
import argparse
import os

from pathlib import Path
from typing import List, Optional




def find_iti(is_target):

    cum_zeros = np.cumsum(~is_target)

    shifted_zeros = np.roll(cum_zeros, 1)
    shifted_zeros[0] = 0

    iti_at_targets = np.diff(shifted_zeros[is_target], prepend=0)

    iti_values_column = np.zeros_like(cum_zeros)
    iti_values_column[is_target] = iti_at_targets

    return iti_values_column 


def main(argv : Optional[List[str]] = None):

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sample", type=int, required=True)
    
    args = parser.parse_args(argv)
    
    df = pd.read_csv(args.input, usecols=["is_target","wynik"])

    wynik_map = {
        "poprawne_bez_reakcji": "TN",
        "trafienie": "TP",
        "target_bez_reakcji": "FN",
        "falszywy_alarm": "FP",
    }
    df["wynik"] = df["wynik"].replace(wynik_map)

    is_target = df["is_target"].to_numpy().astype(bool)

    df["iti"] = find_iti(is_target)

    path = os.path.join("scripts", "data", "TAGS_PSYCHOPY") 
    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, args.name + ".csv"))
    


if __name__ == "__main__":

    results = main()
