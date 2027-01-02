from __future__ import annotations

import os
import sys
import argparse
import tifffile
import pandas as pd

from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.load_utils import parse_calibration_params, parse_tag_xml, read_obci_raw, read_psychopy_csv
from utils.load_processing_utils import apply_calibration, apply_montage



def main(argv: List[str] | None = None) -> None:

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--montage", nargs="+", type=str, required=True)
    args = parser.parse_args(argv)

    out_data_path = os.path.join("scripts", "data", "RAW")
    out_tags_path = os.path.join("scripts", "data", "TAGS")

    os.makedirs(out_data_path, exist_ok=True)
    os.makedirs(out_tags_path, exist_ok=True)

    xml_path = os.path.join(args.path, args.name+".obci.xml")

    # 1. Odczyt surowych danych i metadanych
    df = read_obci_raw(os.path.join(args.path, args.name))
    calib = parse_calibration_params(xml_path)
    tags_xml = parse_tag_xml(os.path.join(args.path, args.name+".obci.tag"))

    tags_pshychopy = read_psychopy_csv(os.path.join(args.path, args.name+".csv"))

    tags = pd.merge(tags_xml, tags_pshychopy, left_index=True, right_index=True)

    # 2. Liniowy potok przetwarzania
    df = apply_calibration(df, calib)
    df = apply_montage(df, args.montage)
    
    ## Bez filtrowania - to każdy musi zrobić po swojemu
    # df = filter_signal(
        # df,
        # fs=fs,
        # highpass=cfg.get("highpass_cutoff"),
        # lowpass=cfg.get("lowpass_cutoff"),
        # notch=cfg.get("notch_value") if cfg.get("notch") else None,
    # )

    # 3. Zapis plików 
    
    ## Sprawdzenie czy foldery do zapsiu istnieją. Jeśli nie tworzy te foldery
    

    data = df.to_numpy()
    tifffile.imwrite(
        os.path.join(out_data_path, args.name + ".tiff"),
        data,
        metadata = {
            "calib" : list(calib),
            "shape" : tuple(data.shape),
            "dtype" : str(data.dtype),
            }
        )
    
    tags.to_csv(os.path.join(out_tags_path, args.name + ".csv"))


if __name__ == "__main__":
    main()