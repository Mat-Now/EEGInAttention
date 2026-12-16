import argparse
import json
from pathlib import Path
import sys
import tifffile

from obci_readmanager.signal_processing.read_manager import ReadManager
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from py.utils.load_utils import parse_calibration_params, parse_tag_xml, read_obci_raw
from py.utils.load_processing_utils import apply_calibration, apply_montage



def main(argv: list[str] | None = None) -> None:

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--montage", nargs="+", type=str, required=True)
    parser.add_argument("--out-signal", type=Path, required=True)
    parser.add_argument("--out-tags", type=Path, required=True)
    args = parser.parse_args(argv)

    xml_path = Path(f"{args.project}.obci.xml")

    # 1. Odczyt surowych danych i metadanych
    df, fs = read_obci_raw(args.path)
    calib = parse_calibration_params(xml_path)
    tags = parse_tag_xml(Path(f"{args.path}.obci.tag"))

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
    args.out_signal.parent.mkdir(parents=True, exist_ok=True)
    args.out_tags.parent.mkdir(parents=True, exist_ok=True)

    data = df.to_numpy()
    tifffile.imwrite(
        args.out_signal,
        data,
        metadata = {
            "fs" : float(fs),
            "calib" : list(calib),
            "shape" : int(data.shape),
            "dtype" : int(data.dtype),
            }
        )
    
    tags.to_csv(args.out_tags)


if __name__ == "__main__":
    main()