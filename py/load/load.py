from obci_readmanager.signal_processing.read_manager import ReadManager
import argparse
import json
from pathlib import Path
from py.utils.load_utils import parse_calibration_params, parse_tag_xml, read_obci_raw
from py.utils.processing_utils import apply_calibration, apply_montage, filter_signal


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-signal", type=Path, required=True)
    parser.add_argument("--out-tags", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    xml_path = Path(f"{args.project}.obci.xml")

    # 1. Odczyt surowych danych i metadanych
    df, fs = read_obci_raw(args.project)
    calib = parse_calibration_params(xml_path)
    tags = parse_tag_xml(Path(f"{args.project}.obci.tag"))

    # 2. Liniowy potok przetwarzania (każdy krok łatwy do przetestowania osobno)
    df = apply_calibration(df, calib)
    df = apply_montage(df, cfg["montage"])
    df = filter_signal(
        df,
        fs=fs,
        highpass=cfg.get("highpass_cutoff"),
        lowpass=cfg.get("lowpass_cutoff"),
        notch=cfg.get("notch_value") if cfg.get("notch") else None,
    )

    # 3. Zapis do .feather (zachowuje nazwy kolumn i oś czasu)
    args.out_signal.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(names="time").to_feather(args.out_signal)
    tags.to_feather(args.out_tags)


if __name__ == "__main__":
    main()