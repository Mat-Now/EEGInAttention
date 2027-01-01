import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np

from obci_readmanager.signal_processing.read_manager import ReadManager

def _find_iti(is_target):

    cum_zeros = np.cumsum(~is_target)

    shifted_zeros = np.roll(cum_zeros, 1)
    shifted_zeros[0] = 0

    iti_at_targets = np.diff(shifted_zeros[is_target], prepend=0)

    iti_values_column = np.zeros_like(cum_zeros)
    iti_values_column[is_target] = iti_at_targets

    return iti_values_column 



def read_psychopy_csv(path_to_csv):
    df = pd.read_csv(path_to_csv, usecols=["is_target","wynik"])
    df.dropna(inplace=True)

    wynik_map = {
        "poprawne_bez_reakcji": "TN",
        "trafienie": "TP",
        "target_bez_reakcji": "FN",
        "falszywy_alarm": "FP",
    }
    df["wynik"] = df["wynik"].replace(wynik_map)

    is_target = df["is_target"].to_numpy().astype(bool)

    df["iti"] = _find_iti(is_target)

    return df


def read_obci_raw(project_name : str):

        file_paths = [project_name + file for file in [".obci.xml", ".obci.raw", ".obci.tag"]] 
        mgr = ReadManager(file_paths[0], file_paths[1], file_paths[2])

        channels_names = mgr.get_param("channels_names")
        syg = mgr.get_samples()

        data = pd.DataFrame.from_records(syg.T, columns=channels_names)
        
        return data



def parse_tag_xml(xml_path: str) -> pd.DataFrame:

    """Wczytuje plik XML z tagami i zwraca pd.DataFrame z kolumnami 'name' i 'position'.

    Index obiektu odpowiada kolejnym tagom w pliku.
    """

    # Wczytanie pliku XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    data = []

    # Znalezienie wszystkich elementów <tag> w strukturze pliku
    for tag in root.findall(".//tag"):
        name = tag.get("name")
        position = tag.get("position")

        # Konwersja rzutująca position na float (jeśli atrybut istnieje)
        position_val = float(position) if position is not None else None

        data.append({"name": name, "position": position_val})

    # Utworzenie DataFrame (domyślnie indeksem są kolejne liczby od 0)
    df = pd.DataFrame(data)

    return df



def parse_calibration_params(xml_path: str) -> pd.DataFrame:
    """Wczytuje plik XML nagłówka EEG i zwraca DataFrame z kolumnami 'gain' oraz 'offset'.

    Indeksem są etykiety poszczególnych kanałów.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    namespaces = {"rs": "http://signalml.org/rawsignal"}

    # Wyciąganie etykiet kanałów
    labels = [
        label.text
        for label in root.findall(".//rs:channelLabels/rs:label", namespaces)
    ]

    # Wyciąganie wartości calibrationGain
    gains = [
        float(param.text)
        for param in root.findall(
            ".//rs:calibrationGain/rs:calibrationParam", namespaces
        )
    ]

    # Wyciąganie wartości calibrationOffset
    offsets = [
        float(param.text)
        for param in root.findall(
            ".//rs:calibrationOffset/rs:calibrationParam", namespaces
        )
    ]

    # Tworzenie DataFrame z indeksem ułożonym z etykiet kanałów
    df = pd.DataFrame({"gain": gains, "offset": offsets}, index=labels)

    return df
