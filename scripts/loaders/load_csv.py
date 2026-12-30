import pandas as pd
import numpy as np
import argparse
import os

from pathlib import Path
from typing import List, Optional





def main(argv : Optional[List[str]] = None):

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--input", type=Path, required=True)
    # parser.add_argument("--sample", type=int, required=True)
    
    args = parser.parse_args(argv)
    

    path = os.path.join("scripts", "data", "TAGS_PSYCHOPY") 
    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, args.name + ".csv"))
    


if __name__ == "__main__":

    results = main()
