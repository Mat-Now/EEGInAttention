import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


import numpy as np
import pytest
from scripts.fun import compute_erp

def test_ksztalt_wyniku():
    epochs = np.zeros((10, 1000, 3))
    amp = compute_erp(epochs, (0, 100), "P", t0=-100)
    assert amp.shape == (1, 3)