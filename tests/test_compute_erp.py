import numpy as np
import pytest
from scripts.erp_utils import compute_erp

def test_ksztalt_wyniku():
    epochs = np.zeros((10, 1000, 3))
    amp = compute_erp(epochs, (0, 100), "P", t0=-100)
    assert amp.shape == (1, 3)