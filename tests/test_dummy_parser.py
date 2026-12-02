import py.utils.eegparser as ep
import matplotlib.pyplot as plt
import scipy.signal as ss
import numpy as np

import pytest

@pytest.mark.long
def test_dummy_parser_data_output():

    reader = ep.DummyParser("src/config.json")
    data = reader.read()

    f, Pxx = ss.periodogram(data.to_numpy(), axis=0, fs=512)

    for col in range(Pxx.shape[1]):

        indexes = np.argwhere(Pxx[:,col]>0.1)
        found_freqs = np.sort(f[indexes])

        assert found_freqs[0] == 5
        assert found_freqs[1] == 10
        assert found_freqs[2] == 15
        assert found_freqs[3] == 25
        assert found_freqs[4] == 50