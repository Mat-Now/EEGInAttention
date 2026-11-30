import pytest
from utils.preprocessing import detectc_sweeps_with_artifacts, main, process_npy_file

import numpy as np

def test_true_positie_artifacts_detection():

    sec_where_artifact_exists_1 = 6 #counting form the begining of the sweep
    sec_where_artifact_exists_2 = 7 #counting form the begining of the sweep

    data = np.zeros((int((5.8+11.2)*512), 21, 100))
    data[sec_where_artifact_exists_1*512, :, ::50] = 90

    indexes = detectc_sweeps_with_artifacts(data)

    assert indexes.size == 2
    assert indexes.ndim == 1
    assert indexes[0] == 0
    assert indexes[1] == 50


