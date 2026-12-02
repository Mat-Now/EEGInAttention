import pytest
from py.utils.preprocessing import detectc_sweeps_with_artifacts, swap_artefacts_for_mean, main

import numpy as np


def test_swap_artefacts_for_mean():

    sec_where_artifact_exists_1 = 5
    data = np.zeros((int((5.8+11.2)*512), 21, 100))
    data[sec_where_artifact_exists_1*512, :, ::50] = 90

    data = swap_artefacts_for_mean(data)
    
    assert data[sec_where_artifact_exists_1*512, :, ::50] == 0
    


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

def test_true_negative_artifacts_detection():


    data = np.random.normal(0,1, int((5.8+11.2)*512)*21*100).reshape((int((5.8+11.2)*512), 21, 100))

    indexes = detectc_sweeps_with_artifacts(data)

    assert indexes.size == 0
    assert indexes.ndim == 1


def test_CLI_with_npy_file_short_file(tmp_path):

    fake_file = tmp_path / "test.npy"
    n_samples = int((6.8+1.2)*512)
    dummy_data = np.random.normal(0,1, n_samples*21*100).reshape((n_samples, 21, 100))
    dummy_data[5*512, :, ::50] = 120

    new_expected_size = n_samples*21*100 - 2*n_samples
    
    np.save(fake_file, dummy_data)

    csv_file = tmp_path / "events.csv"
    
    csv_content = (
        "trial_id,trial_type,iti_frames,hit\n"
        "1,target,9,1\n"
        "2,target,11,0\n"
        "3,target,7,1\n"
    )
    csv_file.write_text(csv_content, encoding="utf-8")

    results = main(["--input", str(fake_file), "--input_csv", str(csv_file), "--mode", str("short")])


    assert results.ndim == 3
    assert results.shape == (n_samples, 21, 98)
