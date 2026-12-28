# SPDX-License-Identifier: GPL-3.0-only
"""Tests against the outputs of the original code (Roomsimove 1.4).

data/matlab_reference.npz contains outputs of roomsimove_single.m and roomsimove.m in MATLAB. The room
and the sensors are those of the example of Roomsimove (room_sensor_config.txt). The path is the path
of the example (source_config.txt) with one more movement. For this path, the file contains the
impulse responses at 5 of the 104 sampling instants.

data/octave_reference.npz contains outputs of the same functions in GNU Octave for a cardioid source and
absorption that changes with the surface and the frequency. There are two random configurations for
roomsimove_single.m (16 kHz and 44.1 kHz). For roomsimove.m, there is a short path with rotations. In one
more configuration, two of the sensors have random impulse responses for each direction.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import DEVICE, make_config
from numpy.testing import assert_allclose
from scipy.io import loadmat, savemat

from torch_roomsimove import roomsimove, roomsimove_apply, roomsimove_single

DATA_DIR = Path(__file__).parent / "data"
MATLAB = np.load(DATA_DIR / "matlab_reference.npz")
OCTAVE = np.load(DATA_DIR / "octave_reference.npz")
SOURCE_CONFIG = {
    "ptime": [0, 2.5, 5.1, 10, 13, 15],
    "px": [2.6, 2.6, 2.1, 2.1, 2.1, 2.1],
    "py": [0.7, 0.7, 0.7, 0.7, 1.2, 1.2],
    "pz": [1.6] * 6,
    "pa": [0] * 6,
    "pe": [0] * 6,
    "pr": [0] * 6,
    "pd": "omnidirectional",
}


def test_static_source():
    h = roomsimove_single(make_config(), [2.6, 0.7, 1.6], device=DEVICE, same_as="matlab").cpu()
    assert h.shape == MATLAB["h_static"].shape
    assert_allclose(h, MATLAB["h_static"], rtol=0, atol=1e-12)


def test_moving_source():
    time, h = roomsimove(make_config(), SOURCE_CONFIG, fs=16000, device=DEVICE, same_as="matlab")
    assert h.shape == (1279, 3, 104)
    assert_allclose(time.cpu(), MATLAB["time"], rtol=0, atol=1e-12)
    assert_allclose(h[:, :, MATLAB["instant_index"]].cpu(), MATLAB["h_moving"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", [0, 1])
def test_random_configuration(case):
    config = json.loads(str(OCTAVE[f"config_{case}"]))
    h = roomsimove_single(**config, device=DEVICE, same_as="matlab").cpu()
    assert h.shape == OCTAVE[f"h_{case}"].shape
    assert_allclose(h, OCTAVE[f"h_{case}"], rtol=0, atol=1e-12)


def test_sensors_with_impulse_responses(tmp_path):
    rng = np.random.RandomState(0)
    for n_taps, name in ((4, "ir1"), (7, "ir2")):
        table = np.empty((181, 361), dtype=object)
        for entry, response in zip(np.ndindex(181, 361), rng.randn(181 * 361, n_taps), strict=True):
            table[entry] = response[:, None]
        savemat(tmp_path / f"{name}.mat", {"S3D": table})
    config = json.loads(str(OCTAVE["config_responses"]))
    for sensor in config["room_sensor_config"]["sensors"][1:]:
        sensor["sensor_dir_str"] = tmp_path / f"{sensor['sensor_dir_str']}.mat"
    h = roomsimove_single(**config, device=DEVICE, same_as="matlab").cpu()
    assert_allclose(h, OCTAVE["h_responses"], rtol=0, atol=1e-12)


def test_moving_source_with_directivity():
    config = json.loads(str(OCTAVE["config_moving"]))
    time, h = roomsimove(**config, device=DEVICE, same_as="matlab")
    assert h.shape == OCTAVE["h_moving"].shape
    assert_allclose(time.cpu(), OCTAVE["time_moving"], rtol=0, atol=1e-12)
    assert_allclose(h.cpu(), OCTAVE["h_moving"], rtol=0, atol=1e-12)


@pytest.mark.skipif(
    "ROOMSIMOVE_MATLAB_DIR" not in os.environ,
    reason="needs the MATLAB workspaces reverberated.mat and moving_reverberated.mat",
)
def test_filtered_signals():
    # The workspaces contain a speech signal s, x = fftfilt(H, s), and x = roomsimove_apply(time, HH,
    # s, fs). They are not in the repository.
    directory = Path(os.environ["ROOMSIMOVE_MATLAB_DIR"])
    static, moving = loadmat(directory / "reverberated.mat"), loadmat(directory / "moving_reverberated.mat")
    signal, fs = static["s"].ravel(), static["fs"].item()
    h = torch.tensor(static["H"], device=DEVICE)
    x = roomsimove_apply([0, len(signal) / fs], torch.stack([h, h], dim=-1), signal, fs)
    assert_allclose(x.cpu(), static["x"], rtol=0, atol=1e-12)
    h = torch.tensor(moving["HH"], device=DEVICE)
    x = roomsimove_apply(moving["time"].ravel(), h, signal, fs)
    assert_allclose(x.cpu(), moving["x"], rtol=0, atol=1e-12)
