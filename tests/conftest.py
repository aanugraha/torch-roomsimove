# SPDX-License-Identifier: GPL-3.0-only
"""Shared configuration of the tests."""

import os

import numpy as np

from torch_roomsimove import rt60_to_absorption

# Device for the tests, for example "cuda". The default is the CPU.
DEVICE = os.environ.get("ROOMSIMOVE_DEVICE", "cpu")

SURFACES = ["Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2"]
SENSORS = [
    {"sensor_xyz": [2.0, 2.0, 1.4], "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"},
    {"sensor_xyz": [2.0, 1.0, 1.4], "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"},
    {"sensor_xyz": [2.0, 1.5, 1.4], "sensor_off": [-45, 0, 0], "sensor_dir_str": "cardioid"},
]


def make_config(rt60=0.08, fs=16000):
    """Return the example configuration of Roomsimove (room_sensor_config.txt)."""
    room_size = [4.45, 3.55, 2.5]
    absorption = np.around(rt60_to_absorption(room_size, rt60), 3)
    config = {
        "Fs": fs,
        "room_size": room_size,
        "F_abs": [125, 250, 500, 1000, 2000, 4000, 8000],
        "sensors": [sensor.copy() for sensor in SENSORS],
    }
    for surface in SURFACES:
        config[surface] = [absorption] * 7
    return config
