# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Aditya Arie Nugraha
"""Checks of the arguments."""

import math

import numpy as np

from .image_sources import SURFACES
from .poses import float64

MIN_DISTANCE = 0.05  # Smallest distance between a source and a sensor in m, as in Roomsim.


def check(condition, message):
    """Raise an error if the condition is false."""
    if not condition:
        raise ValueError(message)


def check_version(same_as):
    """Raise an error if the argument same_as has no valid value."""
    valid = same_as in (None, "matlab", "python2020")
    check(valid, f'same_as must be None, "matlab", or "python2020", not {same_as!r}.')


def check_vector(value, name):
    """Raise an error if an argument does not have 3 finite values."""
    value = float64(value)
    check(
        value.shape == (3,) and value.isfinite().all(),
        f"{name} must have the shape (3,) and only finite values.",
    )


def check_config(config, max_order):
    """Raise an error if a value in the configuration or max_order is not possible."""
    check_vector(config["room_size"], "room_size")
    check((float64(config["room_size"]) > 0).all(), "The room dimensions must be larger than 0.")
    check(len(config["sensors"]) > 0, "There must be one sensor or more.")
    for sensor in config["sensors"]:
        for key in ("sensor_xyz", "sensor_off"):
            check_vector(sensor[key], key)
    for name in ("Fs", "speed_of_sound", "humidity"):
        check(0 < config.get(name, 1) < math.inf, f"The value of {name} must be finite and larger than 0.")
    frequencies = np.asarray(config["F_abs"], dtype=float)
    check(frequencies.size > 0, "There must be one frequency or more in F_abs.")
    check(
        (np.diff(frequencies) > 0).all(),
        "The frequencies in F_abs must be in ascending order, without equal values.",
    )
    check(0 <= frequencies[0] <= config["Fs"] / 2, "The first frequency in F_abs must be from 0 to Fs / 2.")
    for surface in SURFACES:
        absorption = float64(config[surface]).detach()
        check(
            len(absorption) == len(frequencies), f"{surface} must have one value for each frequency in F_abs."
        )
        valid = ((absorption >= 0) & (absorption <= 1)).all()
        check(valid, f"The absorption coefficients in {surface} must be from 0 to 1.")
    valid = max_order is None or (max_order >= 0 and max_order % 1 == 0)
    check(valid, "max_order must be an integer and must not be negative.")


def check_path(path):
    """Raise an error if a value of a path is not finite, or if the times are not in ascending order."""
    for key in ("ptime", "px", "py", "pz", "pa", "pe", "pr"):
        check(float64(path[key]).isfinite().all(), f"The values of {key} must be finite.")
    check_time(path["ptime"], "ptime")


def check_time(time, name):
    """Raise an error if the instants are not in ascending order. Equal instants are possible."""
    check((np.diff(np.asarray(time, dtype=float)) >= 0).all(), f"{name} must be in ascending order.")


def check_positions(room_size, source_xyz, sensor_xyz):
    """Raise an error if a position is out of the room, or if a source is too near to a sensor."""
    tolerance = 1e-9  # For the rounding errors of the interpolation, in m.
    room_size, source_xyz, sensor_xyz = (
        float64(x).detach().numpy() for x in (room_size, source_xyz, sensor_xyz)
    )
    for name, xyz in (("source", source_xyz), ("sensors", sensor_xyz)):
        inside = ((xyz >= -tolerance) & (xyz <= room_size + tolerance)).all()
        check(inside, f"All the positions of the {name} must be in the room.")
    distance = np.sqrt(np.sum((source_xyz[:, None] - sensor_xyz) ** 2, axis=2)).min()
    check(
        distance >= MIN_DISTANCE - tolerance,
        f"The distance between the source and a sensor must be 5 cm or more, not {distance} m.",
    )
