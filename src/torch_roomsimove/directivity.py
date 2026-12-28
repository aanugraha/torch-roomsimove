# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Directivity patterns of the source and the sensors."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial import cKDTree

_DATA_DIR = Path(__file__).parent / "data"


@dataclass
class DirectionalResponses:
    """Impulse responses of a sensor for a set of directions (see measured_directivity).

    Attributes:
        index: Number of the response for each entry of a directivity table, of shape (181, 361).
        responses: Impulse responses, of shape (n_directions, n_taps).
        delay: Delay of the responses in samples.
    """

    index: torch.Tensor
    responses: torch.Tensor
    delay: int = 0


def measured_directivity(azimuth, elevation, responses, delay=0):
    """Return a sensor directivity from impulse responses, for example of a microphone on a head.

    The simulation rounds the direction of each image source to 1 degree, and uses the response of the
    nearest measured direction. The responses must have the sampling frequency of the simulation. The
    reference point of the measurement is the position of the sensor. The simulation adds the attenuation
    and the delay from the source to this point. The responses must thus not contain this attenuation. The
    argument delay gives the delay that they contain.

    Args:
        azimuth, elevation: Directions in degrees, relative to the axes of the sensor. Each has the
            shape (n_directions,). The azimuth of 90 degrees is on the left side.
        responses: Array of shape (n_directions, n_taps) that contains the impulse responses.
        delay: Index of the sample at which a sound arrives at the reference point. The first sample has
            the index 0. The simulation removes this delay.

    Returns:
        The value for "sensor_dir_str" in the sensor configuration.
    """
    responses = torch.as_tensor(responses, dtype=torch.float64, device="cpu")
    if responses.ndim != 2 or not len(azimuth) == len(elevation) == len(responses) > 0:
        raise ValueError(
            "The responses must have the shape (n_directions, n_taps), with one or more directions."
        )
    if not responses.isfinite().all():
        raise ValueError("The responses must be finite.")
    if delay not in range(responses.shape[1]):
        raise ValueError("The delay must be the index of a sample in the responses.")

    def unit_vectors(azimuth, elevation):
        azimuth, elevation = (np.deg2rad(np.asarray(x, dtype=float)) for x in (azimuth, elevation))
        front, side = np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth)
        return np.stack([front, side, np.sin(elevation)], axis=-1)

    grid = unit_vectors(np.arange(-180, 181), np.arange(-90, 91)[:, None] + np.zeros(361))
    _, index = cKDTree(unit_vectors(azimuth, elevation)).query(grid)
    return DirectionalResponses(torch.from_numpy(index), responses, int(delay))


def load_directivity(directivity):
    """Return the gains or the measured impulse responses of a directivity pattern.

    Args:
        directivity: "omnidirectional", "cardioid", the path of a MAT-file that contains the cell
            array S3D, an array of gains, or the output of measured_directivity.

    Returns:
        A DirectionalResponses object if the argument is one, or if the MAT-file contains impulse
        responses. In the other cases, a tensor of gains. The shape is (181, 361), or (n_frequencies,
        181, 361) for gains that change with the frequency. The frequencies are those of the absorption
        coefficients. The rows are the elevations from -90 to 90 degrees (0 degrees: z = 0). The columns
        are the azimuths from -180 to 180 degrees (0 degrees: x > 0 and y = 0).
    """
    if isinstance(directivity, (str, Path)):
        directivity = _read_directivity(str(directivity)).copy()
        if directivity.ndim == 3:  # Impulse responses.
            index = torch.arange(181 * 361).view(181, 361)
            return DirectionalResponses(index, torch.from_numpy(directivity).flatten(0, 1))
        return torch.from_numpy(directivity)
    if isinstance(directivity, DirectionalResponses):
        return directivity
    gains = torch.as_tensor(directivity, dtype=torch.float64, device="cpu")
    if gains.ndim not in (2, 3) or gains.shape[-2:] != (181, 361) or len(gains) == 0:
        raise ValueError(
            "The gains must have the shape (181, 361) or (n_frequencies, 181, 361), "
            f"not {tuple(gains.shape)}."
        )
    if not gains.isfinite().all():
        raise ValueError("The gains must be finite.")
    return gains


def first_order_directivity(ratio):
    """Return the gains ratio + (1 - ratio) * cos(angle to the front axis).

    Args:
        ratio: Omnidirectional part of the pattern, for example 1 (omnidirectional), 0.5 (cardioid),
            0.25 (hypercardioid), or 0 (figure of eight). A list with one value for each absorption
            frequency gives a pattern that changes with the frequency.

    Returns:
        Tensor of gains (see load_directivity). Unlike the pattern "cardioid" of Roomsimove, these
        gains depend on the azimuth and on the elevation.
    """
    ratio = torch.as_tensor(ratio, dtype=torch.float64)[..., None, None]
    elevation = torch.deg2rad(torch.arange(-90, 91, dtype=torch.float64))
    azimuth = torch.deg2rad(torch.arange(-180, 181, dtype=torch.float64))
    return ratio + (1 - ratio) * torch.outer(torch.cos(elevation), torch.cos(azimuth))


def stack_directivities(directivities):
    """Return the gains of a list of patterns, or None if all the gains are 1 and need no gradient.

    The shape is (n_patterns, n_tables, 181, 361). There is one table for each absorption frequency, or
    only one table if no pattern changes with the frequency.
    """
    gains = [load_directivity(directivity) for directivity in directivities]
    if any(isinstance(x, DirectionalResponses) for x in gains):
        raise ValueError("The source cannot have impulse responses. Only the sensors can have them.")
    gains = torch.stack(torch.broadcast_tensors(*(x if x.ndim == 3 else x[None] for x in gains)))
    return gains if gains.requires_grad or (gains != 1).any() else None


def _read_directivity(name):
    """Read the gains or the impulse responses from a MAT-file of the package or from the given path."""
    path = _DATA_DIR / f"{name}.mat"
    if not path.is_file():
        path = Path(name)
    if not path.is_file():
        raise FileNotFoundError(f"No directivity pattern and no file with the name {name!r}.")
    return _read_table(path.resolve(), path.stat().st_mtime_ns)


@cache
def _read_table(path, modification_time):
    """Read a MAT-file. The function reads the file again only if its modification time changes."""
    table = np.asarray(loadmat(path, squeeze_me=True)["S3D"])
    if table.dtype == object and table.ndim == 2:  # A cell array of gains or of impulse responses.
        cells = [np.atleast_1d(cell) for cell in table.flat]
        if any(cell.ndim > 1 for cell in cells):
            raise ValueError("Each cell must contain one gain or one impulse response, not a matrix.")
        n_taps = max(map(len, cells))
        # The shorter impulse responses get zeros at the end.
        cells = [np.pad(cell, (0, n_taps - len(cell))) for cell in cells]
        table = np.array(cells).reshape(*table.shape, n_taps).squeeze()
    if table.ndim > 3 or table.shape[:2] != (181, 361):
        raise ValueError(
            f"The table must have the shape (181, 361) or (181, 361, n_taps), not {table.shape}."
        )
    if table.size == 0 or table.dtype.kind not in "biuf" or not np.isfinite(table).all():
        raise ValueError("S3D must be a table or a two-dimensional cell array of finite real values.")
    return table.astype(float)
