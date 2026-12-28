# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Impulse responses of a room for sensors that have an impulse response for each direction.

The Roomsimove code filters each image source with the response of its direction. This file first adds the
image sources of each direction, with their delays, the air absorption, and the reflection filters. It then
applies the responses of each sensor one time in the frequency domain. The sensors of one group use the
same sums (see poses.read_sensors).
"""

import torch

from .kernels_torch import SumByDirection, angles, image_paths, round_half

# Limit for the number of samples in one batch. It changes the results only by rounding errors.
MAX_SAMPLES = {"cpu": 2**22, "cuda": 2**26}


def filter_with_responses(constants, tensors, groups, taps, n_fft):
    """Sum the image sources, and apply the responses of the sensors.

    Args:
        constants, tensors: See kernels_torch.SumImageSources.
        groups: Impulse responses of the sensors (see poses.read_sensors).
        taps: See kernels_torch.SumByDirection.
        n_fft: FFT length.

    Returns:
        Dictionary with one tensor of shape (n_positions, n_fft) for each sensor of the groups.
    """
    n_positions, n_sensors = tensors[5].shape[:2]
    tensors = *tensors[:-1], None  # The gains of these sensors are 1.

    outputs = {}
    for group in groups:
        n_batch = max(1, MAX_SAMPLES[taps.device.type] // (len(group) * n_fft))
        channels = torch.arange(n_positions, device=taps.device) * n_sensors + min(group)
        table = group[min(group)].index.to(taps.device)
        images, directions = zip(
            *(_images_by_direction(constants, tensors, channel, table) for channel in channels[:, None]),
            strict=True,
        )
        used = torch.unique(torch.cat(directions))
        filters = [sensor.responses.to(used.device) for sensor in group.values()]
        # The empty sum connects the output to the inputs also if there is no audible image source.
        zero = sum(x[:0].sum() for x in (*tensors, *filters) if x is not None)
        spectra = zero + torch.zeros(len(group), n_fft // 2 + 1, dtype=torch.complex128, device=taps.device)
        spectra = [spectra] * n_positions
        for first in range(0, len(used), n_batch):
            batch = used[first : first + n_batch]
            # Matrices of shape (n_sensors, n_directions) for each frequency of the FFT.
            h = torch.stack([torch.fft.rfft(x[batch], n_fft) for x in filters])
            h = h.permute(2, 0, 1).contiguous()
            for p, channel in enumerate(channels[:, None]):
                selection = (directions[p] >= batch[0]) & (directions[p] <= batch[-1])
                numbers = torch.searchsorted(batch, directions[p][selection])
                shape = len(batch), n_fft
                x = SumByDirection.apply(
                    *(constants, taps, channel, images[p][selection], numbers, shape, *tensors)
                )
                spectra[p] = spectra[p] + (h @ torch.fft.rfft(x).T[..., None])[..., 0].T
        x = torch.fft.irfft(torch.stack(spectra), n_fft)
        for i, m in enumerate(group):
            outputs[m] = x[:, i]
    return outputs


@torch.no_grad()
def _images_by_direction(constants, tensors, channel, table):
    """Return the numbers of the audible image sources, and the numbers of their directions."""
    images = torch.arange(tensors[0].shape[1], device=table.device)
    path, _, integer_delay = image_paths(constants, tensors, channel, images)
    axes = tensors[6].flatten(0, 1)[channel]
    elevation, azimuth = (round_half(x[0], constants.ties_to_even).long() for x in angles(axes, path))
    keep = integer_delay[0] >= 0
    return images[keep], table[elevation + 90, azimuth + 180][keep]
