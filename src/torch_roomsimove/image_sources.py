# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Impulse responses of a shoebox room with the image source method.

The impulse response of one image source for one sensor is a sum over the absorption frequencies f:

    weight * gain[f] * exp(-decay[f] * delay) * (reflection filter of f, with a delay of `delay`).

The weight is the distance attenuation. The gain contains the reflection coefficients and the
directivity gains. The delay in samples is an integer n plus a fraction d. The taps of the filter for
the delay d are polynomials in 2 * d (see filters.delay_filters). The sum over the image sources is
thus a function of the moments

    moments[f, k, n] = sum of weight * gain[f] * (2 * d) ** k over the image sources with integer n.

The computation has three steps:

1. Add each image source to the moments.
2. Apply the delay filters and the air absorption to the moments.
3. Apply the reflection filters in the frequency domain.

The compiled code in kernels_cuda (Triton) or kernels_cpu (Numba) does the steps 1 and 2. The code in
kernels_torch computes the gradients. For sensors with impulse responses, see responses.
"""

import math

import numpy as np
import torch
from scipy.fft import next_fast_len
from scipy.signal import fftconvolve

from .filters import DELAY_FILTER_ORDER, N_POWERS, delay_filters, high_pass, reflection_filters
from .kernels_torch import Constants, SumImageSources, audible
from .poses import float64
from .responses import filter_with_responses

SPEED_OF_SOUND = 343.0  # Default in m/s, for a temperature of 20 degrees Celsius.
HUMIDITY = 40.0  # Default relative humidity in %.
SURFACES = ("Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2")
MAX_MOMENTS = 2**26  # Limit for one batch. It changes the results only by rounding errors.


def impulse_responses(config, source, sensors, device, same_as=None, max_order=None, filter_length=0):
    """Compute the room impulse responses for one or more positions of the source and the sensors.

    Args:
        config, device, max_order: See simulation.roomsimove_single. The function does not use
            config["sensors"].
        source: Tuple (coordinates, axes, gains). The tensors have the shapes (n_positions, 3) and
            (n_positions, 3, 3). The gains are a tensor or None (see directivity.stack_directivities).
        sensors: The same for the sensors, with the shapes (n_positions, n_sensors, 3),
            (n_positions, n_sensors, 3, 3), and (n_sensors, n_tables, 181, 361). The last element of the
            tuple contains the impulse responses (see poses.read_sensors).
        same_as: "matlab" selects the image sources of the MATLAB code. They all have the orientation of
            the source, and the reverberation time limits their number. The directivity gains are the
            nearest entries of the table. "python2020" selects the same, but with the rounding of NumPy
            and with negative zeros in the direction of the source (see kernels_cpu.sum_image_sources).
            By default, a reflection mirrors the orientation of the source. The default version also uses
            all the image sources in the filter length, and it interpolates the directivity gains.
        filter_length: Smallest filter length in samples.

    Returns:
        Tensor of shape (filter_length, n_sensors, n_positions).
    """
    device = torch.device(device or "cpu")
    if device.type == "cuda":
        from . import kernels_cuda as kernels
    else:
        from . import kernels_cpu as kernels

    def tensor(data, dtype=torch.float64):
        return torch.as_tensor(data, dtype=dtype).to(device, non_blocking=True)

    fs = float(config["Fs"])
    speed_of_sound = float(config.get("speed_of_sound", SPEED_OF_SOUND))
    humidity = float(config.get("humidity", HUMIDITY))
    samples_per_meter = fs / speed_of_sound
    room_size = float64(config["room_size"])
    frequencies, absorption, numbers = _absorption(config)
    # Air absorption. Roomsimove has the constant 6.875e-4 for a relative humidity of 40 %.
    m_air = 6.875e-4 * (HUMIDITY / humidity) * (frequencies / 1000) ** 1.7
    source_xyz, source_axes, source_gains = source
    sensor_xyz, sensor_axes, sensor_gains, groups = sensors
    responses = {m: x for group in groups for m, x in group.items()}
    n_sensors = sensor_xyz.shape[1]

    # The filter length and the number of image sources have no gradient.
    size, source_points, sensor_points = (x.detach().numpy() for x in (room_size, source_xyz, sensor_xyz))
    reverberation = _reverberation_length(size, absorption.detach().numpy(), m_air, speed_of_sound, fs)
    direct_path = np.sqrt(np.sum((source_points[:, None] - sensor_points) ** 2, axis=2)).max()
    filter_length = int(max(filter_length, reverberation, np.ceil(samples_per_meter * direct_path) + 200))
    longest_path = (filter_length if same_as is None else reverberation) / samples_per_meter
    orders = np.ceil(longest_path / (2 * size)).astype(int)
    if max_order is not None:
        orders = np.minimum(orders, (int(max_order) + 1) // 2)

    # Filters. The output starts after `padding` samples.
    ties_to_even = same_as == "python2020"
    basis = reflection_filters(frequencies, fs / 2, ties_to_even)
    padding = math.ceil((basis.shape[1] + DELAY_FILTER_ORDER) / 2) - 1
    # The larger delays have no effect on the output.
    n_delays = filter_length + padding + max((x.delay for x in responses.values()), default=0)
    n_samples = n_delays + DELAY_FILTER_ORDER
    n_taps = max((x.responses.shape[1] for x in responses.values()), default=1)
    n_fft = next_fast_len(n_samples + basis.shape[1] + n_taps - 2, real=True)
    # Peak of the reflection filter of an image source with gains of 1. The gains are not negative.
    # The peak is thus at the center of the filter.
    center = tensor(basis[:, basis.shape[1] // 2])
    decay = 0.5 * m_air / samples_per_meter  # Air absorption for a path of one sample.
    taps = delay_filters(decay)
    # For the sensors with impulse responses, the taps also contain the reflection filters.
    image_taps = tensor(fftconvolve(taps, basis[:, None], axes=2)) if groups else None
    # The kernels apply the air absorption after the delay filters. The factor of a tap t compensates the
    # absorption on the path of t samples.
    taps *= np.exp(decay[:, None, None] * np.arange(DELAY_FILTER_ORDER + 1))
    if len(responses) < n_sensors:
        basis = torch.fft.rfft(tensor(basis), n_fft)
    decay = torch.exp(-tensor(decay)[:, None] * torch.arange(n_samples, device=device))
    peak = center, tensor(0.5 * m_air)

    # The absorption frequencies with equal reflection coefficients are one band, if no directivity has a
    # table for each frequency and the absorption needs no gradient.
    reflection, band = torch.sqrt(1 - absorption), np.arange(len(frequencies))
    n_tables = {x.shape[1] for x in (source_gains, sensor_gains) if x is not None} - {1}
    if n_tables:
        if n_tables != {len(config["F_abs"])}:
            raise ValueError("The directivity gains must have one table for each frequency in F_abs.")
        source_gains, sensor_gains = (
            x if x is None else x.expand(-1, len(config["F_abs"]), -1, -1)[:, numbers]
            for x in (source_gains, sensor_gains)
        )
    elif not reflection.requires_grad:
        reflection, band = np.unique(reflection.numpy(), axis=1, return_inverse=True)
        reflection = torch.from_numpy(reflection)
    band = tensor(band.ravel(), torch.int32)
    source_gains, sensor_gains = (x if x is None else tensor(x) for x in (source_gains, sensor_gains))

    offsets, signs, gains, keep = _image_sources(room_size, reflection, band, orders, max_order, tensor)

    # A channel is one source position and one sensor.
    max_channels = MAX_MOMENTS // (n_delays * reflection.shape[1] * N_POWERS)
    step = max(1, max_channels // n_sensors)
    source_xyz, source_axes, sensor_xyz, sensor_axes = (
        tensor(x) for x in (source_xyz, source_axes, sensor_xyz, sensor_axes)
    )
    outputs = []
    for first in range(0, len(source_xyz), step):
        batch = slice(first, first + step)
        limits = _distance_limits(offsets, signs, source_points[batch], sensor_points[batch], tensor)
        images, n_certain = _select(gains, keep, limits, filter_length, samples_per_meter, peak, band)
        constants = Constants(
            signs=_at(signs, images),
            n_certain=n_certain,
            samples_per_meter=tensor([samples_per_meter]),
            peak=peak,
            band=band,
            corrected=same_as is None,
            ties_to_even=ties_to_even,
            filter_length=filter_length,
            taps=tensor(taps),
            decay=decay,
        )
        tensors = (
            *(_at(offsets, images), _at(gains, images).prod(dim=0).T.contiguous()),
            *(source_xyz[batch], source_axes[batch], source_gains),
            *(sensor_xyz[batch], sensor_axes[batch], sensor_gains),
        )
        channels = {}
        if len(responses) < n_sensors:
            x = SumImageSources.apply(kernels, constants, *tensors)
            x = torch.fft.irfft((torch.fft.rfft(x, n_fft) * basis).sum(dim=1), n_fft)
            x = x[:, padding : padding + filter_length].unflatten(0, (-1, n_sensors))
            channels = dict(enumerate(x.unbind(dim=1)))
        for m, x in filter_with_responses(constants, tensors, groups, image_taps, n_fft).items():
            start = padding + responses[m].delay
            channels[m] = x[:, start : start + filter_length]
        outputs.append(torch.stack([channels[m] for m in range(n_sensors)], dim=1))
    return high_pass(torch.cat(outputs), fs).permute(2, 1, 0)


def _image_sources(room_size, reflection, band, orders, max_order, tensor):
    """Return the image sources on each axis.

    On each axis, the coordinates of the image sources are offset + sign * coordinate of the source.

    Args:
        room_size: Room dimensions.
        reflection: Reflection coefficients, of shape (6, n_bands).
        band: Index of the reflection coefficients for each frequency.
        orders: Largest index of an image source on each axis.
        max_order: Largest number of reflections, or None.
        tensor: Function that moves an array to the device.

    Returns:
        A tuple (offsets, signs, gains, keep). The first three are lists with one tensor for each axis.
        The last one has one value for each image source of the room. It is False if the image source has
        too many reflections, or if its gains are too small.
    """
    offsets, signs, gains, n_reflections = [], [], [], []
    for axis, order in enumerate(orders.tolist()):
        cell = torch.arange(-order, order + 1)
        offsets.append(tensor(2 * room_size[axis] * cell.repeat(2)))
        signs.append(tensor(torch.tensor([1, -1]).repeat_interleave(len(cell))))
        # Numbers of reflections on the two surfaces.
        numbers = torch.stack([torch.cat([cell, cell - 1]).abs(), cell.abs().repeat(2)])
        if max_order is not None:
            n_reflections.append(tensor(numbers.sum(dim=0), torch.int64))
        first, second = reflection[2 * axis : 2 * axis + 2, None] ** numbers[..., None]
        gains.append(tensor(first * second))
    # Keep the image sources with a sum of gains of 1e-6 (-120 dB) or more.
    total = torch.einsum("xf,yf,zf->xyz", *(axis_gains.detach()[:, band] for axis_gains in gains))
    keep = total >= 1e-6
    if max_order is not None:
        x, y, z = n_reflections
        keep &= x[:, None, None] + y[:, None] + z <= max_order
    return offsets, signs, gains, keep


@torch.no_grad()
def _select(gains, keep, limits, filter_length, samples_per_meter, peak, band):
    """Return the image sources that can have an effect on the output for a set of positions.

    Args:
        gains, keep: See _image_sources.
        limits: See _distance_limits.
        filter_length: Filter length in samples.
        samples_per_meter: Number of samples for a path of 1 m.
        peak, band: See kernels_cpu.sum_image_sources.

    Returns:
        A tuple (images, n_certain). The first element contains the three indices of each image source, of
        shape (3, n_images). The first `n_certain` image sources are within the limits of the distance and
        the level for all the channels. The other ones need a test for each channel.
    """
    x, y, z = (nearest for nearest, _ in limits)
    near = x[:, None, None] + y[:, None] + z <= (filter_length / samples_per_meter) ** 2
    images = torch.nonzero(near & keep).T
    nearest, farthest = (_at(squares, images).sum(dim=0).sqrt_() for squares in zip(*limits, strict=True))
    image_gains = _at(gains, images).prod(dim=0).T
    selection = torch.nonzero(audible(image_gains, nearest, peak, band))[:, 0]
    if keep.is_cuda:  # The order of the delays makes the atomic additions faster.
        selection = selection[nearest[selection].argsort()]
    farthest = farthest[selection]
    certain = samples_per_meter * farthest <= filter_length
    certain &= audible(image_gains[:, selection], farthest, peak, band)
    return images[:, torch.cat([selection[certain], selection[~certain]])], int(certain.sum())


def _at(values, images):
    """Return values[axis][images[axis]] for the three axes, as one tensor."""
    return torch.stack([x[numbers] for x, numbers in zip(values, images, strict=True)])


@torch.no_grad()
def _distance_limits(offsets, signs, source_xyz, sensor_xyz, tensor):
    """Return the squares of the smallest and the largest distance to the sensors along each axis.

    The output has one pair of tensors for each axis, with one value for each index on this axis. The
    limits come from the boxes that contain all the positions of the source and of the sensors. The
    factors cover the rounding errors.
    """
    source, sensors = (
        tensor(np.stack([xyz.reshape(-1, 3).min(axis=0), xyz.reshape(-1, 3).max(axis=0)], axis=1))
        for xyz in (source_xyz, sensor_xyz)
    )
    limits = []
    for offset, sign, (source_low, source_high), (low, high) in zip(
        offsets, signs, source, sensors, strict=True
    ):
        middle = (offset + sign * ((source_low + source_high) / 2) - (low + high) / 2).abs()
        half_size = (source_high - source_low + high - low) / 2
        nearest = (middle - half_size).clamp(min=0)
        limits.append((((1 - 1e-9) * nearest).square(), ((1 + 1e-9) * (middle + half_size)).square()))
    return limits


def _absorption(config):
    """Return the absorption frequencies from 0 to Fs / 2, and the coefficients of the surfaces.

    If there is no value for 0 or Fs / 2, the function repeats the values of the nearest frequency. The
    third output contains the number of the original frequency for each frequency.
    """
    nyquist = float(config["Fs"]) / 2
    frequencies = np.asarray(config["F_abs"], dtype=float)
    numbers = np.flatnonzero(frequencies <= nyquist)
    if frequencies[0] != 0:
        numbers = np.concatenate([numbers[:1], numbers])
    if frequencies[numbers[-1]] != nyquist:
        numbers = np.concatenate([numbers, numbers[-1:]])
    frequencies = frequencies[numbers]
    frequencies[0], frequencies[-1] = 0, nyquist
    absorption = torch.stack([float64(config[surface]) for surface in SURFACES])[:, numbers]
    if (absorption > 1).any():
        raise ValueError("The absorption coefficients must not be larger than 1.")
    return frequencies, absorption, numbers


def norris_eyring_constant(speed_of_sound):
    """Return the constant of the Norris-Eyring formula, which is 0.1611 s/m in Roomsimove."""
    return 0.1611 * (SPEED_OF_SOUND / float(speed_of_sound))


def _reverberation_length(room_size, absorption, m_air, speed_of_sound, fs):
    """Return the largest reverberation time of the absorption frequencies, in samples.

    The reverberation times come from the Norris-Eyring formula with air absorption.
    """
    size_x, size_y, size_z = room_size
    volume = size_x * size_y * size_z
    surface = 2 * (size_x * size_z + size_y * size_z + size_x * size_y)
    effective_area = (
        size_y * size_z * (absorption[0] + absorption[1])
        + size_x * size_z * (absorption[2] + absorption[3])
        + size_x * size_y * (absorption[4] + absorption[5])
    )
    with np.errstate(divide="ignore"):  # A mean absorption of 1 gives a reverberation time of 0.
        rt60 = (
            norris_eyring_constant(speed_of_sound)
            * volume
            / (4 * m_air * volume - surface * np.log(1 - effective_area / surface))
        )
    if not np.isfinite(rt60).all():
        raise ValueError(
            "The reverberation time is infinite. "
            "One or more surfaces must absorb sound at the first frequency in F_abs."
        )
    return np.floor(np.max(rt60) * fs)
