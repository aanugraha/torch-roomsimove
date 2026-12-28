# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Sum of the image sources, and polynomials for its gradients, on the CPU with Numba (see image_sources)."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit

BLOCK = 256  # Number of image sources that the code processes together.


def sum_image_sources(
    images, n_certain, geometry, directivity, corrected, ties_to_even, peak, band, filter_length, taps, decay
):
    """Compute the sum of the image sources for each absorption frequency.

    Args:
        images: Offsets and signs, of shape (3, n_images), and gains, of shape (n_bands, n_images).
            The coordinates of an image source are offset + sign * (coordinates of the source).
        n_certain: The first `n_certain` image sources are near and audible for all the channels.
            The function tests the other image sources for each channel.
        geometry: Coordinates of the source and the sensors, and the number of samples for 1 m. The
            shapes are (n_positions, 3), (n_positions, n_sensors, 3), and (1,).
        directivity: Gains and axes of the source, then of the sensors (see
            image_sources.impulse_responses).
        corrected: If True, a reflection mirrors the orientation of the source, and the directivity gains
            are interpolations between the entries of the table. If False, they are the nearest entries.
        ties_to_even: Rounding of a value halfway between two integers. If True, the result is the even
            integer, as in NumPy. If False, it is the integer farther from zero, as in MATLAB. If True,
            the direction of the source also has negative zeros (see _table_entry).
        peak: Peak of the reflection filters and air absorption for 1 m, of shape (n_frequencies,).
        band: Index of the gains for each frequency, of shape (n_frequencies,).
        filter_length: Largest delay in samples for the nearest sensor.
        taps: Polynomials of the delay filters, of shape (n_frequencies, n_powers, n_taps).
        decay: Air absorption for each output sample, of shape (n_frequencies, n_samples).

    Returns:
        Tensor of shape (n_channels, n_frequencies, n_samples).
    """
    offsets, signs, gains = (x.numpy() for x in images)
    source_xyz, sensor_xyz, samples_per_meter = (x.numpy() for x in geometry)
    source_gains, source_axes, sensor_gains, sensor_axes = (
        np.zeros((0, 0, 0, 0)) if x is None else x.numpy() for x in directivity
    )
    peak, band, taps, decay = [x.numpy() for x in peak], band.numpy(), taps.numpy(), decay.numpy()
    n_sensors = sensor_xyz.shape[1]
    output = np.empty((len(source_xyz) * n_sensors, *decay.shape))

    def compute(channel):
        position, sensor = divmod(channel, n_sensors)
        _sum_image_sources(
            output[channel],
            *(offsets, signs, gains, n_certain),
            *(source_xyz[position], sensor_xyz[position], sensor, samples_per_meter[0]),
            *(source_gains, source_axes[position], sensor_gains, sensor_axes[position, sensor]),
            *(corrected, ties_to_even),
            *(*peak, band, filter_length, taps, decay),
        )

    _for_each_channel(compute, len(output))
    return torch.from_numpy(output)


def polynomials(moments, integer_delay, x):
    """Compute polynomials and their derivatives.

    The coefficients for a channel, a band and an image source are moments[channel, band, integer_delay].

    Args:
        moments: Tensor of shape (n_channels, n_bands, n_delays, n_powers).
        integer_delay: Tensor of shape (n_channels, n_images). For a value of -1, the output is 0.
        x: Argument of the polynomials, of shape (n_channels, n_images).

    Returns:
        The values and the derivatives. The shapes are (n_channels, n_bands, n_images).
    """
    moments, integer_delay, x = (tensor.numpy() for tensor in (moments, integer_delay, x))
    value, derivative = np.empty((2, *moments.shape[:2], x.shape[1]))

    def compute(channel):
        _polynomials(
            value[channel], derivative[channel], moments[channel], integer_delay[channel], x[channel]
        )

    _for_each_channel(compute, len(x))
    return torch.from_numpy(value), torch.from_numpy(derivative)


def _for_each_channel(compute, n_channels):
    """Call a function for each channel, in threads."""
    n_threads = min(n_channels, torch.get_num_threads())
    if n_threads == 1:  # Without the time to start a thread.
        for channel in range(n_channels):
            compute(channel)
        return
    with ThreadPoolExecutor(n_threads) as pool:
        list(pool.map(compute, range(n_channels)))


@njit(nogil=True, cache=True, error_model="numpy")
def _polynomials(value, derivative, moments, integer_delay, x):
    """Compute the polynomials and their derivatives for one channel (Horner's method)."""
    n_bands, _, n_powers = moments.shape
    for i in range(len(x)):
        for b in range(n_bands):
            total, slope = 0.0, 0.0
            if integer_delay[i] >= 0:
                coefficients = moments[b, integer_delay[i]]
                for k in range(n_powers - 1, -1, -1):
                    slope = slope * x[i] + total
                    total = total * x[i] + coefficients[k]
            value[b, i], derivative[b, i] = total, slope


@njit(nogil=True, cache=True, error_model="numpy")
def _sum_image_sources(
    output,
    offsets,
    signs,
    gains,
    n_certain,
    source_xyz,
    sensor_xyz,
    sensor,
    samples_per_meter,
    source_gains,
    source_axes,
    sensor_gains,
    sensor_axes,
    corrected,
    ties_to_even,
    center,
    air,
    band,
    filter_length,
    taps,
    decay,
):
    n_bands, n_images = gains.shape
    n_frequencies, n_powers, n_taps = taps.shape
    n_delays = output.shape[1] - n_taps + 1
    moments = np.zeros((n_delays, n_bands, n_powers))
    x, y, z, distance, delay, integer_delay, weight = np.empty((7, BLOCK))
    powers = np.empty(n_powers)

    for first in range(0, n_images, BLOCK):
        size = min(BLOCK, n_images - first)
        for component, axis in ((x, 0), (y, 1), (z, 2)):
            offset, sign = offsets[axis, first : first + size], signs[axis, first : first + size]
            for j in range(size):
                component[j] = offset[j] + sign[j] * source_xyz[axis] - sensor_xyz[sensor, axis]
        for j in range(size):
            distance[j] = math.sqrt(x[j] * x[j] + y[j] * y[j] + z[j] * z[j])
            delay[j] = samples_per_meter * distance[j]
            integer_delay[j] = math.floor(delay[j])
            integer_delay[j] += delay[j] - integer_delay[j] >= 0.5
            if ties_to_even:
                integer_delay[j] = np.rint(delay[j])
            weight[j] = 1 / distance[j]

        for j in range(max(0, n_certain - first), size):
            near = delay[j] <= filter_length
            for other in range(len(sensor_xyz)):
                square = 0.0
                for axis in range(3):
                    coordinate = offsets[axis, first + j] + signs[axis, first + j] * source_xyz[axis]
                    square += (coordinate - sensor_xyz[other, axis]) ** 2
                near |= samples_per_meter * math.sqrt(square) <= filter_length
            peak = 0.0
            for f in range(n_frequencies):
                peak += gains[band[f], first + j] * center[f] * math.exp(-air[f] * distance[j])
            if not (near and peak >= 1e-5 * distance[j] and integer_delay[j] < n_delays):
                integer_delay[j] = -1

        for j in range(size):
            if integer_delay[j] < 0:
                continue
            if sensor_gains.size:
                path = x[j], y[j], z[j]
                sensor_entry = _table_entry(sensor_axes, *path, 1.0, corrected, ties_to_even)
            if source_gains.size:
                # A mirrored source emits in the mirrored direction.
                sign_x = signs[0, first + j] if corrected else 1.0
                sign_y = signs[1, first + j] if corrected else 1.0
                sign_z = signs[2, first + j] if corrected else 1.0
                path = sign_x * x[j], sign_y * y[j], sign_z * z[j]
                source_entry = _table_entry(source_axes, *path, -1.0, corrected, ties_to_even)
            fraction = 2 * (delay[j] - integer_delay[j])
            square = fraction * fraction
            fourth = square * square
            powers[0], powers[1] = weight[j], weight[j] * fraction
            powers[2], powers[3] = weight[j] * square, weight[j] * fraction * square
            for k in range(4, n_powers):
                powers[k] = powers[k - 4] * fourth
            n = int(integer_delay[j])
            for b in range(n_bands):
                gain = gains[b, first + j]
                if sensor_gains.size:
                    gain *= _interpolate(sensor_gains[sensor, b % sensor_gains.shape[1]], *sensor_entry)
                if source_gains.size:
                    gain *= _interpolate(source_gains[0, b % source_gains.shape[1]], *source_entry)
                for k in range(n_powers):
                    moments[n, b, k] += gain * powers[k]

    for f in range(n_frequencies):
        total = output[f]
        total[:] = 0
        for n in range(n_delays):
            moment, target = moments[n, band[f]], total[n : n + n_taps]
            for k in range(0, n_powers, 4):
                m0, m1, m2, m3 = moment[k], moment[k + 1], moment[k + 2], moment[k + 3]
                t0, t1, t2, t3 = taps[f, k], taps[f, k + 1], taps[f, k + 2], taps[f, k + 3]
                for t in range(n_taps):
                    target[t] += m0 * t0[t] + m1 * t1[t] + m2 * t2[t] + m3 * t3[t]
        for n in range(len(total)):
            total[n] *= decay[f, n]


@njit(nogil=True, cache=True, error_model="numpy")
def _table_entry(axes, x, y, z, sign, corrected, ties_to_even):
    """Return the position in a directivity table for the vector sign * (x, y, z) in room coordinates.

    The output contains the row and the column of the first entry, and the distances to this entry.
    """
    front = sign * (0.0 + axes[0, 0] * x + axes[0, 1] * y + axes[0, 2] * z)
    side = sign * (0.0 + axes[1, 0] * x + axes[1, 1] * y + axes[1, 2] * z)
    up = sign * (0.0 + axes[2, 0] * x + axes[2, 1] * y + axes[2, 2] * z)
    # The zeros are positive in the MATLAB code. For the source, they are negative in the version of 2020.
    if not ties_to_even:
        front, side = front + 0.0, side + 0.0
    elevation = math.degrees(math.atan(up / (math.sqrt(front * front + side * side) + 2.220446049250313e-16)))
    azimuth = math.degrees(math.atan2(side, front))
    if not corrected:
        elevation = np.rint(elevation) if ties_to_even else _round(elevation)
        azimuth = np.rint(azimuth) if ties_to_even else _round(azimuth)
    row, column = min(int(elevation + 90), 179), min(int(azimuth + 180), 359)
    return row, column, elevation + 90 - row, azimuth + 180 - column


@njit(nogil=True, cache=True)
def _interpolate(table, row, column, u, v):
    """Return the bilinear interpolation between four entries of a directivity table."""
    low = (1 - v) * table[row, column] + v * table[row, column + 1]
    high = (1 - v) * table[row + 1, column] + v * table[row + 1, column + 1]
    return (1 - u) * low + u * high


@njit(nogil=True, cache=True)
def _round(x):
    """Round to the nearest integer, with ties away from zero."""
    integer = math.trunc(x)
    return float(integer + (x - integer >= 0.5) - (x - integer <= -0.5))
