# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Sum of the image sources, and polynomials for its gradients, on an NVIDIA GPU with Triton.

Triton converts a Python float to float32. The kernels thus contain only constants that float32
represents exactly, or constants with an explicit type.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 128  # Number of image sources, or of output samples, for one program of a kernel.
OPTIONS = {"BLOCK": BLOCK, "num_warps": BLOCK // 32}


def sum_image_sources(
    images, n_certain, geometry, directivity, corrected, ties_to_even, peak, band, filter_length, taps, decay
):
    """See kernels_cpu.sum_image_sources."""
    offsets, signs, gains = images
    source_xyz, sensor_xyz, samples_per_meter = geometry
    source_gains, source_axes, sensor_gains, sensor_axes = directivity
    center, air = peak
    n_positions, n_sensors = sensor_xyz.shape[:2]
    n_channels, n_bands, n_images = n_positions * n_sensors, len(gains), gains.shape[1]
    n_frequencies, n_powers, n_taps = taps.shape
    n_samples = decay.shape[1]
    n_delays = n_samples - n_taps + 1
    # The source and the sensors have the same number of tables: 1, or one for each band.
    n_tables = next((x.shape[1] for x in (source_gains, sensor_gains) if x is not None), 1)

    with torch.cuda.device(gains.device):  # Triton uses the current GPU of PyTorch.
        moments = gains.new_zeros(n_channels, n_bands, n_powers, n_delays)
        for first, last, test in ((0, n_certain, False), (n_certain, n_images, True)):
            if first < last:
                _add_image_sources[(-(-(last - first) // BLOCK), n_channels)](
                    *(
                        moments,
                        offsets[:, first:],
                        signs[:, first:],
                        gains[:, first:],
                        n_images,
                        last - first,
                    ),
                    *(source_xyz, sensor_xyz, samples_per_meter),
                    *(source_gains, source_axes, sensor_gains, sensor_axes),
                    *(center, air, band, filter_length, n_delays),
                    N_SENSORS=n_sensors,
                    N_FREQUENCIES=n_frequencies,
                    N_BANDS=n_bands,
                    N_POWERS=n_powers,
                    DIRECTIONAL_SOURCE=source_gains is not None,
                    DIRECTIONAL_SENSORS=sensor_gains is not None,
                    N_TABLES=n_tables,
                    TABLE_SIZE=181 * 361,
                    CORRECTED=corrected,
                    TIES_TO_EVEN=ties_to_even,
                    TEST=test,
                    enable_fp_fusion=False,  # The same rounding of the delays as on the CPU.
                    **OPTIONS,
                )
        output = gains.new_empty(n_channels, n_frequencies, n_samples)
        _filter_moments[(-(-n_samples // BLOCK), n_frequencies, n_channels)](
            *(output, moments, taps, decay, band, n_delays, n_samples),
            N_FREQUENCIES=n_frequencies,
            N_BANDS=n_bands,
            N_POWERS=n_powers,
            N_TAPS=n_taps,
            **OPTIONS,
        )
    return output


def polynomials(moments, integer_delay, x):
    """See kernels_cpu.polynomials."""
    n_channels, n_bands, n_delays, n_powers = moments.shape
    n_images = x.shape[1]
    value, derivative = moments.new_empty(2, n_channels, n_bands, n_images)
    with torch.cuda.device(moments.device):
        _polynomials[(-(-n_images // BLOCK), n_bands, n_channels)](
            *(value, derivative, moments, integer_delay, x, n_delays, n_images),
            N_BANDS=n_bands,
            N_POWERS=n_powers,
            **OPTIONS,
        )
    return value, derivative


@triton.jit
def _add_image_sources(
    moments,
    offsets,
    signs,
    gains,
    stride,
    n_images,
    source_xyz,
    sensor_xyz,
    samples_per_meter,
    source_gains,
    source_axes,
    sensor_gains,
    sensor_axes,
    center,
    air,
    band,
    filter_length,
    n_delays,
    N_SENSORS: tl.constexpr,
    N_FREQUENCIES: tl.constexpr,
    N_BANDS: tl.constexpr,
    N_POWERS: tl.constexpr,
    DIRECTIONAL_SOURCE: tl.constexpr,
    DIRECTIONAL_SENSORS: tl.constexpr,
    N_TABLES: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    CORRECTED: tl.constexpr,
    TIES_TO_EVEN: tl.constexpr,
    TEST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Add a block of image sources to the moments of one channel."""
    channel = tl.program_id(1)
    position, sensor = channel // N_SENSORS, channel % N_SENSORS
    image = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = image < n_images
    scale = tl.load(samples_per_meter)

    source_xyz += 3 * position
    sensor_xyz += 3 * N_SENSORS * position
    image_x = _coordinate(offsets, signs, source_xyz, image, keep)
    image_y = _coordinate(offsets + stride, signs + stride, source_xyz + 1, image, keep)
    image_z = _coordinate(offsets + 2 * stride, signs + 2 * stride, source_xyz + 2, image, keep)
    x = image_x - tl.load(sensor_xyz + 3 * sensor)
    y = image_y - tl.load(sensor_xyz + 3 * sensor + 1)
    z = image_z - tl.load(sensor_xyz + 3 * sensor + 2)
    distance = libdevice.sqrt(x * x + y * y + z * z)
    delay = scale * distance
    integer_delay = _round(delay, TIES_TO_EVEN)
    weight = 1.0 / distance

    if TEST:
        near = delay <= filter_length
        for other in range(N_SENSORS):
            other_x = image_x - tl.load(sensor_xyz + 3 * other)
            other_y = image_y - tl.load(sensor_xyz + 3 * other + 1)
            other_z = image_z - tl.load(sensor_xyz + 3 * other + 2)
            other_distance = libdevice.sqrt(other_x * other_x + other_y * other_y + other_z * other_z)
            near |= scale * other_distance <= filter_length
        peak = tl.zeros([BLOCK], tl.float64)
        for f in range(N_FREQUENCIES):
            gain = tl.load(gains + tl.load(band + f) * stride + image, mask=keep, other=0)
            peak += gain * tl.load(center + f) * libdevice.exp(-tl.load(air + f) * distance)
        audible = peak >= tl.full([], 1e-5, tl.float64) * distance
        keep = keep & near & audible & (integer_delay < n_delays)

    if DIRECTIONAL_SENSORS:
        sensor_gains += sensor * N_TABLES * TABLE_SIZE
        sensor_entry, sensor_u, sensor_v = _table_entry(
            sensor_axes + 9 * channel, x, y, z, 1.0, CORRECTED, TIES_TO_EVEN
        )
    if DIRECTIONAL_SOURCE:
        if CORRECTED:  # A mirrored source emits in the mirrored direction.
            x *= tl.load(signs + image, mask=keep, other=0)
            y *= tl.load(signs + stride + image, mask=keep, other=0)
            z *= tl.load(signs + 2 * stride + image, mask=keep, other=0)
        source_entry, source_u, source_v = _table_entry(
            source_axes + 9 * position, x, y, z, -1.0, CORRECTED, TIES_TO_EVEN
        )

    fraction = 2.0 * (delay - integer_delay)
    size = tl.cast(N_BANDS * N_POWERS * n_delays, tl.int64)
    pointer = moments + channel * size + integer_delay.to(tl.int32)
    for b in tl.static_range(N_BANDS):
        value = weight * tl.load(gains + b * stride + image, mask=keep, other=0)
        table = b % N_TABLES * TABLE_SIZE
        if DIRECTIONAL_SENSORS:
            value *= _interpolate(sensor_gains + table + sensor_entry, sensor_u, sensor_v, keep)
        if DIRECTIONAL_SOURCE:
            value *= _interpolate(source_gains + table + source_entry, source_u, source_v, keep)
        for _ in tl.static_range(N_POWERS):
            tl.atomic_add(pointer, value, mask=keep, sem="relaxed")
            pointer += n_delays
            value *= fraction


@triton.jit
def _coordinate(offsets, signs, source, image, mask):
    """Return one coordinate of the image sources."""
    offset = tl.load(offsets + image, mask=mask, other=0)
    return offset + tl.load(signs + image, mask=mask, other=0) * tl.load(source)


@triton.jit
def _round(x, TIES_TO_EVEN: tl.constexpr):
    """Round to the nearest integer."""
    if TIES_TO_EVEN:
        x = libdevice.rint(x)
    else:
        x = libdevice.round(x)
    return x


@triton.jit
def _table_entry(axes, x, y, z, SIGN: tl.constexpr, CORRECTED: tl.constexpr, TIES_TO_EVEN: tl.constexpr):
    """Return the indices in a directivity table for SIGN * (x, y, z), and the distances to these entries."""
    front = SIGN * (0.0 + tl.load(axes) * x + tl.load(axes + 1) * y + tl.load(axes + 2) * z)
    side = SIGN * (0.0 + tl.load(axes + 3) * x + tl.load(axes + 4) * y + tl.load(axes + 5) * z)
    up = SIGN * (0.0 + tl.load(axes + 6) * x + tl.load(axes + 7) * y + tl.load(axes + 8) * z)
    # The zeros are positive in the MATLAB code. For the source, they are negative in the version of 2020.
    if not TIES_TO_EVEN:
        front += 0.0
        side += 0.0
    degrees = tl.full([], 57.29577951308232, tl.float64)
    epsilon = tl.full([], 2.220446049250313e-16, tl.float64)
    elevation = libdevice.atan(up / (libdevice.sqrt(front * front + side * side) + epsilon))
    azimuth = libdevice.atan2(side, front)
    elevation *= degrees
    azimuth *= degrees
    if not CORRECTED:
        elevation = _round(elevation, TIES_TO_EVEN)
        azimuth = _round(azimuth, TIES_TO_EVEN)
    elevation += 90.0
    azimuth += 180.0
    row = tl.minimum(elevation.to(tl.int32), 179)
    column = tl.minimum(azimuth.to(tl.int32), 359)
    return row * 361 + column, elevation - row, azimuth - column


@triton.jit
def _interpolate(table, u, v, mask):
    """Return the bilinear interpolation between four entries of a directivity table."""
    low = (1.0 - v) * tl.load(table, mask=mask, other=0) + v * tl.load(table + 1, mask=mask, other=0)
    high = (1.0 - v) * tl.load(table + 361, mask=mask, other=0) + v * tl.load(table + 362, mask=mask, other=0)
    return (1.0 - u) * low + u * high


@triton.jit
def _filter_moments(
    output,
    moments,
    taps,
    decay,
    band,
    n_delays,
    n_samples,
    N_FREQUENCIES: tl.constexpr,
    N_BANDS: tl.constexpr,
    N_POWERS: tl.constexpr,
    N_TAPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute a block of output samples for one frequency and one channel."""
    f = tl.program_id(1)
    channel = tl.program_id(2).to(tl.int64)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    moments += (channel * N_BANDS + tl.load(band + f)) * (N_POWERS * n_delays) + n
    taps += f * (N_POWERS * N_TAPS)
    total = tl.zeros([BLOCK], tl.float64)
    for t in range(N_TAPS):
        mask = (n >= t) & (n - t < n_delays)
        for k in tl.static_range(N_POWERS):
            moment = tl.load(moments + k * n_delays - t, mask=mask, other=0)
            total += moment * tl.load(taps + k * N_TAPS + t)
    mask = n < n_samples
    total *= tl.load(decay + f * n_samples + n, mask=mask, other=0)
    tl.store(output + (channel * N_FREQUENCIES + f) * n_samples + n, total, mask=mask)


@triton.jit
def _polynomials(
    value,
    derivative,
    moments,
    integer_delay,
    x,
    n_delays,
    n_images,
    N_BANDS: tl.constexpr,
    N_POWERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute a block of polynomials and their derivatives for one band and one channel (Horner's method)."""
    b = tl.program_id(1)
    channel = tl.program_id(2).to(tl.int64)
    image = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = image < n_images
    delay = tl.load(integer_delay + channel * n_images + image, mask=mask, other=-1)
    argument = tl.load(x + channel * n_images + image, mask=mask, other=0)
    coefficients = moments + ((channel * N_BANDS + b) * n_delays + delay) * N_POWERS
    total = tl.zeros([BLOCK], tl.float64)
    slope = tl.zeros([BLOCK], tl.float64)
    for k in tl.static_range(N_POWERS - 1, -1, -1):
        slope = slope * argument + total
        total = total * argument + tl.load(coefficients + k, mask=delay >= 0, other=0)
    index = (channel * N_BANDS + b) * n_images + image
    tl.store(value + index, total, mask=mask)
    tl.store(derivative + index, slope, mask=mask)
