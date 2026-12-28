# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""The functions of Roomsimove."""

import math

import numpy as np
import torch
from scipy.fft import next_fast_len

from .checks import check, check_config, check_path, check_positions, check_time, check_vector, check_version
from .directivity import stack_directivities
from .image_sources import SPEED_OF_SOUND, impulse_responses, norris_eyring_constant
from .poses import float64, read_sensors, rotation_matrices, sample_poses

INTERPOLATION_FACTOR = 3  # Number of interpolation steps in each sampling interval.
MAX_SAMPLES = {"cpu": 2**19, "cuda": 2**22}  # Number of samples in one batch of roomsimove_apply.


def rt60_to_absorption(room_size, rt60, speed_of_sound=SPEED_OF_SOUND):
    """Convert a reverberation time into one absorption coefficient for all the surfaces.

    The conversion uses the Norris-Eyring formula.

    Args:
        room_size: Room dimensions (x, y, z) in m.
        rt60: Reverberation time (RT60) in s.
        speed_of_sound: Speed of sound in m/s.

    Returns:
        The absorption coefficient.
    """
    check_vector(room_size, "room_size")
    size_x, size_y, size_z = np.asarray(room_size, dtype=float)
    rt60 = np.asarray(rt60, dtype=float)
    check(min(size_x, size_y, size_z) > 0, "The room dimensions must be larger than 0.")
    check((rt60 >= 0).all(), "The reverberation time must not be negative.")
    check(0 < speed_of_sound < math.inf, "The speed of sound must be finite and larger than 0.")
    volume = size_x * size_y * size_z
    surface = 2 * (size_x * size_z + size_y * size_z + size_x * size_y)
    with np.errstate(divide="ignore"):  # A reverberation time of 0 gives an absorption coefficient of 1.
        return 1 - np.exp(-norris_eyring_constant(speed_of_sound) * volume / (surface * np.abs(rt60)))


def roomsimove_single(
    room_sensor_config,
    source_xyz,
    source_off=None,
    source_dir="omnidirectional",
    device=None,
    same_as=None,
    max_order=None,
):
    """Compute the room impulse responses for one source position.

    The source and the sensors must be in the room, and the distance between the source and each sensor
    must be 5 cm or more. By default, the function raises an error for other positions, and for values that
    are not possible. With same_as, it does not check the positions, and it raises an error for only some of
    these values, for example an absorption coefficient larger than 1.

    Args:
        room_sensor_config: Room and sensor configuration, a dictionary with these keys:
            "Fs": sampling frequency in Hz.
            "room_size": room dimensions (x, y, z) in m.
            "F_abs": frequencies in Hz of the absorption coefficients, in ascending order and without equal
            values.
            "Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2": absorption coefficients of the surfaces x = 0,
            x = Lx, y = 0, y = Ly, z = 0, and z = Lz. There is one value for each frequency.
            "sensors": list with one dictionary for each sensor. The keys are "sensor_xyz" (position
            in m), "sensor_off" (azimuth, elevation, and roll in degrees), and "sensor_dir_str"
            (directivity, see load_directivity).
            "speed_of_sound" (optional): speed of sound in m/s. The default is 343.
            "humidity" (optional): relative humidity in %. The air absorption is inversely proportional
            to it, which is an approximation for a temperature of 20 degrees Celsius. The default is 40.
        source_xyz: Source position (x, y, z) in m.
        source_off: Source orientation (azimuth, elevation, roll) in degrees. A positive azimuth
            turns the source to the left (from +x to +y). A positive elevation turns it up. A positive
            roll moves its right side down. The default is zero.
        source_dir: Source directivity (see load_directivity).
        device: Device for the computation, for example "cuda". The default is the CPU.
        same_as: "matlab" selects the behavior of roomsimove_single.m. In this code, a reflection does
            not mirror the orientation of the source. The reflections of a source with directivity are
            thus incorrect. The code can also omit image sources if the filter is longer than the
            reverberation time. By default, the function corrects both properties. It also interpolates
            the directivity gains, and the original code uses the nearest entry of the table.
            "python2020" is the same as "matlab", but with the rounding of NumPy for a value halfway
            between two integers, and with negative zeros in the direction of the source. These zeros
            can select a different gain if a sensor is exactly above, below, or behind the source.
        max_order: Largest number of reflections on the path of an image source. For example, 0 gives
            only the direct path, and 1 adds the first reflection of each surface. The filter length
            does not depend on this argument. By default, the function uses all the image sources.

    Returns:
        Tensor of shape (filter_length, n_sensors) that contains the impulse responses. It has gradients
        for the positions, the angles, the room size, the absorption coefficients, and the directivity,
        if these arguments are tensors with requires_grad=True.
    """
    check_version(same_as)
    source_off = [0, 0, 0] if source_off is None else source_off
    if same_as is None:
        check_config(room_sensor_config, max_order)
        check_vector(source_xyz, "source_xyz")
        check_vector(source_off, "source_off")
    source_axes = rotation_matrices(float64(source_off)[None])
    source = float64(source_xyz)[None], source_axes, stack_directivities([source_dir])
    xyz, axes, *directivity = read_sensors(room_sensor_config)
    sensors = xyz[None], axes[None], *directivity
    if same_as is None:
        check_positions(room_sensor_config["room_size"], source[0], sensors[0])
    return impulse_responses(room_sensor_config, source, sensors, device, same_as, max_order)[:, :, 0]


def roomsimove(
    room_sensor_config, source_config, fs, array_config=None, device=None, same_as=None, max_order=None
):
    """Compute the room impulse responses for a moving source and, as an option, a moving array.

    By default, the positions and the angles are linear functions of the time between two breakpoints.
    The function computes the impulse responses at sampling instants. Between two consecutive
    instants, the movement is 1 cm x 16000 / fs or less. By default, the rotation of a source or an
    array with directivity is 1 degree or less.

    Args:
        room_sensor_config: Room and sensor configuration (see roomsimove_single).
        source_config: Source configuration, a dictionary with these keys, with one value for each
            breakpoint:
            "ptime": time in s, in ascending order. Two breakpoints with the same time change the pose
            immediately.
            "px", "py", "pz": source position in m.
            "pa", "pe", "pr": azimuth, elevation, and roll of the source in degrees (see
            roomsimove_single). They do not depend on the direction of the path. From 350 to 370
            degrees, the source turns by 20 degrees. From 350 to 10 degrees, it turns by 340 degrees in
            the opposite direction.
            The key "pd" gives the source directivity (see load_directivity).
        fs: Sampling frequency in Hz. It must be equal to room_sensor_config["Fs"].
        array_config: Path of the sensors as one rigid array, a dictionary with the keys "ptime", "px",
            "py", "pz", "pa", "pe", and "pr". The positions and the orientations of the sensors in
            room_sensor_config are then relative to the array. The axes of the array are front (x),
            left (y), and up (z). The breakpoints can be different from those of the source. The source
            and the array do not move before their first breakpoint and after their last breakpoint. By
            default, the sensors do not move.
        device: Device for the computation, for example "cuda". The default is the CPU.
        same_as: "matlab" selects the behavior of roomsimove.m, and "python2020" selects the behavior of
            the Python version of 2020. Both use the image sources of the MATLAB code (see
            roomsimove_single). The MATLAB code uses the orientation and the directivity of the source
            only at the first position. At the other positions, the source is omnidirectional. The
            Python version uses them at all the positions, but the source does not turn gradually.
            During the movement between two breakpoints, it has the orientation of the second one. If
            the position does not change, the orientation does not change.
        max_order: Largest number of reflections on the path of an image source (see roomsimove_single).

    Returns:
        A tuple (time, impulse_responses). The tensor time of shape (n_instants,) contains the
        sampling instants in s. The tensor impulse_responses of shape (filter_length, n_sensors,
        n_instants) contains the impulse responses at these instants, with gradients as in
        roomsimove_single.
    """
    check_version(same_as)
    check(same_as is None or array_config is None, "array_config is available only without same_as.")
    if same_as is None:
        check_config(room_sensor_config, max_order)
        check(fs == room_sensor_config["Fs"], 'fs must be equal to room_sensor_config["Fs"].')
        check_path(source_config)
        if array_config is not None:
            check_path(array_config)
    else:
        check_time(source_config["ptime"], "ptime")
    time, index, source, sensors = sample_poses(room_sensor_config, source_config, fs, array_config, same_as)
    if same_as is None:
        check_positions(room_sensor_config["room_size"], source[0], sensors[0])
    if same_as == "matlab" and source[2] is not None:
        h = impulse_responses(room_sensor_config, (*source[:2], None), sensors, device, same_as, max_order)
        first_source, first_sensors = (
            (xyz[:1], axes[:1], *others) for xyz, axes, *others in (source, sensors)
        )
        h[:, :, :1] = impulse_responses(
            room_sensor_config, first_source, first_sensors, device, same_as, max_order, len(h)
        )
    else:
        h = impulse_responses(room_sensor_config, source, sensors, device, same_as, max_order)
    return torch.tensor(time, device=device), h[:, :, index]


def roomsimove_apply(time, impulse_responses, signal, fs):
    """Filter a signal with the impulse responses of a moving source.

    Between two consecutive sampling instants, the function uses four impulse responses one after the
    other. The first and the last are the responses at the two instants. The others are the linear
    interpolations at 1/3 and 2/3 of the interval. The changes are at 1/6, 1/2, and 5/6 of the interval.
    The function uses only the samples from floor(time[0] * fs) to floor(time[-1] * fs) - 1. If the signal
    is shorter, it uses the samples that exist. The MATLAB code can stop with an error in this case.

    Args:
        time: Tensor, array, or list of shape (n_instants,) that contains the sampling instants in s, in
            ascending order.
        impulse_responses: Tensor or array of shape (filter_length, n_sensors, n_instants) that
            contains the impulse responses at these instants.
        signal: Tensor or array of shape (signal_length,) that contains the source signal.
        fs: Sampling frequency in Hz.

    Returns:
        Tensor of shape (signal_length, n_sensors) that contains the filtered signals.
    """
    h = torch.as_tensor(impulse_responses, dtype=torch.float64)
    signal = torch.as_tensor(signal, dtype=torch.float64, device=h.device)
    time, fs = torch.as_tensor(time, dtype=torch.float64).tolist(), float(fs)
    n_sensors, n_instants = h.shape[1:]
    check(0 < fs < math.inf, "fs must be finite and larger than 0.")
    check(len(time) == n_instants, "time must have one value for each impulse response.")
    check_time(time, "time")

    # The impulse response k is for the time from change_time[k] to change_time[k + 1].
    factor = INTERPOLATION_FACTOR
    change_time = [time[0]]
    for n in range(1, n_instants):
        for i in range(1, factor + 1):
            change = ((factor - i + 0.5) * time[n - 1] + (i - 0.5) * time[n]) / factor
            # Without the rounding errors that change the order, if the two instants are almost equal.
            change_time.append(min(max(change, time[n - 1], change_time[-1]), time[n]))
    change_time.append(time[-1])

    segments = []
    for k in range(len(change_time) - 1):
        start = max(0, math.floor(change_time[k] * fs))
        stop = min(len(signal), math.floor(change_time[k + 1] * fs))
        if start < stop:
            segments.append((start, stop, k))
    if not segments:
        # The empty sums connect the output to the inputs for the gradients.
        return h.new_zeros(len(signal), n_sensors) + h[:0].sum() + signal[:0].sum()

    h = h[: len(signal)].permute(2, 1, 0)  # The other samples have no effect on the output.
    filter_length = h.shape[2]
    x = h.new_zeros((n_sensors, len(signal) + filter_length - 1))

    # The function divides the signal into blocks and adds the filtered blocks (overlap-add method).
    # It selects the FFT length with the smallest estimate of the number of operations.
    def cost(n_fft):
        n_blocks = sum(math.ceil((stop - start) / (n_fft - filter_length + 1)) for start, stop, _ in segments)
        return ((n_sensors + 1) * n_blocks + n_sensors * n_instants) * n_fft * math.log2(n_fft)

    n_fft = min((next_fast_len(filter_length + 2**k, real=True) for k in range(8, 24)), key=cost)
    size = n_fft - filter_length + 1
    blocks = [(n, min(n + size, stop), k) for start, stop, k in segments for n in range(start, stop, size)]
    n_batch = max(1, MAX_SAMPLES[h.device.type] // (n_fft * n_sensors))
    for first in range(0, len(blocks), n_batch):
        batch = blocks[first : first + n_batch]
        block = h.new_zeros(len(batch), n_fft)
        for row, (start, stop, _) in enumerate(batch):
            block[row, : stop - start] = signal[start:stop]
        n, i = torch.tensor([divmod(k, factor) for *_, k in batch], device=h.device).T
        used, n = torch.unique(torch.stack([n, (n + 1).clamp(max=n_instants - 1)]), return_inverse=True)
        spectra = torch.fft.rfft(h[used], n_fft)
        weight = (i.to(h) / factor)[:, None, None]
        response = torch.lerp(spectra[n[0]], spectra[n[1]], weight.to(spectra))
        y = torch.fft.irfft(torch.fft.rfft(block)[:, None] * response, n_fft)
        for row, (start, stop, _) in enumerate(batch):
            stop += filter_length - 1
            x[:, start:stop] += y[row, :, : stop - start]
    return x[:, : len(signal)].T
