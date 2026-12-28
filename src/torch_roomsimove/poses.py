# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Positions and orientations of the source and the sensors, and their sampling along a path."""

import math

import numpy as np
import torch

from .directivity import DirectionalResponses, load_directivity, stack_directivities

SAMPLE_DISTANCE = 1e-2  # Maximum movement in m between two consecutive sampling instants at 16 kHz.
SAMPLE_ANGLE = 1  # Maximum rotation in degrees, equal to the resolution of the directivity patterns.


def float64(data):
    """Return a tensor on the CPU. The gradients pass through this function if data is a tensor."""
    if not isinstance(data, torch.Tensor):
        data = torch.from_numpy(np.array(data, dtype=float))
    return data.to("cpu", torch.float64)


def read_sensors(room_sensor_config):
    """Return the coordinates, the axes, the gains, and the impulse responses of the sensors.

    The impulse responses are in groups. A group is a dictionary with one DirectionalResponses for each
    sensor number. Its sensors always have the same position, orientation, and directions. The gains of
    these sensors are 1.
    """
    sensors = room_sensor_config["sensors"]
    xyz = torch.stack([float64(sensor["sensor_xyz"]) for sensor in sensors])
    axes = rotation_matrices(torch.stack([float64(sensor["sensor_off"]) for sensor in sensors]))
    patterns = [load_directivity(sensor["sensor_dir_str"]) for sensor in sensors]
    groups = []
    for m, pattern in enumerate(patterns):
        if isinstance(pattern, DirectionalResponses):
            patterns[m] = "omnidirectional"
            for group in groups:
                n, other = next(iter(group.items()))
                if torch.equal(pattern.index, other.index) and all(
                    _same_pose(sensors[m][key], sensors[n][key]) for key in ("sensor_xyz", "sensor_off")
                ):
                    group[m] = pattern
                    break
            else:
                groups.append({m: pattern})
    return xyz, axes, stack_directivities(patterns), groups


def _same_pose(a, b):
    """Return True if two arguments are the same object, or have the same values and no gradient."""
    a_values, b_values = float64(a), float64(b)
    return a is b or (
        torch.equal(a_values, b_values) and not (a_values.requires_grad or b_values.requires_grad)
    )


def sample_poses(room_sensor_config, source_config, fs, array_config=None, same_as=None):
    """Compute the sampling instants, and the poses of the source and the sensors at these instants.

    Args:
        room_sensor_config, source_config, fs, array_config, same_as: See roomsimove.

    Returns:
        A tuple (time, index, source, sensors). The source and the sensors have the poses with the
        number index[n] at the instant time[n]. The tuples source and sensors are those of
        image_sources.impulse_responses.
    """
    source_gains = stack_directivities([source_config["pd"]])
    sensor_xyz, sensor_axes, sensor_gains, groups = read_sensors(room_sensor_config)
    ptime, source_pose, array_pose = breakpoints(source_config, array_config)

    # Movement and rotation between consecutive breakpoints. A rotation of the array moves the sensors.
    source_move, source_turn, array_move, array_turn = (
        x for pose in (source_pose, array_pose) for x in _differences(pose)
    )
    if same_as == "python2020":  # The same rounding errors as in this version.
        source_move = np.sqrt(np.sum(np.diff(source_pose.detach().numpy()[:, :3], axis=0) ** 2, axis=1))
    radius = np.sqrt(np.sum(sensor_xyz.detach().numpy() ** 2, axis=1)).max()
    movement = source_move + array_move + radius * np.deg2rad(array_turn)
    # A rotation has no effect if all the gains up to half the sampling frequency are 1.
    rotation = np.zeros_like(movement)
    n_used = np.searchsorted(room_sensor_config["F_abs"], float(fs) / 2, side="right")
    if same_as is None and source_gains is not None and (source_gains[:, :n_used] != 1).any():
        rotation = source_turn
    if groups or (sensor_gains is not None and (sensor_gains[:, :n_used] != 1).any()):
        rotation = np.maximum(rotation, array_turn)
    n_steps = np.maximum(
        np.ceil(movement / (SAMPLE_DISTANCE * 16000 / float(fs))), np.ceil(rotation / SAMPLE_ANGLE)
    )
    inputs = source_pose, array_pose, source_gains, sensor_gains, sensor_xyz
    if same_as is None and any(x is not None and x.requires_grad for x in inputs):
        n_steps = np.maximum(n_steps, 1)  # The gradients need the pose of each breakpoint.

    # Each pose is (before * pose of breakpoint b - 1 + after * pose of breakpoint b) / steps. The source
    # and the array have the poses with the number index[n] at the instant time[n].
    rows, time, index = [(1, 1, 0, 1)], [ptime[0]], [0]
    for b, n in enumerate(n_steps.astype(int).tolist(), start=1):
        for after in range(1, n + 1):
            rows.append((b, n - after, after, n))
            time.append(((n - after) * ptime[b - 1] + after * ptime[b]) / n)
            index.append(len(rows) - 1)
        if n == 0:
            time.append(ptime[b])
            index.append(index[-1])
    b, before, after, steps = torch.tensor(rows).T
    next_breakpoint = torch.where(after == 0, b - 1, b)  # The first pose is that of the first breakpoint.
    source_poses, array_poses = (
        (before[:, None] * pose[b - 1] + after[:, None] * pose[next_breakpoint]) / steps[:, None]
        for pose in (source_pose, array_pose)
    )
    if same_as == "python2020":  # The orientation is that of the next breakpoint.
        source_poses = torch.cat([source_poses[:, :3], source_pose[next_breakpoint, 3:]], dim=1)
    source_xyz, source_axes = coordinates_and_axes(source_poses)
    sensor_xyz, sensor_axes = move_sensors(sensor_xyz, sensor_axes, array_poses)
    return (
        np.maximum.accumulate(time),  # A rounding error can cause a decrease.
        index,
        (source_xyz, source_axes, source_gains),
        (sensor_xyz, sensor_axes, sensor_gains, groups),
    )


def breakpoints(source_config, array_config=None):
    """Return the breakpoints of the source and the array together.

    Two or more breakpoints can have the same time. The function then combines the first breakpoints of
    the two paths, the second ones, and so on. The last breakpoint of the shorter group repeats.

    Returns:
        A tuple (time, source_pose, array_pose). The time is an array. The poses are tensors of shape
        (n_breakpoints, 6): the coordinates, then the angles. Without array_config, the pose of the
        array is zero.
    """
    keys = ("px", "py", "pz", "pa", "pe", "pr")
    for config in (source_config, array_config):
        if config is not None and len({len(config[key]) for key in ("ptime", *keys)}) > 1:
            raise ValueError("ptime, px, py, pz, pa, pe, and pr must have the same number of values.")
    paths = [
        (np.array(config["ptime"], dtype=float), torch.stack([float64(config[key]) for key in keys], dim=1))
        for config in (source_config, array_config)
        if config is not None
    ]
    if array_config is None:
        return *paths[0], torch.zeros_like(paths[0][1])
    # A path can contain two or more breakpoints with the same time. The number k counts them.
    events = {(t, k) for time, _ in paths for t, k in zip(time, _occurrences(time), strict=True)}
    time, number = np.array(sorted(events)).T
    return time, *(_pose_at(time, number, *path) for path in paths)


def _occurrences(time):
    """Return the number of equal values before each value of an array in ascending order."""
    return np.arange(len(time)) - np.searchsorted(time, time)


def _pose_at(time, number, path_time, path_pose):
    """Interpolate a path. For a time that is in path_time, return the breakpoint with this number."""
    pose = interpolate_poses(time, path_time, path_pose)
    first, last = np.searchsorted(path_time, time), np.searchsorted(path_time, time, side="right") - 1
    row = np.minimum(first + number.astype(int), last)
    return torch.where(torch.from_numpy(first <= last)[:, None], path_pose[np.maximum(row, 0)], pose)


def interpolate_poses(time, path_time, path_pose):
    """Return the linear interpolation of a path. The pose is constant before and after the path.

    If two or more breakpoints have the same time, the function returns the pose of the last one.
    """
    after = np.searchsorted(path_time, time, side="right").clip(0, len(path_time) - 1)
    before = np.maximum(after - 1, 0)
    weight = np.where(time < path_time[after], 0.0, 1.0)
    inside = (path_time[before] < time) & (time < path_time[after])
    np.divide(time - path_time[before], path_time[after] - path_time[before], out=weight, where=inside)
    weight = torch.from_numpy(weight)[:, None]
    return (1 - weight) * path_pose[before] + weight * path_pose[after]


def coordinates_and_axes(pose):
    """Return the coordinates and the axes for poses of shape (n_positions, 6)."""
    return pose[:, :3], rotation_matrices(pose[:, 3:])


def move_sensors(sensor_xyz, sensor_axes, array_pose):
    """Return the coordinates and the axes of the sensors in the room for each pose of the array."""
    array_xyz, array_axes = coordinates_and_axes(array_pose)
    # The rows of array_axes are the axes of the array in room coordinates.
    return array_xyz[:, None] + sensor_xyz @ array_axes, sensor_axes @ array_axes[:, None]


def _differences(pose):
    """Return the distances in m and the rotations in degrees between consecutive breakpoints."""
    difference = np.diff(pose.detach().numpy(), axis=0)
    distance = np.array([math.hypot(*xyz) for xyz in difference[:, :3]])
    return distance, np.abs(difference[:, 3:]).sum(axis=1)


def rotation_matrices(orientations):
    """Return the matrices that transform room coordinates into the axes of the sources or the sensors.

    The axes are front (x), left (y), and up (z).

    Args:
        orientations: Tensor of shape (..., 3) that contains the azimuth, the elevation, and the roll in
            degrees.

    Returns:
        Tensor of shape (..., 3, 3).
    """
    psi, theta, phi = (math.pi / 180 * orientations * torch.tensor([1, -1, 1])).unbind(dim=-1)
    c_psi, s_psi = torch.cos(psi), torch.sin(psi)
    c_theta, s_theta = torch.cos(theta), torch.sin(theta)
    c_phi, s_phi = torch.cos(phi), torch.sin(phi)
    rows = [
        [c_theta * c_psi, c_theta * s_psi, -s_theta],
        [s_phi * s_theta * c_psi - c_phi * s_psi, s_phi * s_theta * s_psi + c_phi * c_psi, s_phi * c_theta],
        [c_phi * s_theta * c_psi + s_phi * s_psi, c_phi * s_theta * s_psi - s_phi * c_psi, c_phi * c_theta],
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)
