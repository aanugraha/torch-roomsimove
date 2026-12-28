# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Aditya Arie Nugraha
"""Pictures and animations of the poses and the directivity of the source and the sensors."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from .directivity import DirectionalResponses, load_directivity
from .kernels_torch import table_gains
from .poses import breakpoints, coordinates_and_axes, float64, interpolate_poses, move_sensors, read_sensors

SOURCE_COLOR, SENSOR_COLOR = "#257de0", "#f47230"
TEXT_COLOR, GRID_COLOR = "#555555", "#e4e4e4"
ANGLES = np.deg2rad(np.arange(0, 361, 2))


def animate_poses(room_sensor_config, source_config, filename, array_config=None, time=None, fps=10):
    """Save a picture or an animation of the poses and the directivity along the path.

    The picture contains the room from above and from the side, and the sensors at a larger scale. It also
    contains the gains of the directivity patterns for the direct path. The distance from the source or a
    sensor to its curve is proportional to the gain in this direction. All gains are absolute values. For
    a pattern that changes with the frequency, they are those of the mean gain. For measured impulse
    responses, they are the square roots of the energies, relative to the largest one, with
    interpolation between the directions. An arrow shows the front of the source and of the array.

    Args:
        room_sensor_config, source_config, array_config: See roomsimove.
        filename: Name of the output file. For an animation, the extension must be ".gif".
        time: Instant in s for a picture, for example a PNG file. The default is an animation of the
            full path.
        fps: Number of pictures for each second. A GIF file stores the time of a
            picture in steps of 10 ms. This time is thus exact for 10, 20, 25, or 50.
    """
    is_animation = Path(filename).suffix.lower() == ".gif"
    if is_animation == (time is not None):
        raise ValueError(
            "Use a file name with the extension .gif for an animation, or set time for a picture."
        )
    scene = _Scene(room_sensor_config, source_config, array_config)
    if is_animation:
        first, last = scene.ptime[[0, -1]]
        times = np.minimum(first + np.arange(np.ceil((last - first) * fps) + 1) / fps, last)
        animation = FuncAnimation(scene.figure, scene.draw, frames=times, init_func=lambda: None)
        animation.save(filename, writer=PillowWriter(fps=fps))
    else:
        scene.draw(time)
        scene.figure.savefig(filename)
    plt.close(scene.figure)


class _Scene:
    """Figure with the parts that do not change, and a function that draws the other parts."""

    def __init__(self, room_sensor_config, source_config, array_config):
        self.ptime, self.source_pose, self.array_pose = breakpoints(source_config, array_config)
        self.sensors = read_sensors(room_sensor_config)[:2]
        self.source_gains = _mean_gains([source_config["pd"]])
        self.sensor_gains = _mean_gains([x["sensor_dir_str"] for x in room_sensor_config["sensors"]])
        self.has_array = array_config is not None
        self.artists = []
        time = np.union1d(np.linspace(self.ptime[0], self.ptime[-1], 1000), self.ptime)
        (source_xyz, source_axes), (sensor_xyz, sensor_axes), _ = self._poses(time)
        room_size = float64(room_sensor_config["room_size"]).detach().numpy()
        center = sensor_xyz.mean(axis=1)
        self.zoom = max(0.05, 1.6 * np.abs(sensor_xyz - center[:, None]).max())
        self.radius = 0.12 * max(room_size[:2])

        self.figure, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=80, layout="constrained")
        (self.top, self.near), (self.side, self.gain) = axes
        for ax in axes.flat:
            ax.grid(color=GRID_COLOR, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=TEXT_COLOR)
            ax.spines[:].set_color(TEXT_COLOR if ax in (self.top, self.side) else GRID_COLOR)
        for ax, v, name in ((self.top, 1, "y"), (self.side, 2, "z")):
            ax.set(xlim=(0, room_size[0]), ylim=(0, room_size[v]), aspect="equal")
            ax.set(xlabel="x (m)", ylabel=f"{name} (m)")
            ax.plot(source_xyz[:, 0], source_xyz[:, v], color=SOURCE_COLOR, linewidth=1, linestyle=":")
            ax.plot(center[:, 0], center[:, v], color=SENSOR_COLOR, linewidth=1, linestyle=":")
        self.top.set_title("Room from above")
        self.side.set_title("Room from the side")
        self.near.set(
            title="Sensors from above (blue arrow: to the source)",
            aspect="equal",
            xlabel="x (m)",
            ylabel="y (m)",
        )

        # Gains for the direct path from the source to each sensor. The numbers are those of the sensors.
        path = sensor_xyz - source_xyz[:, None]
        source_gain = np.stack(
            [_gains(self.source_gains[0], source_axes, path[:, n]) for n in range(path.shape[1])], axis=1
        )
        sensor_gain = np.stack(
            [_gains(self.sensor_gains[n], sensor_axes[:, n], -path[:, n]) for n in range(path.shape[1])],
            axis=1,
        )
        for gain, color, n, align in (
            (source_gain, SOURCE_COLOR, 0, "right"),
            (sensor_gain, SENSOR_COLOR, -1, "left"),
        ):
            self.gain.plot(time, gain, color=color, linewidth=1.5)
            values = np.unique(gain[n].round(1))
            for value in values if len(values) > 1 else ():
                numbers = np.flatnonzero(gain[n].round(1) == value) + 1
                label = f" {', '.join(map(str, numbers))} "
                self.gain.annotate(
                    label, (time[n], gain[n, numbers[0] - 1]), color=TEXT_COLOR, ha=align, va="center"
                )
        self.gain.set(
            title="Absolute gain for the direct path", xlabel="Time (s)", ylim=(-0.05, None), xmargin=0.15
        )
        handles = [plt.Line2D([], [], color=color, linewidth=2) for color in (SOURCE_COLOR, SENSOR_COLOR)]
        self.figure.legend(handles, ["source", "sensors"], loc="outside upper right", ncols=2, frameon=False)
        self.draw(self.ptime[0])
        self.figure.canvas.draw()  # Set the layout one time for all the pictures.
        self.figure.set_layout_engine("none")

    def _poses(self, time):
        """Return the coordinates and the axes of the source, the sensors, and the array."""
        source_pose, array_pose = (
            interpolate_poses(np.asarray(time), self.ptime, pose)
            for pose in (self.source_pose, self.array_pose)
        )
        sensors = move_sensors(*self.sensors, array_pose)
        poses = coordinates_and_axes(source_pose), sensors, coordinates_and_axes(array_pose)
        return [[x.detach().numpy() for x in pose] for pose in poses]

    def draw(self, time):
        """Draw the poses at the given time."""
        for artist in self.artists:
            artist.remove()
        source, sensors, (_, array_axes) = self._poses([time])
        (source_xyz, source_axes), (sensor_xyz, sensor_axes) = (x[0] for x in source), (x[0] for x in sensors)
        center = sensor_xyz.mean(axis=0)
        self.artists = [self.gain.axvline(time, color=TEXT_COLOR, linewidth=1)]
        for ax, v in ((self.top, 1), (self.side, 2)):
            self._pattern(ax, v, self.source_gains[0], source_axes, source_xyz, self.radius, SOURCE_COLOR)
            self._arrow(ax, v, source_xyz, source_axes[0], 1.3 * self.radius, SOURCE_COLOR)
            self.artists += ax.plot(sensor_xyz[:, 0], sensor_xyz[:, v], ".", color=SENSOR_COLOR, markersize=5)
            if self.has_array:
                self._arrow(ax, v, center, array_axes[0, 0], 1.3 * self.radius, SENSOR_COLOR)
        for i, xyz in enumerate(sensor_xyz):
            args = self.sensor_gains[i], sensor_axes[i], xyz, 0.35 * self.zoom, SENSOR_COLOR
            self._pattern(self.near, 1, *args)
            self.artists.append(self.near.annotate(f" {i + 1}", xyz[:2], color=TEXT_COLOR))
        if self.has_array:
            self._arrow(self.near, 1, center, array_axes[0, 0], self.zoom, SENSOR_COLOR)
        direction = (source_xyz - center)[:2]
        direction = direction / max(np.hypot(*direction), 1e-9)
        start, stop = center[:2] + 1.15 * self.zoom * direction, center[:2] + 1.45 * self.zoom * direction
        line = {"arrowstyle": "->", "color": SOURCE_COLOR, "linewidth": 2}
        self.artists.append(self.near.annotate("", stop, start, arrowprops=line))
        self.near.set_xlim(center[0] - 1.5 * self.zoom, center[0] + 1.5 * self.zoom)
        self.near.set_ylim(center[1] - 1.5 * self.zoom, center[1] + 1.5 * self.zoom)
        self.figure.suptitle(f"Time: {time:.2f} s", x=0.01, y=0.99, ha="left")

    def _pattern(self, ax, v, gains, axes, xyz, radius, color):
        """Draw the gains in the plane of the coordinates x and v."""
        directions = np.zeros((len(ANGLES), 3))
        directions[:, 0], directions[:, v] = np.cos(ANGLES), np.sin(ANGLES)
        curve = xyz + radius * _gains(gains, axes, directions)[:, None] * directions
        self.artists += ax.fill(
            curve[:, 0], curve[:, v], facecolor=color + "30", edgecolor=color, linewidth=1.5
        )
        self.artists += ax.plot(xyz[0], xyz[v], "o", color=color, markersize=5)

    def _arrow(self, ax, v, xyz, direction, length, color):
        """Draw the projection of a direction in the plane of the coordinates x and v."""
        start, stop = xyz[[0, v]], (xyz + length * direction)[[0, v]]
        arrow = {"arrowstyle": "->", "color": color, "linewidth": 2, "shrinkA": 0, "shrinkB": 0}
        self.artists.append(ax.annotate("", stop, start, arrowprops=arrow))


def _mean_gains(directivities):
    """Return one table of gains for each pattern, of shape (n, 181, 361)."""
    tables = []
    for gains in map(load_directivity, directivities):
        if isinstance(gains, DirectionalResponses):  # Relative to the largest response.
            level = gains.responses.square().sum(dim=1).sqrt()
            gains = (level / level.max().clamp(min=1e-300))[gains.index]
        tables.append(gains.view(-1, 181, 361).mean(dim=0))
    return torch.stack(tables).detach().numpy()


def _gains(gains, axes, vectors):
    """Return the absolute values of the interpolated gains of a table for vectors in room coordinates."""
    axes, vectors = np.broadcast_to(axes, (len(vectors), 3, 3)), vectors[..., None]
    gains, pattern = torch.from_numpy(gains)[None, None], torch.zeros(len(vectors), dtype=torch.int64)
    gains = table_gains(gains, pattern, torch.tensor(axes), torch.from_numpy(vectors))
    return gains[:, 0, 0].abs().numpy()
