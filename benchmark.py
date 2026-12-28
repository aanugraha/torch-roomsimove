# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Aditya Arie Nugraha
"""Measure the computation time of torch-roomsimove.

The room has a size of 6 m x 6 m x 3 m. It contains 7 omnidirectional sensors and one cardioid source.
The sampling frequency is 16 kHz.

python benchmark.py                # GPU if there is one, else CPU
python benchmark.py --device cpu --rt60 0.3
"""

import argparse
import statistics
import time

import numpy as np
import torch

import torch_roomsimove
from torch_roomsimove import roomsimove, roomsimove_apply, roomsimove_single, rt60_to_absorption

FS = 16000


def configurations(rt60, distance):
    """Return the room and sensor configuration, and a source that moves by `distance` in m."""
    room_size = [6, 6, 3]
    frequencies = [125, 250, 500, 1000, 2000, 4000, 8000]
    room = {"Fs": FS, "room_size": room_size, "F_abs": frequencies}
    for surface in ("Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2"):
        room[surface] = [rt60_to_absorption(room_size, rt60)] * len(frequencies)
    room["sensors"] = [
        {
            "sensor_xyz": [2.8 + 0.03 * n, 2.55 + 0.02 * n, 1.5],
            "sensor_off": [0, 0, 0],
            "sensor_dir_str": "omnidirectional",
        }
        for n in range(7)
    ]
    source = {"ptime": [0, 4, 5, 10], "px": [2.18, 2.18, 2.18 + distance, 2.18 + distance]}
    source |= {"py": [4.24] * 4, "pz": [1.63] * 4, "pa": [292] * 4, "pe": [0] * 4, "pr": [0] * 4}
    return room, source | {"pd": "cardioid"}


def median_time(function, repeat, device):
    """Return the median time in s, without the first run."""
    times = []
    for _ in range(repeat + 1):
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rt60", type=float, default=0.6, help="reverberation time in s")
    parser.add_argument("--distance", type=float, default=0.205, help="length of the movement in m")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    name = f"{torch.get_num_threads()} CPU threads"
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    print(f"torch_roomsimove {torch_roomsimove.__version__}, torch {torch.__version__}, {name}")

    room, source = configurations(args.rt60, args.distance)
    position = [2.18, 4.24, 1.63], [292, 0, 0], "cardioid"
    signal = torch.tensor(np.random.default_rng(0).standard_normal(10 * FS), device=device)
    instants, responses = roomsimove(room, source, FS, device=device)
    functions = {
        "roomsimove_single (1 position)": lambda: roomsimove_single(room, *position, device=device),
        f"roomsimove ({len(instants) - 2} positions)": lambda: roomsimove(room, source, FS, device=device),
        "roomsimove_apply (signal of 10 s)": lambda: roomsimove_apply(instants, responses, signal, FS),
    }
    for name, function in functions.items():
        print(f"{name:36s} {median_time(function, args.repeat, device):8.3f} s")


if __name__ == "__main__":
    main()
