# SPDX-License-Identifier: GPL-3.0-only
"""Tests of the package against the loop reference and against basic properties."""

import numpy as np
import pytest
import torch
from conftest import DEVICE, SENSORS, SURFACES, make_config
from numpy.testing import assert_allclose
from reference import roomsimove_single_reference
from scipy.io import savemat

from torch_roomsimove import (
    first_order_directivity,
    kernels_torch,
    load_directivity,
    measured_directivity,
    roomsimove,
    roomsimove_apply,
    roomsimove_single,
    rt60_to_absorption,
)
from torch_roomsimove.poses import interpolate_poses

SOURCE_XYZ = [2.6, 0.7, 1.6]


def single(*args, **kwargs):
    return roomsimove_single(*args, **kwargs, device=DEVICE).cpu().numpy()


def test_rt60_to_absorption():
    # The Roomsimove example gives an absorption of 0.671 for an RT60 of 0.08 s.
    assert np.around(rt60_to_absorption([4.45, 3.55, 2.5], 0.08), 3) == 0.671
    float32 = np.float32([4, 3, 2]), np.float32(0.25), np.float32(340)
    assert rt60_to_absorption(*float32) == rt60_to_absorption([4, 3, 2], 0.25, 340)
    assert_allclose(rt60_to_absorption([4, 3, 2], [0.0, -0.0]), 1)
    with pytest.raises(ValueError, match="reverberation time"):
        rt60_to_absorption([4, 3, 2], -0.25)
    with pytest.raises(ValueError, match="room dimensions"):
        rt60_to_absorption([4, 3, 0], 0.25)


def test_load_directivity():
    cardioid = load_directivity("cardioid")
    assert cardioid.shape == (181, 361)
    azimuth = torch.deg2rad(torch.arange(-180, 181, dtype=torch.float64))
    assert_allclose(cardioid, (0.5 * (1 + torch.cos(azimuth))).expand(181, 361), atol=1e-15)
    assert torch.equal(load_directivity("omnidirectional"), torch.ones(181, 361))
    # A change of the returned tensor does not change the stored gains.
    cardioid.zero_()
    assert load_directivity("cardioid")[90, 180] == 1


def test_first_order_directivity():
    assert_allclose(first_order_directivity(1), 1, atol=1e-15)
    cardioid = first_order_directivity(0.5)
    # Equal to the pattern of Roomsimove for an elevation of 0.
    assert_allclose(cardioid[90], load_directivity("cardioid")[90], atol=1e-15)
    assert_allclose(cardioid[[0, 180]], 0.5, atol=1e-15)
    patterns = first_order_directivity([1, 0.5, 0])
    assert patterns.shape == (3, 181, 361)
    assert torch.equal(patterns[1], cardioid)


def test_single_is_equal_to_reference():
    config = make_config(0.15)
    h = single(config, SOURCE_XYZ, [30, 10, 5], "cardioid")
    h_reference = roomsimove_single_reference(config, SOURCE_XYZ, [30, 10, 5], "cardioid")
    assert h.shape == h_reference.shape
    assert_allclose(h, h_reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("same_as, gain", [(None, 1), ("matlab", 1), ("python2020", 0)])
@pytest.mark.parametrize("height", [-0.5, 0.5])
def test_source_directly_above_or_below_a_sensor(same_as, gain, height):
    # The azimuth of the sensor is not defined. The version of 2020 uses -180 degrees, and the others use 0.
    config = make_config(0.15)
    x, y, z = config["sensors"][0]["sensor_xyz"]
    source = [x, y, z + height], [0, 0, 0], "cardioid"
    h = single(config, *source, same_as=same_as)
    assert_allclose(h, roomsimove_single_reference(config, *source, same_as), rtol=0, atol=1e-12)
    direct = single(config, *source, same_as=same_as, max_order=0)[:, 0]
    omnidirectional = single(config, source[0], same_as=same_as, max_order=0)[:, 0]
    assert_allclose(direct, gain * omnidirectional, rtol=0, atol=1e-12)


@pytest.mark.parametrize("same_as", ["matlab", "python2020"])
def test_absorption_larger_than_1(same_as):
    with pytest.raises(ValueError, match="larger than 1"):
        single(make_config() | {"Ay2": [1.2] * 7}, SOURCE_XYZ, same_as=same_as)
    # The coefficients for the frequencies above Fs / 2 have no effect.
    config = make_config(fs=8000)
    h = single(config | {"Ay2": [*config["Ay2"][:-1], 1.2]}, SOURCE_XYZ, same_as=same_as)
    assert_allclose(h, single(config, SOURCE_XYZ, same_as=same_as), rtol=0, atol=1e-12)


def test_values_that_are_not_finite(tmp_path):
    table = np.ones((181, 361))
    table[0, 0] = np.nan
    savemat(tmp_path / "gains.mat", {"S3D": table})
    savemat(tmp_path / "complex.mat", {"S3D": np.full((181, 361), 1j)})
    empty = np.empty((181, 361), dtype=object)
    empty.fill(np.zeros(0))
    savemat(tmp_path / "empty.mat", {"S3D": empty})
    cells = np.empty((181, 361, 2), dtype=object)
    cells.fill(1.0)
    savemat(tmp_path / "cells.mat", {"S3D": cells})
    names = ("gains", "complex", "empty", "cells")
    for directivity in (table, *(tmp_path / f"{name}.mat" for name in names)):
        with pytest.raises(ValueError, match="finite"):
            load_directivity(directivity)
    with pytest.raises(ValueError, match="finite"):
        measured_directivity([0], [0], [[1, np.nan]])
    with pytest.raises(ValueError, match="one or more directions"):
        measured_directivity([], [], np.zeros((0, 4)))


def test_unknown_names():
    with pytest.raises(FileNotFoundError):
        load_directivity("cardiod")
    with pytest.raises(ValueError, match="same_as"):
        roomsimove(make_config(0.15), {}, fs=16000, same_as="octave")


def test_shape_of_the_gains(tmp_path):
    with pytest.raises(ValueError, match="shape"):
        load_directivity(np.ones((361, 181)))
    for number, table in enumerate((np.ones((361, 181)), "cardioid", 1.0)):
        path = tmp_path / f"gains{number}.mat"
        savemat(path, {"S3D": table})
        with pytest.raises(ValueError, match="shape"):
            load_directivity(path)
    with pytest.raises(ValueError, match="F_abs"):
        single(make_config(0.15), SOURCE_XYZ, source_dir=np.ones((3, 181, 361)) / 2)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("same_as", [None, "matlab"])
def test_single_is_equal_to_reference_for_random_configurations(seed, same_as):
    # The positions, the orientations, the absorption coefficients, and the directivity gains are random.
    # There are frequencies of 0 Hz and above Fs / 2. The gains of the seed 1 change with the frequency.
    rng = np.random.default_rng(seed)
    room_size = rng.uniform(2, 4, 3)
    gains = rng.uniform(0.2, 1, (5, 181, 361) if seed == 1 else (181, 361))
    config = {
        "Fs": [8000, 11025, 16000][seed],
        "room_size": room_size,
        "F_abs": [0, 250, 1000, 4000, 16000],
        "sensors": [
            {
                "sensor_xyz": rng.uniform(0.05, room_size - 0.05),
                "sensor_off": rng.uniform(-180, 180, 3),
                "sensor_dir_str": ["cardioid", gains][n],
            }
            for n in range(1 + seed % 2)
        ],
    }
    for surface in SURFACES:
        config[surface] = rng.uniform(0.6, 0.9, 5)
    source_xyz = rng.uniform(0.05, room_size - 0.05)
    source_off = rng.uniform(-180, 180, 3)
    h = single(config, source_xyz, source_off, gains, same_as=same_as)
    h_reference = roomsimove_single_reference(config, source_xyz, source_off, gains, same_as)
    assert_allclose(h, h_reference, rtol=0, atol=1e-12 * np.abs(h_reference).max())


@pytest.mark.parametrize(
    "fs, f_abs",
    [
        (8000, [125, 250, 500, 1000, 2000, 4000, 8000]),
        (22050, [125, 250, 500, 1000, 2000, 4000, 8000]),
        (16000, [3200, 8000]),  # 8000 / 3200 = 2.5: the rounding of a tie sets the FIR length.
    ],
)
@pytest.mark.parametrize("same_as", [None, "python2020"])
def test_single_with_frequency_dependent_absorption(fs, f_abs, same_as):
    config = make_config(fs=fs)
    config["F_abs"] = f_abs
    for k, surface in enumerate(SURFACES):
        config[surface] = list(0.5 + 0.05 * k + 0.03 * np.arange(len(f_abs)))
    h = single(config, SOURCE_XYZ, [0, 0, 0], "cardioid", same_as=same_as)
    h_reference = roomsimove_single_reference(config, SOURCE_XYZ, [0, 0, 0], "cardioid", same_as)
    assert_allclose(h, h_reference, rtol=0, atol=1e-12)


def test_measured_directivity():
    # Two sensors with the same pose and a third sensor. The responses contain a delay of 90 samples.
    rng = np.random.default_rng(0)
    azimuth, elevation = rng.uniform(-180, 180, 50), rng.uniform(-90, 90, 50)
    config = make_config(0.15, fs=8000)
    config["sensors"] = [SENSORS[0] | {"sensor_off": [30, 10, 5]}] * 2 + [SENSORS[1]]
    config["sensors"] = [
        sensor
        | {"sensor_dir_str": measured_directivity(azimuth, elevation, rng.standard_normal((50, n)), delay=90)}
        for n, sensor in zip((100, 120, 110), config["sensors"], strict=True)
    ]
    h = single(config, SOURCE_XYZ, [30, 10, 5], "cardioid")
    h_reference = roomsimove_single_reference(config, SOURCE_XYZ, [30, 10, 5], "cardioid")
    assert_allclose(h, h_reference, rtol=0, atol=1e-12)
    # A path with one more position gives the same response for the first position.
    path = make_path(ptime=[0, 1], px=[2.6, 2.61], py=[0.7, 0.7], pz=[1.6, 1.6], pa=[30, 30], pe=[10, 10])
    path |= {"pr": [5, 5], "pd": "cardioid"}
    _, h_path = roomsimove(config, path, fs=8000, device=DEVICE)
    assert_allclose(h_path[:, :, 0].cpu(), h, rtol=0, atol=1e-12)


def test_measured_directivity_selects_the_nearest_direction():
    azimuth, elevation = np.meshgrid(np.arange(0, 360, 30), [-45, 0, 45])
    numbers = torch.arange(36.0)[:, None]
    directivity = measured_directivity(azimuth.ravel(), elevation.ravel(), numbers)
    gains = directivity.responses[directivity.index][..., 0]
    assert gains.shape == (181, 361)
    # The azimuths of 14 and -46 degrees are near 0 and 300 degrees.
    assert gains[90, 180 + 14] == 12 and gains[90, 180 - 46] == 12 + 10 and gains[90 + 40, 180] == 24
    for arguments in ((numbers[:4], 0), (numbers, 1)):
        with pytest.raises(ValueError, match="responses"):
            measured_directivity(azimuth.ravel(), elevation.ravel(), *arguments)


def test_file_with_impulse_responses_of_different_lengths(tmp_path):
    cells = np.empty((181, 361), dtype=object)
    cells.fill(np.array([1.0, 2.0, 3.0]))
    cells[0, 1] = np.array([4.0])
    savemat(tmp_path / "responses.mat", {"S3D": cells})
    directivity = load_directivity(tmp_path / "responses.mat")
    responses = directivity.responses[directivity.index]
    assert responses[0, 0].tolist() == [1, 2, 3] and responses[0, 1].tolist() == [4, 0, 0]
    cells[0, 1] = np.ones((3, 2))
    savemat(tmp_path / "matrix.mat", {"S3D": cells})
    with pytest.raises(ValueError, match="not a matrix"):
        load_directivity(tmp_path / "matrix.mat")


def test_omnidirectional_responses():
    # Responses with one tap of 1 are equal to an omnidirectional sensor.
    config = make_config(0.15)
    config["sensors"] = [sensor | {"sensor_dir_str": "omnidirectional"} for sensor in SENSORS]
    h = single(config, SOURCE_XYZ)
    config["sensors"][0]["sensor_dir_str"] = measured_directivity([0, 180], [0, 0], [[1.0], [1.0]])
    assert_allclose(single(config, SOURCE_XYZ), h, rtol=0, atol=1e-13)


def test_impulse_responses_do_not_change_other_sensors():
    config = make_config(0.15)
    config["sensors"][0]["sensor_dir_str"] = first_order_directivity(np.linspace(0, 1, 7))
    h = single(config, SOURCE_XYZ)
    config["sensors"][1]["sensor_dir_str"] = measured_directivity([0, 180], [0, 0], [[1.0], [2.0]])
    assert_allclose(single(config, SOURCE_XYZ)[:, 0], h[:, 0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("has_responses", [False, True])
def test_gradients(has_responses):
    # The gradients of all the arguments that support them, against finite differences.
    rng = np.random.default_rng(0)
    ratios = torch.tensor(rng.uniform(0.5, 0.9, (3, 7)))
    responses = torch.tensor(rng.uniform(0, 1, (2, 12, 6)))

    def simulate(room_size, absorption, source_xyz, source_off, sensor_xyz, sensor_off, *directivity):
        config = make_config(0.1, fs=8000) | {"room_size": room_size}
        config |= dict(zip(SURFACES, absorption, strict=True))
        source_dir, *patterns = directivity
        if has_responses:
            azimuth = np.arange(0, 360, 30)
            patterns = [measured_directivity(azimuth, 0 * azimuth, x, delay=1) for x in patterns]
        config["sensors"] = [
            dict(zip(("sensor_xyz", "sensor_off", "sensor_dir_str"), values, strict=True))
            for values in zip(sensor_xyz, sensor_off, patterns, strict=True)
        ]
        h = roomsimove_single(config, source_xyz, source_off, source_dir, device=DEVICE)
        return (h[:350] * weight).sum()

    weight = torch.tensor(rng.standard_normal((350, 2)), device=DEVICE)
    inputs = [
        torch.tensor([3.1, 2.7, 2.3]),
        torch.tensor(rng.uniform(0.5, 0.9, (6, 7))),
        torch.tensor([1.1, 0.9, 1.2]),
        torch.tensor([20.3, 10.1, 5.2]),
        # The sensors with impulse responses have the same pose.
        torch.tensor([[2.0, 1.8, 1.3], [2.0, 1.8, 1.3] if has_responses else [2.1, 1.7, 1.4]]),
        torch.tensor([[-30.2, 5.4, 2.3], [-30.2, 5.4, 2.3] if has_responses else [40.1, -5.2, 0.4]]),
        first_order_directivity(ratios[0]),
        *(responses if has_responses else map(first_order_directivity, ratios[1:])),
    ]
    inputs = [x.double().requires_grad_() for x in inputs]
    options = {"eps": 1e-7, "atol": 1e-5, "rtol": 1e-4, "fast_mode": True}
    assert torch.autograd.gradcheck(simulate, inputs, **options, nondet_tol=1e-9)


def test_gradients_of_arguments_without_effect():
    # The orientation has no effect for these patterns, and the gradient is 0.
    config = make_config(0.1)
    source_off, sensor_off = (torch.zeros(3, requires_grad=True) for _ in range(2))
    for pattern in ("omnidirectional", measured_directivity([0, 180], [0, 0], [[1.0], [2.0]])):
        config["sensors"] = [SENSORS[0] | {"sensor_off": sensor_off, "sensor_dir_str": pattern}]
        h = roomsimove_single(config, SOURCE_XYZ, source_off, device=DEVICE)
        gradients = torch.autograd.grad(h.sum(), (source_off, sensor_off))
        assert not any(gradient.any() for gradient in gradients)
    # A table of gains gets its gradient also if all the gains are 1.
    gains = torch.ones(181, 361, requires_grad=True)
    h = roomsimove_single(config, SOURCE_XYZ, source_dir=gains, device=DEVICE)
    assert torch.autograd.grad(h.square().sum(), gains)[0].any()
    # No image source is audible at this distance.
    xyz = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
    responses = torch.tensor([[1e308, 1e308]], dtype=torch.float64, requires_grad=True)
    config = make_config(0.1, fs=100) | {"room_size": [200000, 10, 10], "F_abs": [25, 50]}
    config |= {surface: [0.5, 0.5] for surface in ("Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2")}
    pattern = measured_directivity([0], [0], responses)
    config["sensors"] = [{"sensor_xyz": [100001, 1, 1], "sensor_off": [0, 0, 0], "sensor_dir_str": pattern}]
    h = roomsimove_single(config, xyz, device=DEVICE, max_order=0)
    assert not h.any()
    assert not any(gradient.any() for gradient in torch.autograd.grad(h.sum(), (xyz, responses)))


def test_gradients_along_a_path():
    # The gradient for the breakpoints of the source and the array, against finite differences.
    config = make_config(0.1, fs=8000)
    config["sensors"] = [
        {"sensor_xyz": [0, y, 0], "sensor_off": [90, 0, 0], "sensor_dir_str": "cardioid"} for y in (0.1, -0.1)
    ]
    path = make_path(ptime=[0, 1], px=[2.6, 2.63], py=[0.7, 0.7], pz=[1.6, 1.6]) | {"pd": "cardioid"}

    def simulate(px, pa, array_px):
        array = make_path(ptime=[0, 1], px=array_px, py=[2, 2], pz=[1.5, 1.5], pa=pa)
        _, h = roomsimove(config, path | {"px": px, "pa": pa}, 8000, array, device=DEVICE)
        return h.square().sum()

    inputs = [[2.6, 2.63], [20.2, 22.9], [1.1, 1.12]]
    inputs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs]
    options = {"eps": 1e-7, "atol": 1e-5, "rtol": 1e-4, "fast_mode": True}
    assert torch.autograd.gradcheck(simulate, inputs, **options, nondet_tol=1e-9)


def test_reciprocity():
    # The response is the same if the source and the sensor change places, with their directivity.
    config = make_config(0.15)
    for k, surface in enumerate(SURFACES):
        config[surface] = [0.3 + 0.1 * k] * 7
    a, b = ([1.1, 0.8, 1.3], [25, 10, 5]), ([3.2, 2.1, 1.6], [130, -20, 0])
    pattern = np.random.default_rng(0).uniform(0.2, 1, (2, 181, 361))
    h = []
    for (source, source_dir), (sensor, sensor_dir) in (
        ((a, pattern[0]), (b, pattern[1])),
        ((b, pattern[1]), (a, pattern[0])),
    ):
        sensors = [{"sensor_xyz": sensor[0], "sensor_off": sensor[1], "sensor_dir_str": sensor_dir}]
        h.append(single(config | {"sensors": sensors}, *source, source_dir))
    assert_allclose(h[0], h[1], rtol=0, atol=1e-12)


def test_maximum_order():
    # Only the surface x = 0 reflects the sound. The first reflection is the direct path of a source
    # outside the room, which is possible with same_as.
    config = make_config(0.15)
    for surface in SURFACES:
        config[surface] = [0.36 if surface == "Ax1" else 1.0] * 7
    x, y, z = SOURCE_XYZ
    options = {"source_dir": "omnidirectional", "same_as": "matlab"}
    direct, first, full = (single(config, SOURCE_XYZ, max_order=n, **options) for n in (0, 1, None))
    reflection = single(config, [-x, y, z], max_order=0, **options)
    n = min(len(direct), len(reflection))
    assert_allclose((first - direct)[:n], 0.8 * reflection[:n], rtol=0, atol=1e-15)
    assert_allclose(first, full, rtol=0, atol=1e-15)


def test_speed_of_sound_and_humidity():
    # The dimensions, the speed of sound, and the distance of the air absorption are 1.1 times larger.
    config = make_config(0.15)
    large = config | {"room_size": 1.1 * np.array(config["room_size"])}
    large |= {"speed_of_sound": 1.1 * 343, "humidity": 1.1 * 40}
    large["sensors"] = [s | {"sensor_xyz": 1.1 * np.array(s["sensor_xyz"])} for s in SENSORS]
    h = single(config, SOURCE_XYZ, [30, 10, 5], "cardioid", max_order=2)
    h_large = single(large, 1.1 * np.array(SOURCE_XYZ), [30, 10, 5], "cardioid", max_order=2)
    assert_allclose(1.1 * h_large, h, rtol=0, atol=1e-12)
    absorption = rt60_to_absorption(large["room_size"], 0.15, speed_of_sound=1.1 * 343)
    assert_allclose(absorption, rt60_to_absorption(config["room_size"], 0.15), rtol=1e-14)


def test_check_of_the_positions():
    config = make_config(0.15)
    x, y, z = config["sensors"][0]["sensor_xyz"]
    for source_xyz, message in (([2.6, 0.7, 2.6], "source"), ([x + 0.04, y, z], "5 cm")):
        with pytest.raises(ValueError, match=message):
            single(config, source_xyz)
        single(config, source_xyz, same_as="matlab")
    path = make_path(ptime=[0, 1], px=[1, 1], py=[1, 1], pz=[1, 1]) | {"pd": "omnidirectional"}
    with pytest.raises(ValueError, match="sensors"):  # The array rotates about the origin of the room.
        roomsimove(config, path, 16000, make_path(ptime=[0, 1], pa=[0, 90]), device=DEVICE)


def test_file_that_changes(tmp_path):
    for gain in (1, 0.5):
        savemat(tmp_path / "gains.mat", {"S3D": np.full((181, 361), gain)})
        assert (load_directivity(tmp_path / "gains.mat") == gain).all()


@pytest.mark.parametrize(
    "values, message",
    [
        ({"Ay2": [1.2] * 7}, "Ay2"),
        ({"Ax1": [-0.1] * 7}, "Ax1"),
        ({"Az1": [0.5] * 8}, "one value for each frequency"),
        ({"F_abs": [125, 500, 250, 1000, 2000, 4000, 8000]}, "ascending"),
        ({"F_abs": 100 * np.arange(125, 132)}, "first frequency"),
        (dict.fromkeys(SURFACES, [0] * 7), "infinite"),
        ({"humidity": 0}, "humidity"),
        ({"Fs": np.inf}, "Fs"),
        ({"F_abs": []}, "one frequency"),
        ({"room_size": [4.45, 3.55]}, "room_size"),
        ({"room_size": [4.45, 3.55, 0]}, "room dimensions"),
        ({"sensors": []}, "one sensor"),
        ({"sensors": [SENSORS[0] | {"sensor_off": [np.nan, 0, 0]}]}, "sensor_off"),
        ({"speed_of_sound": -343}, "speed_of_sound"),
    ],
)
def test_check_of_the_configuration(values, message):
    with pytest.raises(ValueError, match=message):
        single(make_config() | values, SOURCE_XYZ)


def test_check_of_the_arguments():
    for max_order in (-1, 1.5, np.inf):
        with pytest.raises(ValueError, match="max_order"):
            single(make_config(), SOURCE_XYZ, max_order=max_order)
    with pytest.raises(ValueError, match="source_xyz"):
        single(make_config(), SOURCE_XYZ[:2])
    with pytest.raises(ValueError, match="source_off"):
        single(make_config(), SOURCE_XYZ, [np.inf, 0, 0])
    path = make_path(ptime=[0, 1], px=[2.6, 2.6], py=[0.7, 0.7], pz=[1.6, 1.6]) | {"pd": "omnidirectional"}
    with pytest.raises(ValueError, match="fs"):
        roomsimove(make_config(), path, 8000, device=DEVICE)
    with pytest.raises(ValueError, match="ptime"):
        roomsimove(make_config(), path | {"ptime": [1, 0]}, 16000, device=DEVICE)
    with pytest.raises(ValueError, match="same number of values"):
        roomsimove(make_config(), path | {"ptime": [0, 1, 2]}, 16000, device=DEVICE)
    with pytest.raises(ValueError, match="pa must be finite"):
        roomsimove(make_config(), path | {"pa": [0, np.nan]}, 16000, device=DEVICE)
    for values in ({"pa": [0]}, {"ptime": [0]}, {"ptime": [0, 1, 2]}):
        with pytest.raises(ValueError, match="same number of values"):
            roomsimove(make_config(), path | values, 16000, device=DEVICE, same_as="matlab")
    with pytest.raises(ValueError, match="fs"):
        roomsimove_apply([0, 1], np.ones((4, 1, 2)), np.ones(100), 0)
    for time, message in (([0, 1, 2], "one value"), ([1, 0], "ascending")):
        with pytest.raises(ValueError, match=message):
            roomsimove_apply(time, np.ones((4, 1, 2)), np.ones(100), 16000)


def test_types_of_the_numbers():
    config = make_config() | {"speed_of_sound": 343, "humidity": 40}
    h = single(config, SOURCE_XYZ, max_order=2)
    for scalar in (np.float32, torch.tensor):
        other = config | {"Fs": scalar(16000), "speed_of_sound": scalar(343), "humidity": scalar(40)}
        assert np.array_equal(single(other, SOURCE_XYZ, max_order=scalar(2)), h)
    azimuth, responses = np.arange(0, 360, 10), np.ones((36, 1))
    index, other = (
        measured_directivity(azimuth.astype(dtype), np.zeros(36, dtype), responses).index
        for dtype in (np.float64, np.float32)
    )
    assert torch.equal(index, other)
    h, signal = np.random.default_rng(0).standard_normal((4, 1, 3)), np.ones(20000)
    x = [roomsimove_apply([0, 0.3, 1.1], h, signal, fs) for fs in (16000, np.float32(16000))]
    assert torch.equal(*x)


def test_level_of_the_direct_path():
    # Without reflections, the pattern of the source multiplies the omnidirectional response.
    config = make_config() | {"sensors": SENSORS[:1]}
    for surface in SURFACES:
        config[surface] = [1.0] * 7
    x, y, z = SENSORS[0]["sensor_xyz"]
    for angle in range(0, 360, 30):
        source_xyz = [x + np.cos(np.deg2rad(angle)), y + np.sin(np.deg2rad(angle)), z]
        # The sensor is in the direction angle + 180. The cardioid has the gain (1 + cos) / 2.
        gain = 0.5 * (1 + np.cos(np.deg2rad(angle + 180 - 60)))
        h = single(config, source_xyz, [60, 0, 0], "cardioid")
        assert_allclose(h, gain * single(config, source_xyz), rtol=0, atol=1e-12)


def test_result_does_not_depend_on_the_batches(monkeypatch):
    # Absorption that changes with the surface and the frequency, and a path of 6 cm.
    config = make_config(0.15)
    for k, surface in enumerate(SURFACES):
        config[surface] = list(0.4 + 0.05 * k + 0.03 * np.arange(7))
    source_config = {"ptime": [0, 1], "px": [2.6, 2.545], "py": [0.7, 0.7], "pz": [1.6, 1.6]}
    source_config |= {"pa": [30, 30], "pe": [10, 10], "pr": [5, 5], "pd": "cardioid"}
    _, h = roomsimove(config, source_config, fs=16000, device=DEVICE)
    # One position in each batch.
    monkeypatch.setattr("torch_roomsimove.image_sources.MAX_MOMENTS", 1)
    _, h_small_batches = roomsimove(config, source_config, fs=16000, device=DEVICE)
    assert h.shape[2] == 7
    assert_allclose(h_small_batches.cpu(), h.cpu(), rtol=0, atol=1e-12)


def test_gradient_does_not_depend_on_the_batches(monkeypatch):
    gradients = []
    for limits in ({}, {"MAX_MOMENTS": 1, "MAX_AMPLITUDES": 100}):
        for name, limit in limits.items():
            monkeypatch.setitem(getattr(kernels_torch, name), DEVICE, limit)
        source_xyz = torch.tensor([2.6, 0.7, 1.6], dtype=torch.float64, requires_grad=True)
        h = roomsimove_single(make_config(0.1), source_xyz, [30, 0, 0], "cardioid", device=DEVICE)
        h.square().sum().backward()
        gradients.append(source_xyz.grad)
    assert gradients[0].abs().max() > 0
    assert_allclose(*gradients, rtol=1e-10)


def test_single_anechoic():
    # An absorption of 1 gives the direct path only.
    config = make_config()
    for surface in SURFACES:
        config[surface] = [1.0] * 7
    h = single(config, SOURCE_XYZ)
    with np.errstate(divide="ignore"):
        h_reference = roomsimove_single_reference(config, SOURCE_XYZ)
    assert_allclose(h, h_reference, rtol=0, atol=1e-12)
    delay = 16000 / 343 * np.linalg.norm(np.array(SOURCE_XYZ) - [2.0, 2.0, 1.4])
    assert abs(np.argmax(np.abs(h[:, 0])) - delay) <= 1


@pytest.mark.parametrize("same_as", [None, "matlab", "python2020"])
def test_rounding_of_ties(same_as):
    # The direct path is 40.5 samples. The azimuth and the elevation at the sensor are 0.5 degrees.
    config = make_config()
    for surface in SURFACES:
        config[surface] = [1.0] * 7
    gains = np.random.default_rng(0).uniform(0.2, 1, (181, 361))
    for angles in ([0, 0, 0], [-0.5, 0, 0], [0, -0.5, 0]):
        config["sensors"] = [{"sensor_xyz": [0.125, 1, 1], "sensor_off": angles, "sensor_dir_str": gains}]
        h = single(config, [0.99321875, 1, 1], same_as=same_as)
        with np.errstate(divide="ignore"):
            h_reference = roomsimove_single_reference(config, [0.99321875, 1, 1], same_as=same_as)
        assert_allclose(h, h_reference, rtol=0, atol=1e-12)


def test_first_position_of_the_matlab_version():
    # The filter length is that of the second position. The high-pass filter has a long response.
    config = make_config(fs=8000) | {"room_size": [20, 4, 3]}
    for surface in SURFACES:
        config[surface] = [1.0] * 7
    config["sensors"] = [SENSORS[0] | {"sensor_xyz": [1, 1, 1.5]}]
    path = make_path(ptime=[0, 0], px=[2, 15], py=[1, 1], pz=[1.5, 1.5])
    h, h_half = (
        roomsimove(config, path | {"pd": gains}, 8000, device=DEVICE, same_as="matlab")[1].cpu()[:, 0, 0]
        for gains in (np.ones((181, 361)), np.full((181, 361), 0.5))
    )
    assert_allclose(h_half, h / 2, rtol=0, atol=1e-15)


def make_path(**values):
    """Return a path with zeros for the missing keys."""
    zeros = [0] * len(values["ptime"])
    return {key: zeros for key in ("px", "py", "pz", "pa", "pe", "pr")} | values


def test_moving_source_sampling():
    config = make_config()
    source_config = make_path(
        ptime=[0, 1, 2, 3], px=[2.6, 2.6, 2.575, 2.575], py=[0.7] * 4, pz=[1.6] * 4, pa=[90, 90, 90, 88]
    )
    # No movement, then 2.5 cm in three steps (1 cm or less), then 2 degrees in two steps.
    time, h = roomsimove(config, source_config | {"pd": "cardioid"}, fs=16000, device=DEVICE)
    assert_allclose(time.cpu(), [0, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 2.5, 3], rtol=0, atol=1e-12)
    assert h.shape[1:] == (3, 7)
    assert torch.equal(h[:, :, 0], h[:, :, 1])
    poses = [(0, 2.6, 90), (3, (2.6 + 2 * 2.575) / 3, 90), (4, 2.575, 90), (5, 2.575, 89), (6, 2.575, 88)]
    for n, x, azimuth in poses:
        expected = single(config, [x, 0.7, 1.6], [azimuth, 0, 0], "cardioid")
        assert_allclose(h[:, :, n].cpu(), expected, rtol=0, atol=1e-12)
    # The rotation has no effect on an omnidirectional source.
    time, h = roomsimove(config, source_config | {"pd": "omnidirectional"}, fs=16000, device=DEVICE)
    assert_allclose(time.cpu(), [0, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 3], rtol=0, atol=1e-12)
    assert torch.equal(h[:, :, 4], h[:, :, 5])
    # A gradient does not change the sampling instants.
    gains = torch.ones(181, 361, requires_grad=True)
    time_with_gradient, _ = roomsimove(config, source_config | {"pd": gains}, fs=16000, device=DEVICE)
    assert torch.equal(time_with_gradient, time)


@pytest.mark.parametrize("same_as", [None, "matlab"])
def test_diagonal_movement(same_as):
    # The movement has a length of 11 cm. MATLAB R2026b also divides it into 11 steps.
    path = make_path(ptime=[0, 1], px=[1.65, 1.67], py=[2.55, 2.61], pz=[0.89, 0.80])
    path["pd"] = "omnidirectional"
    time, _ = roomsimove(make_config(), path, fs=16000, device=DEVICE, same_as=same_as)
    assert len(time) == 12


def test_gradient_of_the_gains_after_a_rotation():
    # The gains of 1 make the responses at the two breakpoints equal, but not their gradients.
    config, off = make_config(0.1), [[0, 0, 0], [90, 0, 0]]
    ratio = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    path = make_path(ptime=[0, 1], px=[2.6, 2.6], py=[0.7, 0.7], pz=[1.6, 1.6], pa=[0, 90])
    time, h = roomsimove(config, path | {"pd": first_order_directivity(ratio)}, 16000, device=DEVICE)
    assert time.tolist() == [0, 1]
    for n in range(2):
        gains = first_order_directivity(ratio)
        expected = roomsimove_single(config, SOURCE_XYZ, off[n], gains, device=DEVICE)
        gradients = (
            torch.autograd.grad(x.square().sum(), ratio, retain_graph=True)[0] for x in (h[:, :, n], expected)
        )
        assert_allclose(*gradients, rtol=1e-9)


def test_gradient_of_a_sensor_at_the_center_of_an_array_that_turns():
    # The sensor does not move. The responses at the two breakpoints are thus equal, but not their gradients.
    xyz = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    sensor = {"sensor_xyz": xyz, "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"}
    config = make_config(0.1) | {"sensors": [sensor]}
    source = make_path(ptime=[0, 1], px=[2.6, 2.6], py=[0.7, 0.7], pz=[1.6, 1.6]) | {"pd": "omnidirectional"}
    array = make_path(ptime=[0, 1], px=[2.0, 2.0], py=[1.5, 1.5], pz=[1.4, 1.4], pa=[0, 90])
    time, h = roomsimove(config, source, 16000, array, device=DEVICE)
    assert time.tolist() == [0, 1]
    first, last = (
        torch.autograd.grad(h[:, :, n].square().sum(), xyz, retain_graph=True)[0] for n in range(2)
    )
    # The front of the array is the direction +x at the start, and +y at the end.
    assert_allclose(last, [first[1], -first[0], first[2]], rtol=1e-9)


def test_moving_source_and_moving_array():
    # A talker and a listener move, and turn their heads. The array has two sensors, one on each side.
    config = make_config(0.1)
    config["sensors"] = [
        {"sensor_xyz": [0.05, 0.08, 0], "sensor_off": [90, 0, 0], "sensor_dir_str": "cardioid"},
        {"sensor_xyz": [0.05, -0.08, 0], "sensor_off": [-90, 0, 0], "sensor_dir_str": "cardioid"},
    ]
    source_config = make_path(ptime=[0, 1], px=[3.0, 3.04], py=[1, 1], pz=[1.6, 1.6], pa=[170, 190])
    array_config = make_path(ptime=[0.5, 1.5], px=[1, 1], py=[2, 1.95], pz=[1.5, 1.5], pa=[0, -30])
    time, h = roomsimove(config, source_config | {"pd": "cardioid"}, 16000, array_config, device=DEVICE)
    time = time.cpu().numpy()
    assert time[0] == 0 and time[-1] == 1.5 and np.all(np.diff(time) > 0) and {0.5, 1.0} <= set(time)
    for n in range(0, len(time), 5):
        s, a = min(time[n], 1), max(time[n] - 0.5, 0)
        azimuth = np.deg2rad(-30 * a)
        front, left = [np.cos(azimuth), np.sin(azimuth), 0], [-np.sin(azimuth), np.cos(azimuth), 0]
        sensors = []
        for side in (1, -1):
            xyz = np.array([1, 2 - 0.05 * a, 1.5]) + 0.05 * np.array(front) + side * 0.08 * np.array(left)
            sensors.append({"sensor_xyz": xyz, "sensor_off": [90 * side - 30 * a, 0, 0]})
            sensors[-1]["sensor_dir_str"] = "cardioid"
        expected = roomsimove_single_reference(
            config | {"sensors": sensors}, [3 + 0.04 * s, 1, 1.6], [170 + 20 * s, 0, 0], "cardioid"
        )
        # The filter length is the same for all the instants.
        assert_allclose(h[: len(expected), :, n].cpu(), expected[: len(h)], rtol=0, atol=1e-12)


def test_static_array_with_an_orientation():
    # The front of the array is up (elevation of 90 degrees), then the roll moves its right side down.
    config = make_config(0.1)
    sensor = {"sensor_xyz": [0.1, 0, 0], "sensor_off": [0, 0, 0], "sensor_dir_str": "cardioid"}
    source_config = make_path(ptime=[0], px=[2.6], py=[0.7], pz=[1.6]) | {"pd": "omnidirectional"}
    for xyz, off, expected_xyz in [
        ([0.1, 0, 0], [40, 90, 0], [2, 1.5, 1.5]),
        ([0, -0.1, 0], [0, 0, 90], [2, 1.5, 1.3]),
        ([0, 0.1, 0], [90, 0, 0], [1.9, 1.5, 1.4]),
    ]:
        pose = dict(zip(("px", "py", "pz", "pa", "pe", "pr"), np.array([[2, 1.5, 1.4, *off]]).T, strict=True))
        array_config = {"ptime": [0], **pose}
        relative = config | {"sensors": [sensor | {"sensor_xyz": xyz}]}
        _, h = roomsimove(relative, source_config, 16000, array_config, device=DEVICE)
        absolute = config | {"sensors": [sensor | {"sensor_xyz": expected_xyz, "sensor_off": off}]}
        assert_allclose(h[:, :, 0].cpu(), single(absolute, SOURCE_XYZ), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="array_config"):
        roomsimove(relative, source_config, 16000, array_config, device=DEVICE, same_as="matlab")


def test_python_version_of_2020():
    # During a movement, the source has the orientation of the next breakpoint, without mirroring. If the
    # position does not change, the orientation does not change.
    source_config = make_path(
        ptime=[0, 0.1, 0.2], px=[2.6, 2.615, 2.615], py=[0.7] * 3, pz=[1.6] * 3, pa=[0, 60, 90]
    )
    source_config["pd"] = "cardioid"
    time, h = roomsimove(make_config(0.1), source_config, 16000, device=DEVICE, same_as="python2020")
    assert_allclose(time.cpu(), [0, 0.05, 0.1, 0.2], atol=1e-15)
    for n, (px, pa) in enumerate([(2.6, 0), (2.6075, 60), (2.615, 60), (2.615, 60)]):
        expected = roomsimove_single_reference(
            make_config(0.1), [px, 0.7, 1.6], [pa, 0, 0], "cardioid", "matlab"
        )
        assert_allclose(h[:, :, n].cpu(), expected, rtol=0, atol=1e-12)


def test_filter_changes_at_equal_times():
    # With a unit impulse response, the output is the input: no sample is lost or filtered twice.
    s = torch.ones(32000, dtype=torch.float64)
    x = roomsimove_apply([0, 0.1, 0.1, 2], torch.ones(1, 1, 4, dtype=torch.float64), s, 16000)
    assert_allclose(x, torch.ones_like(x), rtol=0, atol=1e-12)
    x = roomsimove_apply([0.3 / 3, 0.1], torch.ones(1, 1, 2, dtype=torch.float64), s, 16000)
    assert_allclose(x.sum(), 1, rtol=0, atol=1e-12)
    x = roomsimove_apply([3 / 16000] * 2, torch.ones(1, 1, 2, dtype=torch.float64), s, 16000)
    assert not x.any()


@pytest.mark.parametrize("same_as", [None, "matlab", "python2020"])
def test_ascending_order_of_the_sampling_instants(same_as):
    # The interpolation of the instants gives 0.10000000000000002 and then 0.1.
    path = make_path(ptime=[0, 0.1, 0.1, 1], px=[2, 2, 2.089, 2.3], py=[2] * 4, pz=[1.6] * 4)
    path["pd"] = "omnidirectional"
    time, h = roomsimove(make_config(0.1), path, 16000, device=DEVICE, same_as=same_as)
    assert (np.diff(time.cpu()) >= 0).all()
    roomsimove_apply(time, h, np.ones(16000), 16000)
    path["ptime"] = [0, 1, 0.5, 2]
    with pytest.raises(ValueError, match="ascending"):
        roomsimove(make_config(0.1), path, 16000, device=DEVICE, same_as=same_as)


def test_gains_above_half_the_sampling_frequency():
    # The source turns. Its pattern is omnidirectional at the frequencies that the simulation uses.
    path = make_path(ptime=[0, 1], px=[2, 2.015], py=[2, 2], pz=[1.6, 1.6], pa=[0, 90])
    config = {**make_config(0.1), "Fs": 8000}
    n_used = np.sum(np.asarray(config["F_abs"]) <= 4000)
    results = []
    for last in (1, 0.5):
        path["pd"] = first_order_directivity([1.0] * n_used + [last] * (len(config["F_abs"]) - n_used))
        results.append(roomsimove(config, path, 8000, device=DEVICE))
    (time, h), (expected_time, expected_h) = results
    assert torch.equal(time, expected_time)
    assert_allclose(h.cpu(), expected_h.cpu(), rtol=0, atol=1e-12)


def test_breakpoints_with_equal_times():
    # An array that does not move has no effect, also if the source changes its pose in no time.
    source_config = make_path(
        ptime=[0, 0, 0.1], px=[2.5, 2.6, 2.6], py=[0.7] * 3, pz=[1.6] * 3, pa=[0, 90, 90]
    )
    source_config["pd"] = "cardioid"
    array_config = make_path(ptime=[0, 0.05], px=[0, 0])
    _, h = roomsimove(make_config(0.1), source_config, 16000, device=DEVICE)
    _, h_array = roomsimove(make_config(0.1), source_config, 16000, array_config, device=DEVICE)
    assert_allclose(h_array[:, :, [0, -1]].cpu(), h[:, :, [0, -1]].cpu(), rtol=0, atol=1e-12)
    # At the time of two or more breakpoints, the interpolation gives the pose of the last one.
    poses = interpolate_poses(np.array([-1, 0, 0.5, 1, 2]), np.array([0, 0, 1, 1]), torch.eye(4)[:, :3])
    assert_allclose(poses, [[1, 0, 0], [0, 1, 0], [0, 0.5, 0.5], [0, 0, 0], [0, 0, 0]])


@pytest.mark.parametrize("same_as", [None, "matlab"])
def test_direct_path_longer_than_the_reverberation(same_as):
    # Only the two walls next to the path reflect the sound. Many reflections are near the direct path.
    config = make_config(fs=8000) | {
        "room_size": [30, 1, 1],
        "sensors": [SENSORS[0] | {"sensor_xyz": [28, 0.6, 0.5]}],
    }
    for surface in SURFACES:
        config[surface] = [0.001 if surface in ("Ay1", "Ay2") else 1.0] * 7
    h = single(config, [2, 0.4, 0.4], same_as=same_as)
    h_reference = roomsimove_single_reference(config, [2, 0.4, 0.4], same_as=same_as)
    assert_allclose(h, h_reference, rtol=0, atol=1e-12)


def test_long_path_in_an_anechoic_room():
    # The filter length covers the longest direct path. The distance of the source is 2 m, then 40 m.
    config = make_config() | {"room_size": [50, 50, 50]}
    for surface in SURFACES:
        config[surface] = [1.0] * 7
    config["sensors"] = [SENSORS[0] | {"sensor_xyz": [5, 5, 5]}]
    source_config = make_path(ptime=[0, 0], px=[7, 45], py=[5, 5], pz=[5, 5]) | {"pd": "omnidirectional"}
    _, h = roomsimove(config, source_config, 16000, device=DEVICE)
    h = h.cpu().numpy()
    for n, distance in ((0, 2), (-1, 40)):
        assert abs(np.argmax(np.abs(h[:, 0, n])) - 16000 / 343 * distance) <= 1


def test_animation(tmp_path):
    image = pytest.importorskip("PIL.Image")
    animation = pytest.importorskip("torch_roomsimove.animation")
    source_config = make_path(ptime=[0, 0.5], px=[2.6, 2.7], py=[0.7, 0.7], pz=[1.6, 1.6], pa=[0, 90])
    array_config = make_path(ptime=[0, 0.5], px=[0, 0.1], pa=[0, 5])
    args = make_config(), source_config | {"pd": "cardioid"}
    animation.animate_poses(*args, tmp_path / "poses.gif", array_config, fps=10)
    assert image.open(tmp_path / "poses.gif").n_frames == 6
    animation.animate_poses(*args, tmp_path / "poses.png", time=0.25)
    assert (tmp_path / "poses.png").stat().st_size > 0
    with pytest.raises(ValueError, match="time"):
        animation.animate_poses(*args, tmp_path / "poses.png")


def test_gradients_of_apply():
    generator = torch.Generator().manual_seed(0)
    options = {"generator": generator, "dtype": torch.float64}
    h, signal = (torch.randn(shape, **options).to(DEVICE).requires_grad_() for shape in ((6, 2, 3), (40,)))
    assert torch.autograd.gradcheck(lambda *x: roomsimove_apply([0, 0.02, 0.04], *x, 1000), (h, signal))
    y = roomsimove_apply(
        [1, 1.02, 1.04], 1e308 * h, signal, 1000
    )  # The path starts after the end of the signal.
    assert not y.any()
    assert not any(gradient.any() for gradient in torch.autograd.grad(y.sum(), (h, signal)))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_apply_static_source_is_a_convolution(dtype):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((50, 2))
    signal = rng.standard_normal(1600).astype(dtype)
    x = roomsimove_apply([0, 0.1], torch.tensor(np.stack([h, h], axis=-1), device=DEVICE), signal, 16000)
    # The computation uses double precision for a signal in single precision.
    expected = np.stack([np.convolve(signal.astype(float), h[:, c])[:1600] for c in range(2)], axis=1)
    assert x.shape == (1600, 2)
    assert_allclose(x.cpu(), expected, rtol=0, atol=1e-12)


def test_apply_is_equal_to_loop_implementation():
    # Direct implementation of roomsimove_apply.m with one convolution for each impulse response.
    rng = np.random.default_rng(1)
    fs, filter_length, n_sensors, n_instants = 8000, 40, 2, 5
    time = np.array([0.01, 0.05, 0.1, 0.17, 0.25])
    filters = rng.standard_normal((filter_length, n_sensors, n_instants))
    signal = rng.standard_normal(2100)
    factor = 3
    itime = np.zeros((n_instants - 1) * factor + 2)
    ifilters = np.zeros((filter_length, n_sensors, (n_instants - 1) * factor + 1))
    itime[0], itime[-1] = time[0], time[-1]
    ifilters[:, :, 0] = filters[:, :, 0]
    for n in range(1, n_instants):
        for i in range(1, factor + 1):
            itime[(n - 1) * factor + i] = ((factor - i + 0.5) * time[n - 1] + (i - 0.5) * time[n]) / factor
            ifilters[:, :, (n - 1) * factor + i] = (
                (factor - i) * filters[:, :, n - 1] + i * filters[:, :, n]
            ) / factor
    expected = np.zeros((len(signal) + filter_length - 1, n_sensors))
    for n in range((n_instants - 1) * factor + 1):
        tmin = int(max(0, np.floor(itime[n] * fs)))
        tmax = int(min(len(signal), np.floor(itime[n + 1] * fs)))
        for c in range(n_sensors):
            expected[tmin : tmax + filter_length - 1, c] += np.convolve(ifilters[:, c, n], signal[tmin:tmax])
    x = roomsimove_apply(time, torch.tensor(filters, device=DEVICE), signal, fs).cpu().numpy()
    assert_allclose(x, expected[: len(signal)], rtol=0, atol=1e-12)
    # The function filters the samples from time[0] * fs to time[-1] * fs only.
    assert np.all(x[: int(time[0] * fs)] == 0)
    # The function reads only the first part of the path for a short signal.
    short = roomsimove_apply(time, torch.tensor(filters, device=DEVICE), signal[:700], fs).cpu().numpy()
    assert_allclose(short, x[:700], rtol=0, atol=1e-12)
    assert not roomsimove_apply(time, torch.tensor(filters), signal[:50], fs).any()
    assert np.all(x[int(time[-1] * fs) + filter_length :] == 0)
