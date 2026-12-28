# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Loop implementation of roomsimove_single, used as the reference in the tests.

This file has the structure of roomsimove_single.m (Roomsimove 1.4): it computes one image source at a
time, with numpy.interp, numpy.fft.ifft, and scipy.signal.lfilter. It applies the directivity gains in
the frequency domain, together with the reflections. There are three additions: the option same_as
(see the package), gains that change with the frequency, and the delay of measured impulse responses. The
file is slow. It does not use the functions of the package, only its MAT-files and the data in
DirectionalResponses. The package must give the same result.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import interpn
from scipy.io import loadmat
from scipy.signal import lfilter

DATA_DIR = Path(__file__).parents[1] / "src" / "torch_roomsimove" / "data"


def matlab_round(x):
    """Round half away from zero, as the MATLAB function round does."""
    integer = np.trunc(x)
    return integer + (x - integer >= 0.5) - (x - integer <= -0.5)


def load_directivity(directivity):
    if isinstance(directivity, str):
        directivity = np.array(loadmat(DATA_DIR / f"{directivity}.mat", squeeze_me=True)["S3D"], dtype=float)
    directivity = np.asarray(directivity, dtype=float)
    return directivity if directivity.ndim == 3 else directivity[None]


def rotation_matrix(off):
    c_psi, s_psi = np.cos(np.pi / 180 * off[0]), np.sin(np.pi / 180 * off[0])
    c_theta, s_theta = np.cos(-np.pi / 180 * off[1]), np.sin(-np.pi / 180 * off[1])
    c_phi, s_phi = np.cos(np.pi / 180 * off[2]), np.sin(np.pi / 180 * off[2])
    return np.array(
        [
            [c_theta * c_psi, c_theta * s_psi, -s_theta],
            [
                s_phi * s_theta * c_psi - c_phi * s_psi,
                s_phi * s_theta * s_psi + c_phi * c_psi,
                s_phi * c_theta,
            ],
            [
                c_phi * s_theta * c_psi + s_phi * s_psi,
                c_phi * s_theta * s_psi - s_phi * c_psi,
                c_phi * c_theta,
            ],
        ]
    )


def directivity_gain(gains, xyz, F_index, round_half):
    """Return the gain for each frequency, for a vector in the axes of the source or the sensor.

    The function round_half rounds the angles. If it is None, the gain is the bilinear interpolation
    between four entries of the table.
    """
    gains = gains[F_index if len(gains) > 1 else 0]
    x, y, z = xyz
    elevation = np.arctan(z / (np.sqrt(x**2 + y**2) + np.finfo(float).eps))
    azimuth = np.arctan2(y, x)
    if round_half is None:
        grid = np.arange(-90, 91), np.arange(-180, 181)
        point = elevation * 180 / np.pi, azimuth * 180 / np.pi
        return interpn(grid, np.moveaxis(gains, (-2, -1), (0, 1)), point)[0]
    e_index = int(round_half(elevation * 180 / np.pi) + 90)
    a_index = int(round_half(azimuth * 180 / np.pi) + 180)
    return gains[..., e_index, a_index]


def roomsimove_single_reference(
    room_sensor_config, source_xyz, source_off=None, source_dir="omnidirectional", same_as=None
):
    round_half = np.rint if same_as == "python2020" else matlab_round
    round_angle = None if same_as is None else round_half
    source_xyz = np.asarray(source_xyz, dtype=float)
    source_dir = load_directivity(source_dir)
    if source_off is None:
        source_off = np.zeros(3)
    tm_source = rotation_matrix(source_off)

    Fs = room_sensor_config["Fs"]
    room_size = np.asarray(room_sensor_config["room_size"], dtype=float)
    F_abs = np.asarray(room_sensor_config["F_abs"], dtype=float)
    A = np.asarray([room_sensor_config[k] for k in ["Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2"]], dtype=float)
    A = A[:, F_abs <= Fs / 2]
    F_abs = F_abs[F_abs <= Fs / 2]
    if F_abs[0] != 0:
        A = np.vstack((A.T[0], A.T)).T
        F_abs = np.hstack((0, F_abs))
    if F_abs[-1] != Fs / 2:
        A = np.vstack((A.T, A.T[-1])).T
        F_abs = np.hstack((F_abs, Fs / 2))
    RR = len(F_abs)
    F_index = [np.flatnonzero(np.asarray(room_sensor_config["F_abs"]) <= f)[-1:] for f in F_abs]
    F_index = [i.item() if len(i) else 0 for i in F_index]
    bx1, bx2, by1, by2, bz1, bz2 = np.sqrt(1 - A)

    sensors = room_sensor_config["sensors"]
    sensor_xyz = np.stack([np.asarray(s["sensor_xyz"], dtype=float) for s in sensors])
    tm_sensor = np.stack([rotation_matrix(s["sensor_off"]) for s in sensors])
    channels = len(sensors)

    m_air = 6.875e-4 * (F_abs / 1000) ** 1.7
    atten_air = np.exp(-0.5 * m_air)
    Lx, Ly, Lz = room_size
    V_room = Lx * Ly * Lz
    S = 2 * (Lx * Lz + Ly * Lz + Lx * Ly)
    Se = Ly * Lz * (A[0] + A[1]) + Lx * Lz * (A[2] + A[3]) + Lx * Ly * (A[4] + A[5])
    a_bar = Se / S
    RT60 = 0.1611 * V_room / (4 * m_air * V_room - S * np.log(1 - a_bar))

    Two_pi = 2 * np.pi
    T = 1 / Fs
    nyquist = Fs / 2
    Fs_c = Fs / 343

    H_length = np.floor(max(RT60) * Fs)
    delay_s = Fs_c * np.sqrt(np.sum((source_xyz - sensor_xyz) ** 2, axis=1))
    _range = H_length / Fs_c
    H_length = int(max((H_length, np.ceil(max(delay_s)) + 200)))
    if same_as is None:
        _range = H_length / Fs_c
    order_x, order_y, order_z = [int(np.ceil(_range / (2 * L))) for L in [Lx, Ly, Lz]]
    n_isources = (2 * order_x + 1) * (2 * order_y + 1) * (2 * order_z + 1) * 8

    N_frac = 32
    Tw = N_frac * T
    Two_pi_Tw = Two_pi / Tw
    t = np.arange(-Tw / 2, Tw / 2 + T, T)
    assert len(t) == N_frac + 1
    pad_frac = np.zeros(N_frac)

    w = 2 * np.pi * 20
    r1 = np.exp(-w * T)
    r2 = r1
    b1 = -(1 + r2)
    b2 = r2
    a1 = 2 * r1 * np.cos(w * T)
    a2 = -r1 * r1
    HP_gain = (1 - b1 + b2) / (1 + a1 - a2)
    b_HP = np.asarray([1, b1, b2]) / HP_gain
    a_HP = np.asarray([1, -a1, -a2])

    Two_Lx, Two_Ly, Two_Lz = 2 * Lx, 2 * Ly, 2 * Lz
    isource_ident = np.asarray(
        [
            [-1, -1, -1],
            [-1, -1, +1],
            [-1, +1, -1],
            [-1, +1, +1],
            [+1, -1, -1],
            [+1, -1, +1],
            [+1, +1, -1],
            [+1, +1, +1],
        ]
    )
    surface_coeff = np.asarray(
        [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
    )
    qq, jj, kk = surface_coeff[:, 0], surface_coeff[:, 1], surface_coeff[:, 2]
    F_abs_N = F_abs / nyquist
    N_refl = int(2 * round_half(nyquist / F_abs[1]))
    Half_I = int(N_refl / 2)
    Half_I_plusone = Half_I + 1
    window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(0, N_refl + 1) / N_refl))

    isource_xyz = np.zeros((3, n_isources))
    refl = np.zeros((RR, n_isources))
    mirror = np.ones((3, n_isources))
    xx, yy, zz = [isource_ident[:, i] * source_xyz[i] for i in range(3)]
    xx_yy_zz = np.asarray([xx, yy, zz])
    n_images = -1
    for n in range(-order_x, order_x + 1):
        bx2_abs_n = bx2 ** np.abs(n)
        Two_n_Lx = n * Two_Lx
        for l in range(-order_y, order_y + 1):
            bx2y2_abs_nl = bx2_abs_n * (by2 ** np.abs(l))
            Two_l_Ly = l * Two_Ly
            for m in range(-order_z, order_z + 1):
                bx2y2z2_abs_nlm = bx2y2_abs_nl * (bz2 ** np.abs(m))
                Two_m_Lz = m * Two_Lz
                Two_nlm_Lxyz = np.asarray([Two_n_Lx, Two_l_Ly, Two_m_Lz])
                for permu in range(8):
                    n_images = n_images + 1
                    isource_xyz[:, n_images] = Two_nlm_Lxyz - xx_yy_zz[:, permu]
                    if same_as is None:
                        mirror[:, n_images] = -isource_ident[permu]
                    delay = min(Fs_c * np.sqrt(np.sum((isource_xyz[:, n_images] - sensor_xyz) ** 2, axis=1)))
                    if delay <= H_length:
                        refl[:, n_images] = (
                            bx1 ** np.abs(n - qq[permu])
                            * by1 ** np.abs(l - jj[permu])
                            * bz1 ** np.abs(m - kk[permu])
                            * bx2y2z2_abs_nlm
                        )
                        if np.sum(refl[:, n_images]) < 1e-06:
                            n_images = n_images - 1
                    else:
                        n_images = n_images - 1

    n_images = n_images + 1
    isource_xyz = isource_xyz[:, :n_images]
    refl = refl[:, :n_images]
    H = np.zeros((H_length, channels))
    for ch_idx in range(channels):
        sensor_dir = sensors[ch_idx]["sensor_dir_str"]
        has_responses = hasattr(sensor_dir, "responses")
        sensor_dir = sensor_dir if has_responses else load_directivity(sensor_dir)
        for img_idx in range(n_images):
            b_refl = refl[:, img_idx]
            xyz = isource_xyz[:, img_idx] - sensor_xyz[ch_idx]
            dist = np.sqrt(sum(xyz**2))
            b_refl = b_refl / dist
            b_refl = b_refl * (atten_air**dist)
            b_refl_without_directivity = b_refl
            b_refl = np.interp(1 / Half_I * np.arange(Half_I + 1), F_abs_N, b_refl)
            b_refl = np.hstack((b_refl, b_refl[::-1][1:-1]))
            h_refl = np.real(np.fft.ifft(b_refl, N_refl))
            h_refl = window * np.hstack((h_refl[Half_I_plusone - 1 : N_refl], h_refl[:Half_I_plusone]))
            if n_images == 1 or max(np.abs(h_refl[:Half_I_plusone])) >= 1e-05:
                # Gains at each frequency. MATLAB applies one gain after the fractional delay filter.
                b_refl = b_refl_without_directivity
                xyz_source = 0.0 + np.dot(tm_sensor[ch_idx], xyz)
                xyz_sensor = 0.0 + np.dot(-tm_source, mirror[:, img_idx] * xyz)
                if same_as == "python2020":  # A zero is negative, and arctan2 then gives -180 degrees.
                    xyz_sensor = -(0.0 + np.dot(tm_source, xyz))
                if has_responses:
                    number = directivity_gain(sensor_dir.index[None].numpy(), xyz_source, F_index, round_half)
                    sensor_ir = sensor_dir.responses[number].numpy()
                else:
                    sensor_ir = np.ones(1)
                    b_refl = b_refl * directivity_gain(sensor_dir, xyz_source, F_index, round_angle)
                b_refl = b_refl * directivity_gain(source_dir, xyz_sensor, F_index, round_angle)
                b_refl = np.interp(1 / Half_I * np.arange(Half_I + 1), F_abs_N, b_refl)
                b_refl = np.hstack((b_refl, b_refl[::-1][1:-1]))
                h_refl = np.real(np.fft.ifft(b_refl, N_refl))
                h_refl = window * np.hstack((h_refl[Half_I_plusone - 1 : N_refl], h_refl[:Half_I_plusone]))
                delay = Fs_c * dist
                rdelay = round_half(delay)
                t_Td = t - (delay - rdelay) * T
                hsf = 0.5 * (1 + np.cos(Two_pi_Tw * t_Td)) * np.sinc(Fs * t_Td)
                h = lfilter(hsf, 1, np.hstack((h_refl, pad_frac)))
                len_h = len(h)
                adjust_delay = int(rdelay - np.ceil(len_h / 2))
                if has_responses:
                    adjust_delay -= sensor_dir.delay
                    h = lfilter(sensor_ir, 1, np.hstack((h, np.zeros(len(sensor_ir) - 1))))
                    len_h = len(h)
                start_index_Hp = max(adjust_delay + 1 + (adjust_delay >= 0), 1) - 1
                stop_index_Hp = min(adjust_delay + 1 + len_h, H_length)
                start_index_h = max(-adjust_delay, 1) - 1
                stop_index_h = start_index_h + (stop_index_Hp - start_index_Hp)
                if stop_index_h <= start_index_h:
                    continue
                H[start_index_Hp:stop_index_Hp, ch_idx] += h[start_index_h:stop_index_h]
        H[:, ch_idx] = lfilter(b_HP, a_HP, H[:, ch_idx])
    return H
