# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Filters for the reflections, the fractional delays, and the high-pass response."""

import numpy as np
import torch
from scipy.fft import next_fast_len
from scipy.signal import lfilter

DELAY_FILTER_ORDER = 32  # Order of the FIR filter for the fractional delay.
N_POWERS = 16  # Number of terms of the polynomials. The error of a tap is of the order of 1e-15.


def reflection_filters(frequencies, nyquist, ties_to_even=False):
    """Return one FIR filter for each absorption frequency.

    The reflection filter of an image source is the sum of these filters, multiplied by the gains of the
    image source at the absorption frequencies. This is the design of Roomsimove: linear interpolation of
    the gains on a uniform frequency grid, inverse FFT, delay of half the filter order, and Hann window.

    Args:
        frequencies: Array of shape (n_frequencies,) that contains the absorption frequencies.
        nyquist: Half the sampling frequency.
        ties_to_even: Rounding of the filter length (see kernels_cpu.sum_image_sources).

    Returns:
        Array of shape (n_frequencies, order + 1).
    """
    half = nyquist / frequencies[1]
    half = int(np.rint(half) if ties_to_even else half + 0.5)
    grid = np.arange(half + 1) / half
    responses = [np.interp(grid, frequencies / nyquist, unit) for unit in np.eye(len(frequencies))]
    filters = np.fft.irfft(responses, 2 * half, axis=1)
    filters = np.concatenate([filters[:, half:], filters[:, : half + 1]], axis=1)
    return filters * 0.5 * (1 - np.cos(np.pi * np.arange(2 * half + 1) / half))


def delay_filters(decay):
    """Return the FIR filters for the fractional delays, as polynomials of the delay.

    For a delay of d samples, -0.5 <= d <= 0.5, this is the tap t of the filter:

        window(t - d) * sinc(t - d) * exp(-decay * d)

    The last factor is the air absorption on the path of d samples. This value is a smooth function
    of d. The function returns its polynomial in 2 * d (interpolation at Chebyshev nodes).

    Args:
        decay: Array of shape (n_frequencies,) that contains the air absorption for one sample.

    Returns:
        Array of shape (n_frequencies, N_POWERS, DELAY_FILTER_ORDER + 1) that contains the
        coefficients of the powers 0 to N_POWERS - 1.
    """
    nodes = np.cos(np.pi * (np.arange(N_POWERS) + 0.5) / N_POWERS)
    d = nodes[:, None] / 2
    t = np.arange(DELAY_FILTER_ORDER + 1) - DELAY_FILTER_ORDER / 2 - d
    taps = 0.5 * (1 + np.cos(2 * np.pi * t / DELAY_FILTER_ORDER)) * np.sinc(t)
    return np.linalg.solve(np.vander(nodes, increasing=True), taps * np.exp(-decay[:, None, None] * d))


def high_pass(x, fs):
    """Remove the DC component with the second-order IIR high-pass filter of 20 Hz.

    The function computes the convolution with the impulse response of the filter in the frequency
    domain, along the last dimension of x.
    """
    w = 2 * np.pi * 20 / fs
    r = np.exp(-w)
    b1, b2 = -(1 + r), r
    a1, a2 = 2 * r * np.cos(w), -r * r
    gain = (1 - b1 + b2) / (1 + a1 - a2)
    length = x.shape[-1]
    unit = np.zeros(length)
    unit[0] = 1
    response = lfilter(np.array([1, b1, b2]) / gain, [1, -a1, -a2], unit)
    n_fft = next_fast_len(2 * length - 1, real=True)
    spectrum = torch.fft.rfft(torch.as_tensor(response, device=x.device), n_fft)
    return torch.fft.irfft(torch.fft.rfft(x, n_fft) * spectrum, n_fft)[..., :length]
