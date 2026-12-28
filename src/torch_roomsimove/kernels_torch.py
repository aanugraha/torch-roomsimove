# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2003 Douglas R. Campbell
# Copyright 2008-2016 Emmanuel Vincent
# Copyright 2020-2026 Aditya Arie Nugraha
"""Sum of the image sources with PyTorch (see image_sources).

The functions of this file compute the gradients, and the sums for sensors with impulse responses. For
the gradients, the output of the kernels is a linear function of the taps of each image source:

    output = sum over the image sources of amplitude * polynomials(fraction).

The gradient of a loss is thus the gradient of this sum, multiplied by the gradient of the loss for the
output. The integer parts of the delays and the selection of the image sources are constants. For the
sensors without impulse responses, the kernels compute the polynomials and their derivatives.
"""

import math
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

# Approximate limits for the number of values in one array, to limit the memory. They change the results
# only by rounding errors.
MAX_VALUES = {"cpu": 2**21, "cuda": 2**25}  # SumByDirection
MAX_MOMENTS = {"cpu": 2**24, "cuda": 2**27}  # SumImageSources, moments
MAX_AMPLITUDES = {"cpu": 2**18, "cuda": 2**22}  # SumImageSources, amplitudes of the image sources


@dataclass
class Constants:
    """The arguments of kernels_cpu.sum_image_sources that have no gradient."""

    signs: torch.Tensor
    n_certain: int
    samples_per_meter: torch.Tensor
    peak: tuple
    band: torch.Tensor
    corrected: bool
    ties_to_even: bool
    filter_length: int
    taps: torch.Tensor
    decay: torch.Tensor


class SumImageSources(torch.autograd.Function):
    """The function sum_image_sources of kernels_cpu or kernels_cuda, with gradients.

    The first tensors are the offsets and the gains of the image sources. The others are the coordinates,
    the axes, and the gains of the source, and then those of the sensors.
    """

    @staticmethod
    def forward(ctx, kernels, constants, *tensors):
        ctx.kernels, ctx.constants = kernels, constants
        ctx.save_for_backward(*tensors)
        offsets, gains, source_xyz, source_axes, source_gains, sensor_xyz, sensor_axes, sensor_gains = (
            x if x is None else x.detach() for x in tensors
        )
        values = vars(constants).copy()
        return kernels.sum_image_sources(
            images=(offsets, values.pop("signs"), gains),
            geometry=(source_xyz, sensor_xyz, values.pop("samples_per_meter")),
            directivity=(source_gains, source_axes, sensor_gains, sensor_axes),
            **values,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        constants, tensors = ctx.constants, ctx.saved_tensors
        n_powers, n_taps = constants.taps.shape[1:]
        n_bands, n_images = tensors[1].shape
        n_channels = max(1, MAX_MOMENTS[gradient.device.type] // (constants.decay.numel() * n_powers))
        n_channels = min(n_channels, len(gradient))
        size = max(1, MAX_AMPLITUDES[gradient.device.type] // (n_bands * n_channels))
        total = _Gradients(tensors, ctx.needs_input_grad[2:])
        for channels in torch.arange(len(gradient), device=gradient.device).split(n_channels):
            # Gradient for the moments, of shape (n_channels, n_bands, n_delays, n_powers).
            windows = (gradient[channels] * constants.decay).unfold(2, n_taps, 1)
            by_frequency = windows @ constants.taps.mT
            moments = gradient.new_zeros(len(channels), n_bands, *by_frequency.shape[2:])
            moments.index_add_(1, constants.band, by_frequency)
            for images in torch.arange(n_images, device=gradient.device).split(size):
                with torch.enable_grad():
                    amplitude, fraction, n = image_sources(constants, total.inputs, channels, images)
                value, derivative = ctx.kernels.polynomials(moments, n, fraction.detach())
                total.add((amplitude, fraction), (value, (amplitude.detach() * derivative).sum(dim=1)))
        return None, None, *total.outputs


class SumByDirection(torch.autograd.Function):
    """Sums of the image sources of one channel for each direction.

    The first arguments are the constants, the taps, and the number of the channel. The taps are the
    convolutions of the delay filters (see filters.delay_filters) and the reflection filters, of shape
    (n_frequencies, n_powers, n_taps). The next arguments are the numbers of the image sources, their
    directions, and the shape of the output (n_directions, n_samples). The last ones are the tensors of
    SumImageSources.
    """

    @staticmethod
    def forward(ctx, constants, taps, channel, images, directions, shape, *tensors):
        ctx.constants, ctx.taps, ctx.channel = constants, taps, channel
        ctx.images, ctx.directions, ctx.n_samples = images, directions, shape[1]
        ctx.save_for_backward(*tensors)
        output = taps.new_zeros(shape)
        for selection in SumByDirection._batches(ctx):
            amplitude, fraction, index = SumByDirection._image_sources(ctx, tensors, selection)
            powers = fraction[:, None] ** torch.arange(taps.shape[1], device=taps.device)
            values = (amplitude.T[..., None] * powers[:, None]).flatten(1) @ taps.flatten(0, 1)
            output.view(-1).index_add_(0, index.view(-1), values.view(-1))
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        total = _Gradients(ctx.saved_tensors, ctx.needs_input_grad[6:])
        for selection in SumByDirection._batches(ctx):
            with torch.enable_grad():
                amplitude, fraction, index = SumByDirection._image_sources(ctx, total.inputs, selection)
                coefficients = torch.einsum("it,fkt->fik", gradient.reshape(-1)[index], ctx.taps)
                output = (amplitude * _polynomial(coefficients, fraction)).sum()
                total.add((output,), (torch.ones_like(output),))
        return None, None, None, None, None, None, *total.outputs

    @staticmethod
    def _batches(ctx):
        """Return the image sources in batches."""
        n_frequencies, n_powers, n_taps = ctx.taps.shape
        size = max(1, MAX_VALUES[ctx.taps.device.type] // max(n_frequencies * n_powers, n_taps))
        return torch.arange(len(ctx.images), device=ctx.images.device).split(size)

    @staticmethod
    def _image_sources(ctx, tensors, selection):
        """Return the amplitudes at each frequency, the fractions, and the index of each tap in the output."""
        amplitude, fraction, n = image_sources(ctx.constants, tensors, ctx.channel, ctx.images[selection])
        amplitude = amplitude[0, ctx.constants.band] * ctx.constants.decay[:, n[0]]
        first = ctx.directions[selection] * ctx.n_samples + n[0]
        return amplitude, fraction[0], first[:, None] + torch.arange(ctx.taps.shape[2], device=n.device)


class _Gradients:
    """The inputs of a function, and the sum of the gradients for these inputs."""

    def __init__(self, tensors, needed):
        self.inputs = [
            x if x is None else x.detach().requires_grad_(need)
            for x, need in zip(tensors, needed, strict=True)
        ]
        self.outputs = [
            torch.zeros_like(x) if need else None for x, need in zip(tensors, needed, strict=True)
        ]

    def add(self, values, gradients):
        """Add the gradients for the inputs, from the gradients for values that depend on them."""
        # A value needs no gradient if the needed inputs have no effect on it.
        pairs = [(x, gradient) for x, gradient in zip(values, gradients, strict=True) if x.requires_grad]
        if not pairs:
            return
        numbers = [i for i, x in enumerate(self.inputs) if x is not None and x.requires_grad]
        inputs = [self.inputs[i] for i in numbers]
        values, gradients = zip(*pairs, strict=True)
        gradients = torch.autograd.grad(values, inputs, gradients, materialize_grads=True)
        for i, gradient in zip(numbers, gradients, strict=True):
            self.outputs[i] += gradient


def _polynomial(coefficients, x):
    """Return the polynomial with the coefficients in the last dimension (Horner's method)."""
    total = coefficients[..., -1]
    for k in range(coefficients.shape[-1] - 2, -1, -1):
        total = total * x + coefficients[..., k]
    return total


def image_sources(constants, tensors, channels, images):
    """Return the amplitudes and the delays of the image sources.

    Args:
        constants, tensors: See SumImageSources.
        channels, images: Numbers of the channels and the image sources.

    Returns:
        A tuple (amplitude, fraction, integer_delay). The shapes are (n_channels, n_bands, n_images),
        (n_channels, n_images), and (n_channels, n_images). The fraction is 2 * (delay - integer_delay).
        If the kernels do not use an image source, the amplitude is 0 and the integer delay is -1.
    """
    _, gains, _, source_axes, source_gains, sensor_xyz, sensor_axes, sensor_gains = tensors
    position, sensor = channels // sensor_xyz.shape[1], channels % sensor_xyz.shape[1]
    signs = constants.signs[:, images]
    path, distance, integer_delay = image_paths(constants, tensors, channels, images)
    amplitude = gains[:, images] / distance[:, None]
    rounding = constants.corrected, constants.ties_to_even
    if sensor_gains is not None:
        axes = sensor_axes[position, sensor]
        amplitude = amplitude * table_gains(sensor_gains, sensor, axes, path, 1, *rounding)
    if source_gains is not None:
        mirrored = signs * path if constants.corrected else path
        pattern = torch.zeros_like(position)
        axes = source_axes[position]
        amplitude = amplitude * table_gains(source_gains, pattern, axes, mirrored, -1, *rounding)
    amplitude = amplitude * (integer_delay >= 0)[:, None]
    fraction = 2 * (constants.samples_per_meter * distance - integer_delay)
    return amplitude, fraction, integer_delay


def image_paths(constants, tensors, channels, images):
    """Return the vectors from the sensors to the image sources, their lengths, and the integer delays.

    The shapes are (n_channels, 3, n_images), (n_channels, n_images), and (n_channels, n_images). The
    arguments and the integer delays are those of image_sources.
    """
    offsets, gains, source_xyz, _, _, sensor_xyz, _, _ = tensors
    position, sensor = channels // sensor_xyz.shape[1], channels % sensor_xyz.shape[1]
    image_xyz = offsets[:, images] + constants.signs[:, images] * source_xyz[position][..., None]
    path = image_xyz - sensor_xyz[position, sensor][..., None]
    distance = path.square().sum(dim=1).sqrt()
    with torch.no_grad():
        integer_delay = round_half(constants.samples_per_meter * distance, constants.ties_to_even)
        if len(images) and images[-1] >= constants.n_certain:
            nearest = torch.full_like(distance, math.inf)  # Square of the distance from the nearest sensor.
            for xyz in sensor_xyz[position].unbind(dim=1):
                nearest = torch.minimum(nearest, (image_xyz - xyz[..., None]).square().sum(dim=1))
            keep = constants.samples_per_meter * nearest.sqrt() <= constants.filter_length
            keep &= audible(gains[:, images], distance, constants.peak, constants.band)
            keep &= integer_delay < constants.decay.shape[1] - constants.taps.shape[2] + 1
            integer_delay = torch.where(keep, integer_delay, -1)
    return path, distance, integer_delay.long()


def audible(gains, distance, peak, band):
    """Return True for the image sources with a peak of 1e-5 (-100 dB) or more.

    MATLAB retains a single image source without this test.
    """
    total = 0
    for f, (center, air) in enumerate(zip(*peak, strict=True)):
        total = total + gains[band[f]] * center * torch.exp(-air * distance)
    return total >= 1e-5 * distance


def table_gains(gains, pattern, axes, vectors, sign=1, corrected=True, ties_to_even=False):
    """Return the gains of the directivity patterns for the vectors sign * vectors in room coordinates.

    By default, a gain is the bilinear interpolation between four entries of the table. If corrected is
    False, it is the nearest entry.

    Args:
        gains: Tables of shape (n_patterns, n_tables, 181, 361).
        pattern: Numbers of the patterns, of shape (n,).
        axes: Array of shape (n, 3, 3).
        vectors: Array of shape (n, 3, n_vectors).

    Returns:
        Tensor of shape (n, n_tables, n_vectors).
    """
    elevation, azimuth = angles(axes, vectors, sign, negative_zero=ties_to_even)
    if not corrected:
        elevation, azimuth = (round_half(x, ties_to_even) for x in (elevation, azimuth))
    row, column = elevation + 90, azimuth + 180
    first_row, first_column = row.detach().long().clamp(0, 179), column.detach().long().clamp(0, 359)
    u, v = (row - first_row)[:, None], (column - first_column)[:, None]
    pattern = pattern[:, None]
    low, low_next, high, high_next = (
        gains[pattern, :, first_row + i, first_column + j].movedim(2, 1) for i in (0, 1) for j in (0, 1)
    )
    return (1 - u) * ((1 - v) * low + v * low_next) + u * ((1 - v) * high + v * high_next)


def angles(axes, vectors, sign=1, negative_zero=False):
    """Return the elevation and the azimuth in degrees for sign * vectors in room coordinates."""
    components = sign * (0.0 + axes @ vectors)
    # The zeros are positive in the MATLAB code. For the source, they are negative in the version of 2020.
    if not negative_zero:
        components = components + 0.0
    front, side, up = components.unbind(dim=-2)
    # The small constant has no effect on the result. It prevents a division by 0 in the gradient.
    horizontal = (front.square() + side.square() + 1e-300).sqrt()
    elevation = torch.atan(up / (horizontal + 2.220446049250313e-16))
    return (180 / math.pi) * elevation, (180 / math.pi) * torch.atan2(side, front)


def round_half(x, ties_to_even):
    """Round to the nearest integer, with ties to even or away from zero."""
    if ties_to_even:
        return torch.round(x)
    integer = torch.trunc(x)
    return integer + (x - integer >= 0.5).to(x) - (x - integer <= -0.5).to(x)
