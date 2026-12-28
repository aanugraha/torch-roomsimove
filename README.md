# torch-roomsimove

Simulation of room impulse responses in PyTorch for static and moving sources and microphone arrays in a shoebox room, on GPU or CPU.

The package simulates the recording of a static or moving sound source by one or more microphones in a reverberant room. It is a PyTorch version of [Roomsimove 1.4](https://homepages.loria.fr/evincent/software/Roomsimove_1.4.zip), the MATLAB toolbox by Emmanuel Vincent, and uses the same simulation model. By default, it corrects three errors of the original MATLAB code: in the reflections of a directional source, in the directivity of a moving source, and in the number of image sources. The option `same_as="matlab"` selects the original behavior (see [Differences from Roomsimove](#differences-from-roomsimove)).

## Installation

```bash
pip install git+https://github.com/aanugraha/torch-roomsimove
```

The package requires Python 3.10+, PyTorch 2.4+, NumPy 1.26+, SciPy 1.11+ and Numba 0.59+. The computation on a GPU requires Linux and an NVIDIA GPU [that Triton supports](https://github.com/triton-lang/triton#compatibility). The installation of the CUDA version of PyTorch for Linux includes Triton. Triton also requires a C compiler, for example GCC, and the header files of Python. On Ubuntu, these are in the packages `gcc` and `python3-dev`.

## Usage

### Static source

```python
import torch
from torch_roomsimove import roomsimove_apply, roomsimove_single, rt60_to_absorption

device = "cpu"  # Or "cuda" for a supported NVIDIA GPU.
room_size = [4.45, 3.55, 2.5]  # in m
frequencies = [125, 250, 500, 1000, 2000, 4000, 8000]  # in Hz
absorption = rt60_to_absorption(room_size, 0.25)  # for a reverberation time (RT60) of 0.25 s
config = {
    "Fs": 16000,
    "room_size": room_size,
    "F_abs": frequencies,
    "sensors": [
        {"sensor_xyz": [2.0, 2.0, 1.4], "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"},
        {"sensor_xyz": [2.0, 1.5, 1.4], "sensor_off": [-45, 0, 0], "sensor_dir_str": "cardioid"},
    ],
}
for surface in ("Ax1", "Ax2", "Ay1", "Ay2", "Az1", "Az2"):
    config[surface] = [absorption] * len(frequencies)

h = roomsimove_single(config, source_xyz=[2.6, 0.7, 1.6], device=device)  # (filter_length, 2)
```

`config` describes the room and the sensors (the microphones). The names for the room and the absorption are those of the configuration files of Roomsimove.

- `Fs` is the sampling frequency in Hz.
- `F_abs` contains the frequencies of the absorption coefficients in Hz, in strictly ascending order. The first frequency must be from 0 to `Fs / 2`. The simulation ignores the frequencies above `Fs / 2`. Below the first frequency and above the last one that it uses, the absorption coefficients and the directivity gains are constant.
- `Ax1` contains the absorption coefficients of the surface x = 0, and `Ax2` contains those of the opposite surface. The names for y and z follow the same rule. Each surface has one coefficient from 0 to 1 for each frequency in `F_abs`.
- `sensor_xyz` contains the position of a sensor in m.
- `sensor_off` contains the azimuth, the elevation and the roll of a sensor in degrees. An azimuth of 0° is the direction of the positive x-axis, and an azimuth of 90° is the direction of the positive y-axis. A positive elevation points above the horizontal plane. A positive roll moves the right side of the sensor down.
- `sensor_dir_str` is the directivity pattern of a sensor, or its measured impulse responses.

The source and the sensors must be in the room, and the distance between the source and each sensor must be 5 cm or more. If not, the functions raise an error. For a path, they check the positions at the sampling instants. They also raise an error for values that are not valid, for example an absorption coefficient larger than 1. With `same_as`, they do not check the positions, and they raise an error for only some of these values.

The arguments `source_off` and `source_dir` set the orientation and the directivity pattern of the source. The computation runs on the CPU by default. `device="cuda"` selects an NVIDIA GPU. The first call can take a few seconds longer, because Numba or Triton compiles the code.

### Options of the simulation

`max_order` sets the maximum number of reflections of each image source. For example, the impulse responses with few reflections can give the reference signals for dereverberation. The filter length does not change. You can thus subtract these impulse responses from the full ones.

```python
direct = roomsimove_single(config, [2.6, 0.7, 1.6], device=device, max_order=0)  # direct path only
early = roomsimove_single(config, [2.6, 0.7, 1.6], device=device, max_order=1)  # and the first reflections
```

`config` can also contain the speed of sound and the relative humidity. These are the default values, which are those of Roomsimove for a temperature of 20 °C:

```python
config |= {"speed_of_sound": 343, "humidity": 40}  # in m/s and in %
```

For another speed of sound, also give it to `rt60_to_absorption` as the argument `speed_of_sound`.

### Directivity patterns

The directivity pattern of a source or a sensor is a name, the path of a MAT-file in the format of Roomsimove, or a table of gains. The names are `"omnidirectional"` and `"cardioid"`, the two patterns of Roomsimove. The gain of this cardioid depends only on the azimuth, not on the elevation. `first_order_directivity(0.5)` gives a cardioid that depends on both angles. The function also makes tables for other first-order patterns, and for patterns that change with the frequency:

```python
from torch_roomsimove import first_order_directivity

hypercardioid = first_order_directivity(0.25)
config["sensors"][1]["sensor_dir_str"] = hypercardioid

talker = first_order_directivity([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.5])  # one value for each frequency in F_abs
h = roomsimove_single(config, [2.6, 0.7, 1.6], source_off=[90, 0, 0], source_dir=talker, device=device)
```

You can also supply your own table, for example from a measurement. A table of shape (181, 361) contains the gains for the elevations from −90° to 90° and the azimuths from −180° to 180°. A table of shape (n_frequencies, 181, 361) contains these gains for each frequency in `F_abs`.

### Measured impulse responses

A microphone on a head or on smart glasses can have a different impulse response for each direction. `measured_directivity` makes the directivity of a sensor from such measurements, for example from head-related impulse responses.

```python
from torch_roomsimove import measured_directivity

azimuth = torch.arange(0, 360, 10)  # directions of the measurement in degrees, 90 is on the left side
elevation = torch.zeros(36)
measurement = torch.randn(2, 36, 128)  # 2 microphones, 36 directions, 128 samples at 16 kHz

head = config | {
    "sensors": [
        {
            "sensor_xyz": [2.0, 2.0, 1.7],  # center of the head
            "sensor_off": [0, 0, 0],
            "sensor_dir_str": measured_directivity(azimuth, elevation, responses, delay=20),
        }
        for responses in measurement
    ]
}
h = roomsimove_single(head, [2.6, 0.7, 1.6], device=device)
```

- Give the same position to all microphones of one measurement. This position is the reference point of the measurement. The measured responses already contain the differences between the microphones. If the position, the orientation and the list of measured directions are the same, the package computes the delays and the directions of the image sources only once for these microphones. If the position or the orientation needs a gradient, use the same tensor for all of them.
- The simulation adds the distance attenuation and the delay from the source to this point. Remove this attenuation from the measured responses. The argument `delay` is the index of the sample at which the sound arrives at the reference point, and the first sample has the index 0. The simulation removes this delay.
- The simulation rounds the direction of each image source to 1°, and uses the response of the nearest measured direction. For a coarse measurement, interpolate the responses first.
- The responses must have the sampling frequency of the simulation.
- The measured responses do not change the length of the room impulse responses. If this length is too short for them, for example in a room with a short reverberation time, the simulation removes the end.
- The source cannot have measured impulse responses.

### Moving source

```python
from torch_roomsimove import roomsimove

source_config = {
    "ptime": [0, 0.3, 0.7, 1.0],  # in s
    "px": [2.6, 2.6, 2.5, 2.5],  # in m
    "py": [0.7, 0.7, 0.7, 0.7],
    "pz": [1.6, 1.6, 1.6, 1.6],
    "pa": [90, 90, 120, 60],  # azimuth in degrees
    "pe": [0, 0, 0, 0],  # elevation
    "pr": [0, 0, 0, 0],  # roll
    "pd": "cardioid",
}
time, impulse_responses = roomsimove(config, source_config, fs=16000, device=device)
# time: sampling instants in s, impulse_responses: (filter_length, 2, number of instants)

signal = torch.randn(16000)  # source signal of 1 s
x = roomsimove_apply(time, impulse_responses, signal, fs=16000)  # (16000, 2)
```

The position and the angles of the source change linearly between the breakpoints. The orientation does not depend on the direction of the path. A talker can thus walk and turn the head at the same time. To turn from 350° to 10° through 0°, use the angles 350 and 370.

`roomsimove` computes the impulse responses at sampling instants along the path. At 16 kHz, the movement between two consecutive instants is 1 cm or less. In the default version, the rotation between them is 1° or less if the pattern is not omnidirectional. `roomsimove_apply` interpolates these impulse responses and filters the signal with them. It uses only the input samples from `floor(time[0] * fs)` to `floor(time[-1] * fs) - 1`. To filter the full signal, use a path that starts at 0 s or earlier and ends after the end of the signal. If the path ends exactly at the end of the signal, a rounding error can exclude the last sample. The output has the length of the input. To keep the reverberation after the end of the signal, add zeros to the signal. The function runs on the device of the impulse responses.

### Moving microphone array

The microphones can move as one rigid array, for example the microphones of smart glasses. The positions and the orientations of the sensors in `config` are then relative to the array. The axes of the array are front (x), left (y) and up (z).

```python
glasses = config | {
    "sensors": [
        {"sensor_xyz": [0.0, 0.07, 0.0], "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"},
        {"sensor_xyz": [0.0, -0.07, 0.0], "sensor_off": [0, 0, 0], "sensor_dir_str": "omnidirectional"},
    ]
}
array_config = {
    "ptime": [0, 0.5, 1.0],
    "px": [1.0, 1.2, 1.4],
    "py": [2.5, 2.5, 2.5],
    "pz": [1.7, 1.7, 1.7],
    "pa": [0, -45, 0],
    "pe": [0, 0, 0],
    "pr": [0, 0, 0],
}
time, impulse_responses = roomsimove(glasses, source_config, 16000, array_config, device=device)
```

The breakpoints of the source and those of the array can be at different times. Before its first breakpoint and after its last one, the source or the array does not move. For a source that does not move, one breakpoint is sufficient if the array has two or more.

Each impulse response is for the positions of the source and the array at the same instant. The simulation thus ignores the movement of the microphones during the propagation of the sound.

### Gradients

PyTorch can compute the gradients for these arguments if they are tensors with `requires_grad=True`:

- positions and angles of the source, the sensors and the array
- room dimensions and absorption coefficients
- directivity gains and measured impulse responses
- signal and impulse responses in `roomsimove_apply`

All the other arguments are constants, for example the speed of sound and the times of the path.

```python
source_xyz = torch.tensor([2.6, 0.7, 1.6], dtype=torch.float64, requires_grad=True)
h = roomsimove_single(config, source_xyz, device=device)
h.square().sum().backward()  # gradient in source_xyz.grad
```

Use float64 tensors. In float32, the coordinates have larger rounding errors, which can change the impulse responses.

Some quantities are constants for the gradient: the number of image sources, the filter length, the sampling instants and the selected direction of a measurement. For this reason, the gradients for positions and angles do not include the change from one measured impulse response to another. With `same_as`, they also do not include the change of a directivity gain with the direction, and an interval without movement uses the previous pose and its gradient. For an absorption coefficient of 1, the gradient can contain infinite or undefined values. If a propagation direction is parallel to the vertical axis of a source or a sensor with a directivity pattern, its azimuth relative to this source or sensor is not defined, and the gradient can be incorrect. The computation of the image sources does not support second derivatives. `rt60_to_absorption` is not differentiable.

### Animation

`animate_poses` shows the positions, the orientations and the directivity patterns along the path. It requires Matplotlib 3.7+ (`pip install "torch-roomsimove[plot] @ git+https://github.com/aanugraha/torch-roomsimove"`).

```python
from torch_roomsimove.animation import animate_poses

animate_poses(glasses, source_config, "poses.gif", array_config)  # animation of the full path
animate_poses(glasses, source_config, "poses.png", array_config, time=0.5)  # picture of one instant
```

### Functions

This table shows the functions of the package and the corresponding files of Roomsimove:

| Function | Roomsimove | Result |
|---|---|---|
| `roomsimove_single` | `roomsimove_single.m` | impulse responses for one source position |
| `roomsimove` | `roomsimove.m` | impulse responses along the path of a moving source |
| `roomsimove_apply` | `roomsimove_apply.m` | signals of a moving source at the sensors |
| `rt60_to_absorption` | `RT60toA.m` | absorption coefficient for a given reverberation time |
| `load_directivity` | – | gains or measured impulse responses of a directivity pattern |
| `measured_directivity` | – | directivity of a sensor from measured impulse responses |
| `first_order_directivity` | – | table of gains of a first-order pattern, for example a hypercardioid |
| `animation.animate_poses` | – | animation or picture of the positions, the orientations and the directivity |

The docstrings describe all arguments.

## Simulation model

The package uses the simulation model of Roomsimove:

- image source method for a shoebox room
- absorption coefficients for each surface and each frequency
- air absorption and distance attenuation
- fractional delays
- orientation and directivity of the source and of each sensor
- high-pass filter at 20 Hz

The implementation is different. The MATLAB code filters each image source separately.

For sensors without impulse responses, this package first adds the image sources with the same integer delay, and then applies the filters to the sums. Polynomials of the fractional delay approximate the coefficients of the delay filters, with an error of the order of 10⁻¹⁵. [Triton](https://github.com/triton-lang/triton) compiles the sums, the delay filters and the air absorption for the GPU, and [Numba](https://numba.pydata.org) compiles them for the CPU. PyTorch applies the reflection filters. For the gradients, Triton or Numba compiles the evaluation of the polynomials and their derivatives, and PyTorch computes the other parts.

For sensors with impulse responses, the package applies the delay, the air absorption and the reflection filter to each image source. It adds the image sources of each direction, and then applies the response of this direction to the sum. PyTorch computes these sums and their gradients.

### Differences from Roomsimove

> [!IMPORTANT]
> For a source or a sensor with directivity, the default results can be different from those of Roomsimove. If all patterns are omnidirectional, the results are the same within rounding errors, except in special cases. See **Number of image sources**, **Image sources with a low level**, **Equal times** and **Filter length** below.

The option `same_as` of `roomsimove_single` and `roomsimove` selects one of three versions:

- The default is the corrected version. We recommend it for new simulations.
- `same_as="matlab"` selects the behavior of the original MATLAB code.
- `same_as="python2020"` selects the behavior of the Python version of 2020 (see [Acknowledgements](#acknowledgements)). Use it only to reproduce data from that version. If `F_abs` does not contain Fs / 2, that version stops with an error, or it mixes the surfaces and the frequencies. This package does not reproduce this fault. If an absorption coefficient at a frequency up to Fs / 2 is larger than 1, that version stops with an error or returns a result without a physical meaning. This package always raises an error.

| Property | Default | `"matlab"` | `"python2020"` |
|---|---|---|---|
| Orientation of the source in the reflections | mirrored | not mirrored | not mirrored |
| Orientation and directivity of a moving source | at all positions | only at the first position | at all positions |
| Rotation of the source between two breakpoints | gradual | none | in one step |
| Gain between the entries of a directivity table | interpolated | nearest entry | nearest entry |
| Rounding of a value halfway between two integers | away from zero | away from zero | to the even integer |
| Image sources for the full filter length | always | not always | not always |
| Moving microphone array | yes | no | no |
| Check of the positions | yes | no | no |

- **Reflections:** a wall mirrors the position and the orientation of the source. The original code mirrors only the position. For example, if a cardioid source points to a wall and away from the microphone, the reflection from this wall is almost absent in the original code. In the default version with tables of gains and only one microphone, the impulse response does not change if the source and the microphone exchange their positions, orientations and patterns. Rounding can cause an exception (see [Accuracy](#accuracy)).
- **Moving source:** in the MATLAB code, the source is omnidirectional at each new position after the first one. In the version of 2020, the source has the orientation of the next breakpoint during the full movement between two breakpoints. If the position does not change, the orientation does not change.
- **Directivity gains:** the original code rounds the angles to 1°. This is an approximation, not an error. The default uses bilinear interpolation between adjacent table entries. If the elevation and the roll of the source are 0°, the azimuth of a sensor exactly above or below the source is not defined. For the gain of the source, the version of 2020 then uses −180°, and the other versions use 0°.
- **Number of image sources:** the original code calculates this number from the reverberation time. The filter is longer than the reverberation time if the direct path plus 200 samples is longer. Some reflections can then be missing. The default version calculates the number from the filter length.

These differences from the MATLAB code are present in all three versions:

- **Image sources with a low level:** the MATLAB code removes the image sources with a peak below −100 dB, but not if there is only one image source. This package applies this limit in all cases. The results can thus be different if there is only one image source, for example without reflections, and if its distance is large. This distance depends on the sampling frequency and the absorption frequencies.
- **Equal times:** if two sampling instants are equal or almost equal, for example at two breakpoints with the same time, rounding errors in the MATLAB code can change their order. `roomsimove_apply.m` can then stop with an error. In GNU Octave, it can also use an input sample two times if the filters have one or two samples. This package keeps the ascending order and uses each input sample of the filtered interval once.
- **Filter length:** if the filter length changes along the path, the MATLAB code stops with an error. This package uses the largest length.
- **Configuration:** Roomsimove reads text files. In this package, the configurations are dictionaries. A path must have one time and one orientation for each position. The MATLAB code also accepts more times, which it ignores, and fewer orientations, because it uses only the first one.
- **Directivity patterns:** Roomsimove reads a table of gains or a table of impulse responses for the source and the sensors. This package accepts impulse responses only for the sensors. The gains can change with the frequency.

## Accuracy

The package computes the impulse responses, the sampling instants and the filtered signals in float64. This table shows the largest absolute difference between the outputs of this package and those of the original code, on the CPU and on the GPU. It is for `same_as="matlab"`, except in the last row. All the differences are smaller than 10⁻¹³. They can be slightly different on another computer.

| Output | Program for the original code | Largest absolute value of the output | Difference on CPU | Difference on GPU |
|---|---|---|---|---|
| `roomsimove_single`, room of the Roomsimove example, 3 sensors | MATLAB | 1.2 | 2·10⁻¹⁴ | 2·10⁻¹⁴ |
| `roomsimove`, same room, 104 sampling instants | MATLAB | 4.2 | 8·10⁻¹⁴ | 8·10⁻¹⁴ |
| `roomsimove_apply`, speech signal, static source | MATLAB | 1.1 | 2·10⁻¹⁴ | 2·10⁻¹⁴ |
| `roomsimove_apply`, speech signal, moving source | MATLAB | 2.0 | 4·10⁻¹⁴ | 3·10⁻¹⁴ |
| `roomsimove_single`, cardioid source, 2 other rooms with 3 sensors | GNU Octave | 0.5 | 3·10⁻¹⁴ | – |
| `roomsimove_single`, cardioid source, 2 sensors with random impulse responses | GNU Octave | 0.6 | 1·10⁻¹⁴ | – |
| `roomsimove`, cardioid source, 7 sampling instants | GNU Octave | 1.0 | 2·10⁻¹⁴ | – |
| `roomsimove` with `same_as="python2020"`, cardioid source, 3 paths with 11 sampling instants | Python (version of 2020) | 0.9 | 2·10⁻¹⁴ | – |

In the 2 other rooms, the orientations are random, 2 of the 3 sensors are cardioid, and the absorption coefficients change with the surface and the frequency. The sampling frequencies are 16 kHz and 44.1 kHz.

We also compared `roomsimove_single` in 300 random configurations and `roomsimove` in 100 random configurations with the original code in GNU Octave, on the CPU. All the filter lengths and sampling instants are equal. The largest absolute difference between the impulse responses is 2·10⁻¹³.

The Python version of 2020 stores the directivity gains in float32, and the last row of the table uses these gains. With the float64 gains of this package, the largest difference is 4·10⁻⁸. To use the float32 gains, replace `"cardioid"` with `load_directivity("cardioid").float().double()`.

The tests also compare the gradients with finite differences.

Larger differences are possible if a value is exactly halfway between two integers before the rounding. A rounding error can then select the other integer. The package rounds the delay of each image source to a sample. With `same_as` or measured impulse responses, it also rounds the direction to a degree. In the same way, a rounding error can change the selection of an image source if its distance or its level is exactly at the limit. A rounding error in a sampling instant can move the start or the end of a filter by one sample.

In `roomsimove`, the number of sampling instants can differ by one from that of the original code for each movement between two breakpoints. This is possible if the length of the movement is a multiple of the maximum step (1 cm at 16 kHz) and the movement is not parallel to an axis. A rounding error in the length can then change the number of steps. In a test with 3753 such movements, MATLAB R2026b gave the same numbers as this package. In GNU Octave 8.4, the number was different for 109 movements.

Two runs of the same computation on a GPU can differ by rounding errors, because the order of the additions is not fixed. On the same CPU, the results are repeatable if the number of threads does not change.

## Speed

This table shows the time in seconds for a room of 6 m × 6 m × 3 m with a cardioid source and 7 omnidirectional sensors at 16 kHz. The path has a length of 20.5 cm, and `roomsimove` computes the impulse responses at 22 different positions. `roomsimove_apply` filters a signal of 10 s. The GPU is an NVIDIA GeForce RTX 3090 in a computer with an AMD EPYC 7262, and the program uses 2 CPU threads. The CPU columns are for an Intel Core Ultra 9 285K with 8 threads.

| RT60 | `roomsimove_single` on GPU | `roomsimove` on GPU | `roomsimove_apply` on GPU | `roomsimove_single` on CPU | `roomsimove` on CPU | `roomsimove_apply` on CPU |
|---|---|---|---|---|---|---|
| 0.2 s | 0.010 | 0.021 | 0.006 | 0.007 | 0.064 | 0.009 |
| 0.4 s | 0.011 | 0.036 | 0.006 | 0.015 | 0.18 | 0.019 |
| 0.6 s | 0.012 | 0.059 | 0.006 | 0.026 | 0.34 | 0.021 |

The table does not include the time of the compilation in the first call.

Sensors with impulse responses and the computation of gradients need more time. The room of this example is 6 m × 5 m × 3 m, with an RT60 of 0.6 s. The source is cardioid, and an array of 7 sensors moves along a path. The two rows of the table are for two arrays with different positions of the sensors. The gradients are those of the sum of the squared impulse responses for the x-coordinates of this path.

| Sensors | Positions | GPU | GPU with gradients | CPU | CPU with gradients |
|---|---|---|---|---|---|
| Omnidirectional | 22 | 0.065 | 0.42 | 0.37 | 2.1 |
| Impulse responses (synthetic, 1020 directions, 256 samples) | 20 | 0.80 | 1.8 | 4.5 | 9.2 |

In these two examples, including the gradients, the peak GPU memory for PyTorch tensors is 3.5 GB.

`benchmark.py` measures the times of the first table on your computer.

## Comparison with other tools

This table compares tools that use the image source method. Signal-Generator returns the microphone signals. The other tools return room impulse responses. The table shows the scope of each tool, not its quality. The entries come from the source code and the documentation of the versions below, in December 2026.

| | torch-roomsimove | [Roomsimove](https://homepages.loria.fr/evincent/software/Roomsimove_1.4.zip) | [gpuRIR](https://github.com/DavidDiazGuerra/gpuRIR) | [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) | [rir-generator](https://github.com/audiolabs/rir-generator) | [Signal-Generator](https://github.com/ehabets/Signal-Generator) | [TorchRIR](https://github.com/taishi-n/torchrir) |
|---|---|---|---|---|---|---|---|
| Version | 0.1.0 | 1.4 | `06da27d` | `eb14611` | `0def8a2` | `ab4d4e7` | `f302cbc` |
| Language | Python (PyTorch) | MATLAB | Python, C++, CUDA | Python, C++ | Python, C++ | MATLAB, C++ | Python (PyTorch) |
| Device | CPU, CUDA | CPU | CUDA | CPU | CPU | CPU | CPU, CUDA, MPS |
| Precision of the image source computation | float64 | float64 | float32, or float16 and float32 (option) | float32 | float64 | float64 | float32 or float64 (by default, that of the inputs) |
| Room shape | shoebox | shoebox | shoebox | shoebox, polyhedral | shoebox | shoebox | shoebox |
| Late reverberation | image sources | image sources | image sources, diffuse model (option) | image sources, ray tracing (option) | image sources | image sources | image sources, diffuse model (option) |
| Absorption or reflection coefficients for each surface | yes | yes | yes | yes | yes | yes | yes |
| Absorption that changes with the frequency | yes | yes | no | yes (octave bands) | no | no | no |
| Air absorption | yes | yes | no | yes (option) | no | no | no |
| Microphone directivity | first-order patterns, table of gains (also for each frequency), measured impulse responses | table of gains or impulse responses | 6 patterns | first-order patterns, spherical harmonics, measured impulse responses | 5 patterns | 5 patterns | 6 patterns |
| Source directivity | first-order patterns, table of gains (also for each frequency) | table of gains or impulse responses | 6 patterns | first-order patterns, spherical harmonics, measured impulse responses | no | no | 6 patterns |
| Moving source | yes | yes | yes | no | no | yes | yes |
| Moving microphones | yes (rigid array) | no | no | no | no | yes | yes |
| Adjustable speed of sound | yes | no | yes | yes | yes | yes | yes |
| Gradients for the positions (automatic differentiation) | yes | no | no | no | no | no | yes, but not with the optional high-pass filter |
| License | GPL-3.0-only | GPL-3.0-only | AGPL-3.0 (license file), AGPL-3.0-or-later (package metadata) | MIT | MIT | GPL-2.0-or-later (source file), GPL 3 (license file) | Apache-2.0 |

The entries for a moving source and moving microphones follow the interface that each tool describes. The models of the movement are not the same in all tools. TorchRIR can compute impulse responses if both the source and the microphones move, but its filter for moving sources and microphones (`DynamicConvolver`) does not support this case. For the entries with "no", you can compute the impulse responses for each position and combine the signals yourself.

## Development

```bash
pip install -e ".[test]" && pytest
ROOMSIMOVE_DEVICE=cuda pytest  # tests on a GPU
```

The tests compare the package with stored outputs of the original code, and with `tests/reference.py`, a version of `roomsimove_single.m` with loops. This version contains the corrections of the reflections and of the number of image sources. For this reason, other tests check the corrections of the directivity independently, for example with the exchange of the source and the microphone. The tests were run on Linux.

## Acknowledgements

The code in this repository was written and audited by Anthropic's Claude and OpenAI's Codex. It is based on a Python version of Roomsimove that Aditya Arie Nugraha wrote in 2020 for the [NF-FastMNMF paper](https://doi.org/10.1109/ICASSP43922.2022.9747718) (ICASSP 2022).

The simulation method itself is the work of the authors of Roomsimove and Roomsim. This package follows Roomsimove 1.4 by [Emmanuel Vincent](https://doi.org/10.1109/msp.2026.3716791). The core of Roomsimove comes from the Roomsim toolbox by Douglas R. Campbell. Please cite Roomsimove as its author asked:

- Roomsimove, http://homepages.loria.fr/evincent/software/Roomsimove.zip

This address did not work in December 2026. Version 1.4 is [here](https://homepages.loria.fr/evincent/software/Roomsimove_1.4.zip).

## License

Copyright 2020–2026 Aditya Arie Nugraha

This package is a modified version of Roomsimove 1.4 (Copyright 2003 Douglas R. Campbell, Copyright 2008–2016 Emmanuel Vincent). The modifications, which include the translation to Python and PyTorch, were made in 2020 and 2026. The package is therefore distributed under the same license, the [GNU General Public License, version 3](LICENSE). The files `cardioid.mat` and `omnidirectional.mat` are unchanged files of Roomsimove 1.4.
