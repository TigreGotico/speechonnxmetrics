"""Gammatone spectrogram of ViSQOL: Slaney's ERB filterbank applied to windowed frames.

Slaney, M. (1993). "An Efficient Implementation of the Patterson-Holdsworth Auditory
Filter Bank." Apple Computer Technical Report 35. Ported from google/visqol v3.3.3
(``equivalent_rectangular_bandwidth.cc``, ``gammatone_filterbank.cc``,
``gammatone_spectrogram_builder.cc``), Copyright 2019 Google LLC, Andrew Hines,
Apache License 2.0.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

_EAR_Q = 9.26449  # Glasberg and Moore parameters
_MIN_BANDWIDTH = 24.7
_MIN_FREQ = 50.0
_WINDOW_S = 0.08
_STATES = 8  # two for each of the four biquads
_BLOCK = 32  # samples filtered per matrix product


def frame_sizes(sr: int) -> tuple[int, int]:
    """``(window, hop)`` in samples: 80 ms windows with a 20 ms hop."""
    window = round(sr * _WINDOW_S)
    return window, window // 4


@lru_cache(maxsize=4)
def _filterbank(sr: int, num_bands: int, max_freq: float) -> tuple[np.ndarray, np.ndarray]:
    """``(block map, gain)`` of the band filters, lowest band first.

    Each band is four cascaded biquads with common poles. The block map
    ``[bands, states + block, block + states]`` takes the filter states and a block of
    input samples to a block of output samples and the next states, which is the
    sample-by-sample recursion written as one matrix product.
    """
    corner = _EAR_Q * _MIN_BANDWIDTH
    top = min(max_freq, sr / 2.0) + corner
    steps = np.arange(num_bands, 0, -1) / num_bands
    center = top * np.exp(steps * np.log((_MIN_FREQ + corner) / top)) - corner

    period = 1.0 / sr
    bandwidth = 1.019 * 2.0 * np.pi * (center / _EAR_Q + _MIN_BANDWIDTH)
    decay = np.exp(-bandwidth * period)
    angle = 2.0 * np.pi * center * period
    pole_1, pole_2 = -2.0 * decay * np.cos(angle), decay ** 2
    zeros = [
        -period * decay * (np.cos(angle) + sign * np.sqrt(3.0 + root) * np.sin(angle))
        for root in (2.0 ** 1.5, -(2.0 ** 1.5)) for sign in (1.0, -1.0)
    ]
    delay = np.exp(-1j * angle)
    numerator = np.prod([period + zero * delay for zero in zeros], axis=0)
    gain = np.abs(numerator / (1.0 + pole_1 * delay + pole_2 * delay ** 2) ** 4)

    # Run the recursion once on every unit state and unit input sample.
    unit = np.eye(_STATES + _BLOCK)
    state = [np.tile(unit[:, k], (num_bands, 1)) for k in range(_STATES)]
    pole_1, pole_2 = pole_1[:, None], pole_2[:, None]
    outputs = []
    for sample in range(_BLOCK):
        y = unit[:, _STATES + sample]
        for stage, zero in enumerate(zeros):
            x, first = y, 2 * stage
            y = period * x + state[first]
            state[first] = zero[:, None] * x + state[first + 1] - pole_1 * y
            state[first + 1] = -pole_2 * y
        outputs.append(y)
    return np.stack(outputs + state, axis=-1), gain


def gammatone_spectrogram(x: np.ndarray, sr: int, num_bands: int, max_freq: float) -> np.ndarray:
    """RMS ``[bands, frames]`` of each band filter's output in each Hann-windowed frame.

    The filters start from rest in every frame, and the output that rings past the end
    of the frame is not counted.
    """
    window, hop = frame_sizes(sr)
    block_map, gain = _filterbank(sr, num_bands, max_freq)
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::hop] * np.hanning(window)
    state = np.zeros((num_bands, len(frames), _STATES))
    energy = np.zeros((num_bands, len(frames)))
    for start in range(0, window, _BLOCK):
        block = frames[:, start:start + _BLOCK] @ block_map[:, _STATES:] + state @ block_map[:, :_STATES]
        output, state = block[..., :_BLOCK], block[..., _BLOCK:]
        energy += np.einsum("bfs,bfs->bf", output, output)
    return np.sqrt(energy / window) / gain[:, None]
