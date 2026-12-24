"""DistillMOS — no-reference MOS from a small convolutional transformer.

Reference: B. Stahl and H. Gamper, "Distillation and Pruning for Scalable Self-Supervised
Representation-Based Speech Quality Assessment", ICASSP 2025. Code and weights are MIT
licensed, https://github.com/microsoft/Distill-MOS.

The graph scores windows of 7.68 s. The windows and their mean are those of the publisher's
``forward``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
HF_REPO = "OpenVoiceOS-Model-Exports/distillmos-onnx"
#: pinned immutable commit SHA
HF_REVISION = "ac5c2c663f4b06da341df48a477c237d164094fd"
LICENSE_URL = "https://github.com/microsoft/Distill-MOS/blob/f676ccec11ab6205073b2689448a32f8d76a8083/LICENSE"

WINDOW_SAMPLES = 122880
#: the largest step from one window to the next
MAX_HOP = 16000
#: windows in one run of the graph, to bound the memory of a long clip
BATCH = 8


def windows(audio: np.ndarray) -> np.ndarray:
    """``[n, 122880]``: windows spaced evenly from the start to the end of the clip, at most
    1 s apart. A shorter clip is padded with zeros."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("cannot score empty audio")
    if x.size < WINDOW_SAMPLES:
        x = np.pad(x, (0, WINDOW_SAMPLES - x.size))
    over = x.size - WINDOW_SAMPLES
    count = int(np.ceil(over / MAX_HOP)) + 1
    return np.stack([x[int(c * over) : int(c * over) + WINDOW_SAMPLES] for c in np.linspace(0, 1, count)])


class DistillMOS(OnnxMetric):
    """DistillMOS: one MOS on the 1-5 scale, higher is better."""

    name = "distillmos"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="distillmos",
            hf_repo=HF_REPO,
            hf_file="distillmos.onnx",
            revision=HF_REVISION,
            license="MIT",
            license_url=LICENSE_URL,
            sample_rate=SR,
            resampler=hann_resample,
            description="DistillMOS speech quality predictor",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        return {"wave": windows(audio)}

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        wave = feed["wave"]
        scores = [self.session.run(None, {"wave": wave[i : i + BATCH]})[0] for i in range(0, len(wave), BATCH)]
        return [np.concatenate(scores)]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.mean(np.asarray(outputs[0], dtype=np.float64)))
        if not np.isfinite(mos):
            raise ValueError("DistillMOS produced a non-finite score")
        return mos
