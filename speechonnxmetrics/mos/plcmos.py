"""PLCMOS v2: no-reference MOS prediction for packet loss concealment.

Reference: L. Diener, M. Purin, S. Sootla, A. Saabas, R. Aichner and R. Cutler, "PLCMOS:
a data-driven non-intrusive metric for the evaluation of packet loss concealment
algorithms", Interspeech 2023 (arXiv:2305.15127). The weights and the reference script,
``PLCMOS/plc_mos.py``, are Microsoft's, in ``microsoft/PLC-Challenge`` under the MIT licence.

The model also takes a "rater embedding". The reference draws 15 random embeddings from
NumPy's generator seeded with 23 and returns the mean of the 15 scores.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
N_FFT = 512
HOP = 256
MODEL_URL = (
    "https://raw.githubusercontent.com/microsoft/PLC-Challenge/"
    "5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v2.onnx"
)
MODEL_SHA256 = "c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286"

EMBED_ROUNDS = 15
EMBED_SEED = 23

#: The graph needs 7 frames. The reference script fails on shorter audio too.
MIN_SAMPLES = 1281


def features(audio: np.ndarray) -> np.ndarray:
    """``[frames, 257]`` natural log power spectrum divided by 20, as ``plc_mos.py``
    computes it: 256 zeros before the signal, and zeros after it up to a full last frame.
    A bin with zero power gets the smallest non-zero power of the clip minus 120 dB.

    ``audio`` must hold a non-zero sample."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n_frames = -(-(x.size + HOP) // HOP)
    x = np.pad(x, (HOP, (n_frames - 1) * HOP + N_FFT - HOP - x.size))
    # Keep the reference expression. hamming_window() differs in the last bit, and in a
    # frame with a held level the log makes that rounding difference a large one.
    frames = sliding_window_view(x, N_FFT)[::HOP] * np.hamming(N_FFT + 1)[:-1]
    power = np.abs(np.fft.rfft(frames)) ** 2
    nonzero = power > 0
    floor = np.log(power[nonzero].min()) - 12 * np.log(10)
    logp = np.log(power, out=np.full(power.shape, floor), where=nonzero)
    return (logp / 20).astype(np.float32)


class PLCMOS(OnnxMetric):
    """PLCMOS v2: one scalar on the 1-5 scale, higher means better concealment.

    The whole clip is scored in one pass, without windows or a length limit. Audio shorter
    than 1281 samples at 16 kHz raises ``ValueError``.
    """

    name = "plcmos"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="plcmos",
            url=MODEL_URL,
            sha256=MODEL_SHA256,
            license="MIT",
            license_url="https://github.com/microsoft/PLC-Challenge/blob/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/LICENSE",
            sample_rate=SR,
            description="PLCMOS v2 packet loss concealment MOS predictor",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        if audio.size < MIN_SAMPLES:
            raise ValueError(f"PLCMOS needs at least {MIN_SAMPLES} samples at 16 kHz, got {audio.size}")
        embeds = np.random.RandomState(EMBED_SEED).normal(size=(EMBED_ROUNDS, 64))
        return {
            "degraded_audio": features(audio)[np.newaxis, np.newaxis],
            "rater_embed": embeds.astype(np.float32),
        }

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        # One run for each embedding, as the reference does: a batch of 15 copies of the
        # audio needs several times the memory.
        return [
            self.session.run(None, {**feed, "rater_embed": embed[np.newaxis]})[0]
            for embed in feed["rater_embed"]
        ]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.mean(np.asarray(outputs, dtype=np.float64)))
        if not np.isfinite(mos):
            raise ValueError("PLCMOS produced a non-finite score")
        return mos
