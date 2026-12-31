"""UTMOST — no-reference quality MOS for emotional and expressive speech synthesis.

Reference: J. Park, H. Kim, Y. Park, R. Kawamatsu, W. Nakata, Y. Saito, S. Fukayama
and J. Nam, "UTMOST: A Multi-Task Model for Assessing Emotional Speech Synthesis",
arXiv:2612.00824. The model is a fine-tuned WavLM-Large with the UTMOS22 score as a
side feature, from ``sarulab-speech/UTMOST``.

UTMOST also predicts an emotion-similarity MOS, valence, arousal, dominance and an
emotion category. This metric exposes only the quality MOS (qMOS): it does not depend on
a requested emotion, so the exported graph has no emotion input. The graph crops to the
central 8 s, normalises the waveform and averages over the 64 listener embeddings.

The weights are **CC BY-NC 4.0 (NonCommercial)**. Commercial use is forbidden by the
weights' licence; selecting this metric is the caller's decision, and nothing here
blocks it.
"""
from __future__ import annotations

import numpy as np

from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
HF_REPO = "OpenVoiceOS-Model-Exports/utmost-onnx"
HF_REVISION = "0fb5d7e3328531ff8f06c3b7f1963974fcb24840"

#: One WavLM frame needs 400 samples; shorter audio is zero-padded up to it.
MIN_SAMPLES = 400


class UTMOST(OnnxMetric):
    """UTMOST quality MOS: one scalar on the 1-5 scale, higher is better."""

    name = "utmost"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="utmost",
            hf_repo=HF_REPO,
            hf_file="utmost.onnx",
            revision=HF_REVISION,
            license="CC-BY-NC-4.0",
            license_url="https://huggingface.co/sarulab-speech/UTMOST/blob/b2c77d39a40a7ff097b2cd722c2be910d69cc818/README.md",
            sample_rate=SR,
            resampler=hann_resample,
            description="UTMOST quality MOS (qMOS) for emotional speech synthesis; NonCommercial weights",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            raise ValueError("cannot score empty audio")
        if x.size < MIN_SAMPLES:
            x = np.pad(x, (0, MIN_SAMPLES - x.size))
        return {"wave": x[np.newaxis, :]}

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.asarray(outputs[0], dtype=np.float64).reshape(-1)[0])
        if not np.isfinite(mos):
            raise ValueError("UTMOST produced a non-finite score")
        return mos
