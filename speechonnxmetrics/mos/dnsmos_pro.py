"""DNSMOS Pro — no-reference MOS as a Gaussian, from a small convolutional network.

Reference: F. Cumlin, X. Liang, V. Ungureanu, C. K. A. Reddy, C. Schüldt and S. Chatterjee,
"DNSMOS Pro: A Reduced-Size DNN for Probabilistic MOS of Speech", Interspeech 2024.
The publisher releases three models at https://github.com/fcumlin/DNSMOSPro, trained on
NISQA, BVCC and VCC2018. Code and repository are MIT licensed.

The graph takes the log10 STFT magnitude of 16 kHz audio and returns the mean and the
variance of the MOS. The front end is the publisher's ``utils.stft``.
"""
from __future__ import annotations

import numpy as np

from speechonnxmetrics._dsp.resample import kaiser_best_022_resample
from speechonnxmetrics._dsp.stft import stft
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
HF_REPO = "OpenVoiceOS-Model-Exports/dnsmos-pro-onnx"
#: pinned immutable commit SHA
HF_REVISION = "8b70fb97355acb4dc1f08e6b4a6cc7fd62eaf10f"
LICENSE_URL = "https://github.com/fcumlin/DNSMOSPro/blob/72f0fa4f71a41e70f12718be214665b1bf4fcbec/LICENSE"
VERSIONS = ("nisqa", "bvcc", "vcc2018")

N_FFT = 320
HOP = 160
#: the encoder pools over 3 frames, and a clip below two hops has fewer
MIN_SAMPLES = 2 * HOP
#: the length that the publisher's ``dataset.py`` gives each clip
CROP_SAMPLES = 10 * SR


def log_spectrogram(audio: np.ndarray) -> np.ndarray:
    """``[frames, 161]``: ``librosa.stft`` magnitude (zero padding), clipped, then log10."""
    magnitude = np.abs(stft(audio, N_FFT, HOP, N_FFT, pad_mode="constant")).T
    return np.log10(np.clip(magnitude, 1e-7, 1e7))


class DNSMOSPro(OnnxMetric):
    """DNSMOS Pro: ``mos``, the mean of the predicted MOS, and ``var``, its variance.

    The nominal scale is 1 to 5. The model does not limit ``mos`` to it, and nothing here
    clamps. ``version`` selects the training set: ``"nisqa"``, ``"bvcc"`` or ``"vcc2018"``.

    The default scores the whole clip, as the publisher's inference example does.
    ``crop_10s=True`` repeats or cuts the clip to its first 10 s, as the publisher's
    training and evaluation do.
    """

    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, version: str = "nisqa", crop_10s: bool = False, **kwargs: object) -> None:
        if version not in VERSIONS:
            raise ValueError(f"version must be one of {VERSIONS}, not {version!r}")
        self.name = f"dnsmos_pro_{version}"
        self.crop_10s = crop_10s
        entry = ModelEntry(
            alias=self.name,
            hf_repo=HF_REPO,
            hf_file=f"{self.name}.onnx",
            revision=HF_REVISION,
            license="MIT",
            license_url=LICENSE_URL,
            sample_rate=SR,
            # the preset closest to the publisher's soxr_hq in the fixture's measurement
            resampler=kaiser_best_022_resample,
            description=f"DNSMOS Pro, trained on {version.upper()}",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if self.crop_10s and x.size:
            x = np.resize(x, CROP_SAMPLES)
        if x.size < MIN_SAMPLES:
            raise ValueError(f"audio too short for DNSMOS Pro: {x.size} samples at {SR} Hz, at least {MIN_SAMPLES}")
        return {"spec": log_spectrogram(x)[None, None]}

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mean, variance = (float(v) for v in np.asarray(outputs[0], dtype=np.float64).reshape(-1))
        if not (np.isfinite(mean) and np.isfinite(variance)):
            raise ValueError("DNSMOS Pro produced a non-finite score")
        return {"mos": mean, "var": variance}
