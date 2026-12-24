"""TorchAudio-SQUIM objective — STOI, wideband PESQ and SI-SDR estimates without a reference.

Reference: A. Kumar, K. Tan, Z. Ni, P. Manocha, X. Zhang, E. Henderson and B. Xu,
"TorchAudio-SQUIM: Reference-less Speech Quality and Intelligibility Measures in
TorchAudio", ICASSP 2023.

The model is ``torchaudio.pipelines.SQUIM_OBJECTIVE``. torchaudio is BSD-2-Clause, and it
states that the weights are CC BY 4.0.
"""
from __future__ import annotations

import numpy as np

from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
HF_REPO = "OpenVoiceOS-Model-Exports/squim-objective-onnx"
#: pinned immutable commit SHA
HF_REVISION = "REVISION-PENDING"
LICENSE_URL = "https://github.com/pytorch/audio/blob/v2.11.1/src/torchaudio/pipelines/_squim_pipeline.py"

#: the kernel of the first convolution, one frame
MIN_SAMPLES = 64
OUTPUTS = ("stoi", "pesq", "si_sdr")


class SquimObjective(OnnxMetric):
    """SQUIM objective: ``stoi`` (0 to 1), ``pesq`` (wideband, about 1 to 4.6) and ``si_sdr``
    (dB). Each estimates what the intrusive measure gives against the clean signal."""

    name = "squim_objective"
    intrusive = False
    range = None
    higher_is_better = True

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="squim_objective",
            hf_repo=HF_REPO,
            hf_file="squim_objective.onnx",
            revision=HF_REVISION,
            license="CC-BY-4.0",
            license_url=LICENSE_URL,
            sample_rate=SR,
            resampler=hann_resample,
            description="TorchAudio-SQUIM objective STOI, PESQ and SI-SDR estimates",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < MIN_SAMPLES:
            raise ValueError(f"audio too short for SQUIM: {x.size} samples at {SR} Hz, at least {MIN_SAMPLES}")
        return {"wave": x[np.newaxis, :]}

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        scores = {name: float(np.asarray(out).reshape(-1)[0]) for name, out in zip(OUTPUTS, outputs)}
        if not all(np.isfinite(v) for v in scores.values()):
            raise ValueError("SQUIM objective produced a non-finite score")
        return scores
