"""Audiobox-Aesthetics: no-reference aesthetic scores for speech, music and sound.

Reference: A. Tjandra et al., "Meta Audiobox Aesthetics: Unified Automatic Quality
Assessment for Speech, Music, and Sound", arXiv:2502.05139. The weights and the reference
code, ``facebookresearch/audiobox-aesthetics``, are Meta's, under CC BY 4.0.
``conversion/export_audiobox_aesthetics.py`` makes the graph from Meta's checkpoint. The graph
holds the mean and standard deviation that turn the network outputs into scores.

The scores rate how a clip appeals to listeners and how it is produced. They are not a MOS,
and they measure neither intelligibility nor similarity.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

HF_REPO = "OpenVoiceOS-Model-Exports/audiobox-aesthetics-onnx"
HF_REVISION = "6ed11a04fcd2076a16cf41b3d3987cc616e09180"

SR = 16000
#: The reference cuts windows of 10 s with a hop of 10 s, so they do not overlap.
WINDOW = 10 * SR

#: Column order of the graph output: content enjoyment, content usefulness, production
#: complexity, production quality.
AXES = ("ce", "cu", "pc", "pq")


def windows(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``[n, 160000]`` windows and their masks, as ``make_inference_batch`` cuts them: zeros
    fill the last window, and the mask is true on real samples."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("cannot score empty audio")
    padding = -x.size % WINDOW
    wav = np.pad(x, (0, padding)).reshape(-1, WINDOW)
    mask = np.arange(wav.size).reshape(-1, WINDOW) < x.size
    return wav, mask


class AudioboxAesthetics(OnnxMetric):
    """Audiobox-Aesthetics: ``ce``, ``cu``, ``pc`` and ``pq``, nominally 1 to 10.

    Each score is the mean over the windows, weighted by the real samples in each. The model
    does not limit its output to the nominal scale, and nothing here clamps.
    """

    name = "audiobox_aesthetics"
    intrusive = False
    range = (1.0, 10.0)
    higher_is_better = True

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="audiobox_aesthetics",
            hf_repo=HF_REPO,
            hf_file="audiobox-aesthetics.onnx",
            revision=HF_REVISION,
            license="CC-BY-4.0",
            license_url="https://huggingface.co/facebook/audiobox-aesthetics/blob/9b1dd8e5df9af7216e836a98974fe3b82c56ded6/README.md",
            sample_rate=SR,
            resampler=hann_resample,  # as upstream resamples
            description="Audiobox-Aesthetics four-axis aesthetic predictor",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        wav, mask = windows(audio)
        return {"wav": wav, "mask": mask}

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        # The graph has a fixed batch size of 1.
        rows = [
            self.session.run(None, {"wav": wav[np.newaxis], "mask": mask[np.newaxis]})[0]
            for wav, mask in zip(feed["wav"], feed["mask"])
        ]
        return [np.concatenate(rows), feed["mask"].sum(axis=1)]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        rows, real_samples = outputs
        means = np.average(rows.astype(np.float64), axis=0, weights=real_samples)
        if not np.all(np.isfinite(means)):
            raise ValueError("Audiobox-Aesthetics produced a non-finite score")
        return dict(zip(AXES, means.tolist()))
