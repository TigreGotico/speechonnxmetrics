"""SCOREQ: speech quality from a wav2vec 2.0 encoder trained with a contrastive loss.

Reference: A. Ragano, J. Skoglund and A. Hines, "SCOREQ: Speech Quality Assessment with
Contrastive Regression", NeurIPS 2024. The graphs are the ONNX files that the authors
publish on Zenodo, and the calls follow ``alessandroragano/scoreq`` (PyPI ``scoreq`` 1.0.1).

There are two training domains, natural speech (the ``telephone`` files) and synthetic
speech, and two modes. The no-reference graph gives a MOS. The reference graph gives a
768-dimensional unit-length embedding, and the score is the Euclidean distance between
the embeddings of the clip and of any clean speech clip (lower is better).

The code is MIT. The weights are **CC BY-NC 4.0 (NonCommercial)**. Commercial use is
forbidden by the weights' licence; selecting these metrics is the caller's decision.
"""
from __future__ import annotations

import numpy as np

from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.base import AudioLike, ModelEntry, OnnxMetric, Score

SR = 16000
URL = "https://zenodo.org/records/15739280/files/"

#: the encoder's total stride; upstream zero-pads the input to a multiple of it
STRIDE = 320
#: one encoder frame needs 400 samples; upstream fails on 320 samples or fewer
MIN_SAMPLES = 2 * STRIDE

_SHA256 = {
    "adapt_nr_telephone.onnx": "d493ba8acfe37d0aa0acceb85a41f22405fc4b9a5101359a6363d919307300b4",
    "adapt_nr_synthetic.onnx": "4be95ad8e3bd9091dcf3bfbbfa747216e53db8db44b1caade5125c99383c02e0",
    "fixed_nmr_telephone.onnx": "899c9959bf48b38d99fdd5227b31182ca9d8253b14b61edd2725eca779a55b49",
    "fixed_nmr_synthetic.onnx": "39cb2151cfda6212550361da4a6739f17b7dc01e03576345b97483617611ea90",
}


class _SCOREQBase(OnnxMetric):
    filename: str
    resampler = staticmethod(hann_resample)  # as upstream resamples

    def __init__(self, **kwargs: object) -> None:
        entry = ModelEntry(
            alias=self.name,
            url=URL + self.filename,
            sha256=_SHA256[self.filename],
            license="CC-BY-NC-4.0",
            license_url="https://zenodo.org/records/15739280",
            sample_rate=SR,
            description="SCOREQ speech quality; NonCommercial weights",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            raise ValueError("cannot score empty audio")
        length = max(MIN_SAMPLES, -(-x.size // STRIDE) * STRIDE)
        return {"audio_input": np.pad(x, (0, length - x.size))[np.newaxis, :]}


class SCOREQ(_SCOREQBase):
    """No-reference SCOREQ MOS, trained on natural speech. Higher is better."""

    name = "scoreq"
    filename = "adapt_nr_telephone.onnx"
    intrusive = False
    range = None
    higher_is_better = True

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.asarray(outputs[0]).reshape(-1)[0])
        if not np.isfinite(mos):
            raise ValueError("SCOREQ produced a non-finite score")
        return mos


class SCOREQSynthetic(SCOREQ):
    """No-reference SCOREQ MOS, trained on synthetic speech. Higher is better."""

    name = "scoreq_synthetic"
    filename = "adapt_nr_synthetic.onnx"


class SCOREQRef(_SCOREQBase):
    """SCOREQ distance to a clean reference, trained on natural speech. Lower is better.

    The reference need not hold the same words, so rate and length can differ. Digital
    silence is accepted, as upstream does."""

    name = "scoreq_ref"
    filename = "fixed_nmr_telephone.onnx"
    intrusive = True
    range = (0.0, 2.0)
    higher_is_better = False

    def __call__(
        self, deg: AudioLike, sr: int, *, ref: AudioLike | None = None, ref_sr: int | None = None
    ) -> Score:
        if ref is None:
            raise ValueError(f"metric {self.name!r} is intrusive and requires ref=...")
        embeddings = [
            self._run(self._frontend(*self._load(audio, rate)))[0]
            for audio, rate in ((deg, sr), (ref, sr if ref_sr is None else ref_sr))
        ]
        return self._postprocess(embeddings)

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        """``outputs`` holds the embedding of the clip and that of the reference."""
        distance = float(np.linalg.norm(outputs[0] - outputs[1]))
        if not np.isfinite(distance):
            raise ValueError("SCOREQ produced a non-finite distance")
        return distance


class SCOREQRefSynthetic(SCOREQRef):
    """SCOREQ distance to a clean reference, trained on synthetic speech. Lower is better."""

    name = "scoreq_ref_synthetic"
    filename = "fixed_nmr_synthetic.onnx"
