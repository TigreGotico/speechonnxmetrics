"""Speaker similarity and speaker-verification metrics, built on speakeronnx.

Requires the optional ``speaker`` extra (``pip install speechonnxmetrics[speaker]``)
for embedding extraction.
"""
from __future__ import annotations

from functools import cached_property
from typing import Optional

import numpy as np

from speechonnxmetrics._dsp.audio import load_audio

try:
    from speakeronnx import DEFAULT_MODEL, SpeakerEmbedder, cosine
except ImportError as exc:
    raise ImportError(
        "speechonnxmetrics.speaker requires the 'speaker' extra: "
        "pip install speechonnxmetrics[speaker]"
    ) from exc


def speaker_similarity(
    deg: np.ndarray,
    sr: int,
    *,
    ref: np.ndarray,
    ref_sr: Optional[int] = None,
    model: Optional[str] = None,
) -> float:
    """Cosine similarity between the speaker embeddings of ``deg`` and ``ref``.

    ``deg``/``ref`` are 1-D float32 waveforms; ``ref_sr`` defaults to ``sr`` when
    both audios already share the same sample rate. ``model`` is a speakeronnx
    registry alias or ``.onnx`` path, defaulting to speakeronnx's ``DEFAULT_MODEL``.
    """
    return SpeakerSimilarity(model).score(deg, sr, ref=ref, ref_sr=ref_sr)


class SpeakerSimilarity:
    """Reusable speaker-similarity scorer with a lazily-loaded embedder.

    Construction never touches the network or disk — the underlying
    :class:`speakeronnx.SpeakerEmbedder` (and its ONNX model download) is created
    only on first use, via a cached property.
    """

    def __init__(self, model: Optional[str] = None) -> None:
        self._model = model or DEFAULT_MODEL

    @cached_property
    def embedder(self) -> SpeakerEmbedder:
        return SpeakerEmbedder(model=self._model)

    def score(
        self,
        deg: np.ndarray,
        sr: int,
        *,
        ref: np.ndarray,
        ref_sr: Optional[int] = None,
    ) -> float:
        """Cosine similarity between ``deg`` and ``ref``, loading the embedder on first call."""
        embedder = self.embedder
        ref_rate = ref_sr if ref_sr is not None else sr
        deg_audio, _ = load_audio(deg, sample_rate=sr, target_sr=embedder.sample_rate)
        ref_audio, _ = load_audio(ref, sample_rate=ref_rate, target_sr=embedder.sample_rate)
        return cosine(
            embedder.embed(deg_audio, sample_rate=embedder.sample_rate),
            embedder.embed(ref_audio, sample_rate=embedder.sample_rate),
        )
