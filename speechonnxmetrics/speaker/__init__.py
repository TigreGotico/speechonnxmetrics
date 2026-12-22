"""Speaker similarity metrics: cosine similarity and verification metrics (EER, minDCF).

Embedding extraction requires the optional ``speaker`` extra
(``pip install speechonnxmetrics[speaker]``); ``eer``, ``min_dcf`` and
``equal_error_threshold`` are pure numpy and work without it.
"""
from importlib.util import find_spec

from speechonnxmetrics.speaker.verification import eer, equal_error_threshold, min_dcf

__all__ = [
    "SpeakerSimilarity",
    "speaker_similarity",
    "eer",
    "min_dcf",
    "equal_error_threshold",
]


_LAZY = {"SpeakerSimilarity", "speaker_similarity"}


def __getattr__(name: str):
    # Import speakeronnx only when an embedding-based name is requested.
    if name in _LAZY:
        from speechonnxmetrics.speaker import similarity

        return getattr(similarity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # help() and tab completion read each listed name, so a name that cannot load breaks them.
    hidden = _LAZY if find_spec("speakeronnx") is None else set()
    return sorted(set(__all__) - hidden)
