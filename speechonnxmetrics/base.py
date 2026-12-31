"""``Metric`` protocol and the ``OnnxMetric`` base class for ONNX-backed metrics.

Every ONNX-backed metric (MOS predictors, speaker-similarity, …) subclasses
:class:`OnnxMetric` and implements two hooks: :meth:`OnnxMetric._frontend` turns a
loaded audio array into an ONNX input feed, :meth:`OnnxMetric._postprocess` turns the
raw ONNX outputs into a score. Everything else — resampling, session creation,
thread-safe lazy init, batching — lives here so adapters stay pure numeric code.

The onnxruntime :class:`~onnxruntime.InferenceSession` is never created in
``__init__``: constructing a metric must not touch the network or the disk. The
session is created lazily, behind a lock, on first use.
"""
from __future__ import annotations

import abc
import copy
import os
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, Union, runtime_checkable

import numpy as np

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics._dsp.resample import Resampler, kaiser_resample

AudioLike = Union[str, Path, bytes, np.ndarray]
Score = Union[float, dict[str, float]]

#: onnxruntime execution providers used when nothing else is requested.
DEFAULT_PROVIDERS = ["CPUExecutionProvider"]
#: comma-separated provider list, e.g. ``"CUDAExecutionProvider,CPUExecutionProvider"``.
#: The zero-code-change knob for batch pipelines: :meth:`OnnxMetric.__init__` leaves
#: ``providers`` unresolved when the caller passes ``None``, and this env var is read
#: at session-build time instead — so switching a pipeline to GPU never means touching
#: the code that calls ``score()``/``score_batch()``.
PROVIDERS_ENV_VAR = "SPEECHONNXMETRICS_PROVIDERS"

#: One step of 16-bit PCM. A clip whose peak stays below it holds no sample that a
#: 16-bit file can tell apart from zero, so it is digital silence.
SILENCE_PEAK = 1.0 / 32768.0


class SilentAudioError(ValueError):
    """Raised when a no-reference metric gets digital silence. A quality judge has no
    speech to rate in such a clip, and the score it would return is meaningless."""


def _env_providers() -> list[str]:
    """Parse :data:`PROVIDERS_ENV_VAR`; falls back to :data:`DEFAULT_PROVIDERS` when
    the variable is unset or empty."""
    raw = os.environ.get(PROVIDERS_ENV_VAR, "")
    providers = [p.strip() for p in raw.split(",") if p.strip()]
    return providers or list(DEFAULT_PROVIDERS)


def _resolve_providers(requested: Sequence[str], available: Sequence[str]) -> list[str]:
    """Intersect ``requested`` with onnxruntime's ``available`` providers, preserving
    ``requested`` order, and guarantee ``CPUExecutionProvider`` is present as the final
    fallback — a misspelled or unbuilt provider (e.g. asking for CUDA on a CPU-only
    onnxruntime install) must never crash session creation. It gives a warning."""
    resolved = [p for p in requested if p in available]
    dropped = [p for p in requested if p not in available]
    if dropped:
        warnings.warn(
            f"execution providers not available: {', '.join(dropped)}; available: {', '.join(available)}",
            RuntimeWarning,
            stacklevel=2,
        )
    if "CPUExecutionProvider" not in resolved:
        resolved.append("CPUExecutionProvider")
    return resolved


@runtime_checkable
class Metric(Protocol):
    """Shape every audio metric — ONNX-backed or pure-numpy — conforms to."""

    name: str
    #: native/expected sample rate; ``None`` means the metric accepts any rate.
    sample_rate: int | None
    #: whether scoring requires a reference signal.
    intrusive: bool
    #: ``(low, high)`` bound on the returned score, or ``None`` if unbounded.
    range: tuple[float, float] | None
    #: whether a larger score means better quality.
    higher_is_better: bool

    def __call__(
        self, deg: AudioLike, sr: int, *, ref: AudioLike | None = None, ref_sr: int | None = None
    ) -> Score: ...


@dataclass
class ModelEntry:
    """Describes one ONNX model backing a metric — resolution + provenance.

    A model comes from ``hf_file`` in ``hf_repo`` at ``revision``, or from ``url`` with the
    content that ``sha256`` pins."""

    alias: str
    hf_repo: str = ""
    hf_file: str = ""
    revision: str | None = None
    #: SPDX identifier of the licence of the weights
    license: str = ""
    #: native sample rate the model expects; input is resampled to this.
    #: ``None`` means the model is rate-adaptive and audio is passed through untouched.
    sample_rate: int | None = 16000
    description: str = ""
    #: model-specific extra fields (frontend params, output layout, …).
    extra: dict[str, Any] = field(default_factory=dict)
    url: str = ""
    sha256: str | None = None
    #: where the publisher of the model states ``license``
    license_url: str = ""
    #: the preset that brings audio to ``sample_rate``, as the reference implementation does
    resampler: Resampler = kaiser_resample


class OnnxMetric(abc.ABC):
    """Base class for ONNX-backed metrics.

    Subclasses set the class attributes ``name``, ``intrusive``, ``range``,
    ``higher_is_better``, provide a :class:`ModelEntry` via ``model``, and implement
    :meth:`_frontend` and :meth:`_postprocess`. The inference session is created
    lazily and thread-safely on first call, never in ``__init__``.
    """

    name: str
    intrusive: bool = False
    range: tuple[float, float] | None = None
    higher_is_better: bool = True

    def __init__(
        self,
        model: ModelEntry,
        *,
        providers: Sequence[str] | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model = model
        #: ``None`` means "resolve from the environment at session-build time"; see
        #: :func:`_env_providers`. An explicit list here always wins over the env var.
        self.providers = list(providers) if providers is not None else None
        self.cache_dir = cache_dir
        self._session: Any = None
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int | None:
        return self.model.sample_rate

    @property
    def model_info(self) -> dict[str, str | None]:
        """Provenance of the backing ONNX model: ``repo_id``, ``filename`` and the
        pinned ``revision``, or ``url`` and ``sha256`` for a model from a URL.
        Downstream evaluators can record this per prediction row so a judge's exact weights are always reproducible from a result set alone."""
        if self.model.url:
            return {"url": self.model.url, "sha256": self.model.sha256}
        return {
            "repo_id": self.model.hf_repo,
            "filename": self.model.hf_file,
            "revision": self.model.revision,
        }

    # ------------------------------------------------------------------ #
    # session management
    # ------------------------------------------------------------------ #
    @property
    def session(self) -> Any:
        """The lazily-created onnxruntime session, resolving/downloading the model
        on first access."""
        if self._session is None:
            with self._lock:
                if self._session is None:
                    self._session = self._create_session()
        return self._session

    def _create_session(self, hf_file: str | None = None) -> Any:
        """A session of the model, or of another ``hf_file`` of the same repo."""
        import onnxruntime as ort  # type: ignore[import-untyped]

        from speechonnxmetrics.resolver import resolve

        requested = list(self.providers) if self.providers is not None else _env_providers()
        providers = _resolve_providers(requested, ort.get_available_providers())
        path = resolve(
            self.model.url or hf_file or self.model.hf_file,
            hf_repo=self.model.hf_repo,
            revision=self.model.revision,
            cache_dir=self.cache_dir,
            sha256=self.model.sha256,
        )
        return ort.InferenceSession(path, providers=providers)

    def _with_providers(self, providers: Sequence[str] | None) -> "OnnxMetric":
        """Return a copy of this metric bound to ``providers``, with its own lazily
        built session — used by :func:`speechonnxmetrics.score`/``score_batch`` to
        score a single call on different providers without mutating (or racing) a
        shared, module-wide singleton instance."""
        clone = copy.copy(self)
        clone.providers = list(providers) if providers is not None else None
        clone._session = None
        clone._lock = threading.Lock()
        return clone

    def close(self) -> None:
        """Release the underlying onnxruntime session, if one was created."""
        with self._lock:
            self._session = None

    def __enter__(self) -> "OnnxMetric":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # subclass hooks
    # ------------------------------------------------------------------ #
    @abc.abstractmethod
    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        """Turn a mono float32 array at ``sr`` into an ONNX input feed."""

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        """Run the session on ``feed``. A model that needs several runs overrides this."""
        return self.session.run(None, feed)

    @abc.abstractmethod
    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        """Turn raw ONNX outputs into a score (a float, or a dict for multi-head models)."""

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def _load(self, audio: AudioLike, sr: int | None) -> tuple[np.ndarray, int]:
        target = self.model.sample_rate
        x, out_sr = load_audio(audio, sample_rate=sr)
        if target is not None and out_sr != target:
            x = self.model.resampler(x, out_sr, target)
            out_sr = target
        return x, out_sr

    def __call__(
        self, deg: AudioLike, sr: int, *, ref: AudioLike | None = None, ref_sr: int | None = None
    ) -> Score:
        if self.intrusive and ref is None:
            raise ValueError(f"metric {self.name!r} is intrusive and requires ref=...")
        audio, out_sr = self._load(deg, sr)
        if not self.intrusive and audio.size and np.max(np.abs(audio)) < SILENCE_PEAK:
            raise SilentAudioError(f"metric {self.name!r} cannot rate digital silence")
        outputs = self._run(self._frontend(audio, out_sr))
        return self._postprocess(outputs)
