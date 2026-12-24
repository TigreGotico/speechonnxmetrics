"""Public scoring API: :func:`score`, :func:`score_batch`, :func:`list_metrics`.

Only audio metrics (``kind="audio"`` in the registry) are scored here — text metrics
(WER/CER/...) compare strings, not audio, and are called directly from
:mod:`speechonnxmetrics.asr` instead.

``score_batch`` is the hot path for eval loops: each requested metric is resolved
from the registry exactly once and reused across every item, so an
:class:`~speechonnxmetrics.base.OnnxMetric` builds its session on the first item and
every later item reuses it. A metric raising on one item is recorded as a failure for
that item only — the rest of the batch keeps running, because a single corrupt file
must not sink an hours-long eval run. ``score`` raises the failure to the caller.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

from speechonnxmetrics._dsp.audio import AudioLoadError, load_audio
from speechonnxmetrics.base import OnnxMetric
from speechonnxmetrics.registry import RegistryEntry
from speechonnxmetrics.registry import get as _get_entry
from speechonnxmetrics.registry import list_metrics as list_metrics  # noqa: F401 (re-export)

AudioLike = Any

#: providers-bound clones of ONNX-backed registry metrics, keyed by
#: ``(metric name, providers tuple)`` — mirrors the registry's one-instance-per-metric
#: pattern so a given ``providers=...`` call reuses its session across a whole batch
#: (and across calls) instead of rebuilding it every time.
_providers_cache: dict[tuple[str, tuple[str, ...]], OnnxMetric] = {}


def _resolve(names: Sequence[str]) -> list[RegistryEntry]:
    if not names:
        raise ValueError("metrics must not be empty")
    seen: set[str] = set()
    entries = []
    for name in names:
        key = name.lower()
        if key in seen:
            raise ValueError(f"duplicate metric name in request: {name!r}")
        seen.add(key)
        entry = _get_entry(name)
        if entry.kind != "audio":
            raise ValueError(f"metric {name!r} is a text metric — call speechonnxmetrics.asr.{entry.name} directly")
        entries.append(entry)
    return entries


def _bind_providers(entries: list[RegistryEntry], providers: Sequence[str] | None) -> list[RegistryEntry]:
    """Rebind each ONNX-backed entry in ``entries`` to a ``providers``-specific metric
    instance. Non-ONNX metrics (the pure-numpy intrusive ones) are untouched — they
    have no session/providers to bind. A no-op when ``providers`` is ``None``, which
    leaves every metric on its default (env-var-resolved) providers."""
    if providers is None:
        return entries
    key_providers = tuple(providers)
    bound = []
    for entry in entries:
        if not isinstance(entry.fn, OnnxMetric):
            bound.append(entry)
            continue
        cache_key = (entry.name, key_providers)
        metric = _providers_cache.get(cache_key)
        if metric is None:
            metric = entry.fn._with_providers(providers)
            _providers_cache[cache_key] = metric
        bound.append(replace(entry, fn=metric))
    return bound


def _prepare(names: Sequence[str], providers: Sequence[str] | None, has_refs: bool) -> list[RegistryEntry]:
    entries = _bind_providers(_resolve(names), providers)
    for entry in entries:
        if entry.intrusive and not has_refs:
            raise ValueError(f"metric {entry.name!r} is intrusive and requires refs=...")
    return entries


def _load_pair(audio: AudioLike, ref: AudioLike | None, sr: int | None, ref_sr: int | None) -> tuple[Any, ...]:
    """``(audio, rate, ref, ref_rate)``, the last two ``None`` without a reference."""
    deg = load_audio(audio, sample_rate=sr)
    if ref is None:
        return (*deg, None, None)
    return (*deg, *load_audio(ref, sample_rate=sr if ref_sr is None else ref_sr))


def _score_metric(entry: RegistryEntry, pair: tuple[Any, ...]) -> dict[str, float]:
    audio, rate, ref, ref_rate = pair
    value = entry.fn(audio, rate, ref=ref, ref_sr=ref_rate)
    if isinstance(value, dict):
        return {f"{entry.name}.{k}": v for k, v in value.items()}
    return {entry.name: value}


def score_batch(
    audios: Sequence[AudioLike],
    metrics: Sequence[str],
    refs: Sequence[AudioLike] | None = None,
    sr: int | None = None,
    providers: Sequence[str] | None = None,
    ref_sr: int | None = None,
) -> list[dict[str, Any]]:
    """Score every item in ``audios`` against every metric in ``metrics``.

    ``refs``, when given, must have the same length as ``audios``. Each metric name is
    resolved from the registry once, so an ONNX-backed metric's session is built on
    the first item and reused for the rest. A metric that raises on a given item does
    not abort the batch: that item's value for that metric is ``None`` and the
    exception message is recorded under ``"_errors"`` in the item's result dict.

    ``sr`` is the sample rate of raw arrays and raw PCM bytes, and ``ref_sr`` is that of
    raw references. ``ref_sr`` defaults to ``sr``. An audio file states its own rate.

    ``providers`` overrides the onnxruntime execution providers (e.g.
    ``["CUDAExecutionProvider", "CPUExecutionProvider"]``) for every ONNX-backed metric
    in this call, taking precedence over the ``SPEECHONNXMETRICS_PROVIDERS`` env var
    described in :mod:`speechonnxmetrics.base`. Leave it ``None`` to use each metric's
    default. Non-ONNX metrics (the pure-numpy intrusive ones) ignore it.

    ``utmosv2_5fold`` is the exception to the reuse: it holds one of its five graphs at a time,
    so it loads each of them again for each item.
    """
    if refs is not None and len(refs) != len(audios):
        raise ValueError(f"refs ({len(refs)}) and audios ({len(audios)}) must have the same length")
    entries = _prepare(metrics, providers, has_refs=refs is not None)

    results: list[dict[str, Any]] = []
    for i, deg in enumerate(audios):
        ref = refs[i] if refs is not None else None
        row: dict[str, Any] = {}
        errors: dict[str, str] = {}
        try:
            pair = _load_pair(deg, ref, sr, ref_sr)
        except AudioLoadError as exc:
            for entry in entries:
                row[entry.name] = None
                errors[entry.name] = str(exc)
            row["_errors"] = errors
            results.append(row)
            continue

        for entry in entries:
            try:
                row.update(_score_metric(entry, pair))
            except Exception as exc:  # noqa: BLE001 - one bad item must not sink the batch
                row[entry.name] = None
                errors[entry.name] = str(exc)
        if errors:
            row["_errors"] = errors
        results.append(row)
    return results


def score(
    audio: AudioLike,
    metrics: Sequence[str],
    ref: AudioLike | None = None,
    sr: int | None = None,
    providers: Sequence[str] | None = None,
    ref_sr: int | None = None,
) -> dict[str, Any]:
    """Score a single ``audio`` item against every metric in ``metrics``.

    A failure raises its own exception (:class:`~speechonnxmetrics.AudioLoadError`,
    :class:`~speechonnxmetrics.SilentAudioError` or what the metric raised), and the
    metrics after it do not run. :func:`score_batch` records failures instead. It also
    describes the other arguments."""
    entries = _prepare(metrics, providers, has_refs=ref is not None)
    pair = _load_pair(audio, ref, sr, ref_sr)
    row: dict[str, Any] = {}
    for entry in entries:
        row.update(_score_metric(entry, pair))
    return row
