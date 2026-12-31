"""DNSMOS scores the windows that ``dnsmos_local.py`` scores, or each full window.

``fixtures/generate_mos_resample_fixture.py`` writes ``mos_long_fixture.json``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.mos import DNSMOS, DNSMOSP808
from speechonnxmetrics.mos.dnsmos import WINDOW_SAMPLES, segment

FIXTURES = Path(__file__).parent / "fixtures"
spec = importlib.util.spec_from_file_location("mos_long_clip", FIXTURES / "mos_long_clip.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
long_clip = module.long_clip


def _starts(windows: np.ndarray) -> list[int]:
    """The second at which each window of a ramp starts."""
    return [int(w[0]) // 16000 for w in windows]


def test_the_default_windows_are_the_ones_of_the_upstream_script() -> None:
    # float rounding makes the windows that start at 7 s to 23 s one sample short there
    x = np.arange(36 * 16000, dtype=np.float32)
    assert _starts(segment(x)) == [0, 1, 2, 3, 4, 5, 6, 24, 25, 26]


def test_the_default_skips_the_windows_at_119_to_122_s() -> None:
    x = np.arange(132 * 16000, dtype=np.float32)
    assert _starts(segment(x)) == [*range(7), *range(24, 119)]


def test_the_default_counts_whole_seconds() -> None:
    # 2 windows fit in 10.5 s, and the script counts int(10 - 9.01) + 1 = 1
    x = np.arange(int(10.5 * 16000), dtype=np.float32)
    assert _starts(segment(x)) == [0]
    assert _starts(segment(x, all_windows=True)) == [0, 1]


@pytest.mark.parametrize("seconds, count", [(16.5, 8), (17.5, 9), (36, 27)])
def test_all_windows_takes_each_full_window(seconds, count) -> None:
    x = np.arange(int(seconds * 16000), dtype=np.float32)
    windows = segment(x, all_windows=True)
    assert windows.shape == (count, WINDOW_SAMPLES)
    assert _starts(windows) == list(range(count))


@pytest.mark.models
@pytest.mark.parametrize("key, rate, resampy", [
    ("16000", 16000, "0.4.3"), ("8000", 8000, "0.4.3"), ("8000_resampy022", 8000, "0.2.2"),
])
def test_a_long_clip_scores_as_upstream(key, rate, resampy) -> None:
    want = json.loads((FIXTURES / "mos_long_fixture.json").read_text())[key]
    clip = long_clip()[:: 16000 // rate].astype(np.float32) / 32768.0
    assert DNSMOSP808(resampy=resampy)(clip, rate) == pytest.approx(want["p808"], abs=1e-5)
    assert DNSMOS(resampy=resampy)(clip, rate) == pytest.approx(want["default"], abs=1e-5)
    got = DNSMOS(personalized=True, resampy=resampy)(clip, rate)
    assert got == pytest.approx(want["personalized"], abs=5e-4)  # as TOL in test_mos.py


@pytest.mark.models
def test_all_windows_gives_the_mean_over_each_window() -> None:
    clip = long_clip().astype(np.float32) / 32768.0
    windows = [clip[s : s + WINDOW_SAMPLES] for s in range(0, clip.size - WINDOW_SAMPLES + 1, 16000)]
    assert len(windows) == 28
    each = [DNSMOSP808()(w, 16000) for w in windows]
    assert DNSMOSP808(all_windows=True)(clip, 16000) == pytest.approx(np.mean(each), abs=1e-5)
    triplets = [DNSMOS()(w, 16000) for w in windows]
    mean = {k: np.mean([t[k] for t in triplets]) for k in triplets[0]}
    assert DNSMOS(all_windows=True)(clip, 16000) == pytest.approx(mean, abs=1e-5)


@pytest.mark.models
@pytest.mark.parametrize("name", ["two_model", "speechmos"])
def test_each_version_scores_a_long_clip_as_its_upstream(name) -> None:
    want = json.loads((FIXTURES / "mos_long_fixture.json").read_text())[f"16000_{name}"]
    metric = DNSMOS(version=name) if name == "two_model" else DNSMOSP808(version=name)
    clip = long_clip().astype(np.float32) / 32768.0
    assert metric(clip, 16000) == pytest.approx(want, abs=1e-5)


def test_all_windows_changes_nothing_for_the_9_s_windows() -> None:
    x = np.arange(36 * 16000, dtype=np.float32)
    assert np.array_equal(segment(x, length=9), segment(x, all_windows=True, length=9))


@pytest.mark.models
@pytest.mark.parametrize("metric", [
    DNSMOS(), DNSMOS(personalized=True), DNSMOS(version="two_model"), DNSMOSP808(),
], ids=lambda m: m.name)
def test_a_long_clip_runs_one_window_at_a_time(metric, monkeypatch) -> None:
    sessions = metric.session if isinstance(metric.session, tuple) else (metric.session,)
    batches = []
    for session in sessions:
        def run(outputs, feed, *, real=session.run):
            batches.append(feed["input_1"].shape[0])
            return real(outputs, feed)

        monkeypatch.setattr(session, "run", run)
    metric(np.full(20 * 16000, 0.1, dtype=np.float32), 16000)
    assert set(batches) == {1}
