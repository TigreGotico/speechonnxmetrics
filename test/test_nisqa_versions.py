"""NISQA versions: the frontend settings of each checkpoint, the registry entries and
(network-marked) parity with upstream NISQA.

``fixtures/generate_nisqa_versions_fixture.py`` writes the reference scores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import registry
from speechonnxmetrics.mos import NISQA

FIXTURES = Path(__file__).parent / "fixtures"
SCORES = json.loads((FIXTURES / "nisqa_versions_fixture.json").read_text())["scores"]


class StubSession:
    def __init__(self, width: int) -> None:
        self.width = width
        self.feeds: list[np.ndarray] = []

    def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append(feed["segments"])
        return [np.full((1, self.width), 3.0, dtype=np.float32)]


def _noise(n: int) -> np.ndarray:
    return np.random.RandomState(0).uniform(-0.5, 0.5, n).astype(np.float32)


# one second at 48 kHz gives 101 mel frames, so 87 windows of 15 frames
@pytest.mark.parametrize(
    "version,segments,width,score",
    [
        (None, 22, 5, {"mos": 3.0, "noi": 3.0, "dis": 3.0, "col": 3.0, "loud": 3.0}),
        ("dim", 22, 5, {"mos": 3.0, "noi": 3.0, "dis": 3.0, "col": 3.0, "loud": 3.0}),
        ("mos_only", 22, 1, 3.0),
        ("tts", 87, 1, 3.0),
    ],
)
def test_each_version_segments_as_its_checkpoint_says(version, segments, width, score) -> None:
    metric = NISQA(version)
    metric._session = session = StubSession(width)
    assert metric(_noise(48000), 48000) == score
    assert session.feeds[0].shape == (1, segments, 1, 48, 15)


@pytest.mark.parametrize("version,hop,limit", [("mos_only", 4, 1300), ("tts", 1, 6000)])
def test_a_clip_above_ms_max_segments_is_refused(version: str, hop: int, limit: int) -> None:
    metric = NISQA(version)
    metric._session = session = StubSession(1)
    # limit * hop windows fit, and one more window is too many
    frames = limit * hop + 14
    assert metric(_noise((frames - 1) * 80), 8000) == 3.0
    with pytest.raises(ValueError, match=f"at most {limit}"):
        metric(_noise(frames * 80), 8000)
    assert len(session.feeds) == 1


@pytest.mark.parametrize("version", ["dim", "mos_only", "tts"])
def test_each_version_has_a_registered_name(version: str) -> None:
    entry = registry.get(f"nisqa_{version}")
    assert entry.fn.name == f"nisqa_{version}" and not entry.intrusive
    assert entry.fn.model.hf_file == ("nisqa.onnx" if version == "dim" else f"nisqa_{version}.onnx")
    assert NISQA(version=version).model_info == entry.fn.model_info


def test_the_unsuffixed_name_is_the_five_dimension_model() -> None:
    assert registry.get("nisqa").fn.model_info == registry.get("nisqa_dim").fn.model_info


def test_an_unknown_version_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown NISQA version 'v3'"):
        NISQA("v3")


@pytest.mark.models
@pytest.mark.parametrize("version,clip", [(v, c) for v, scores in SCORES.items() for c in scores])
def test_parity_with_upstream(version: str, clip: str) -> None:
    got = NISQA(version)(str(FIXTURES.parent.parent / clip), None)
    want = SCORES[version][clip]
    assert got == pytest.approx(want if version == "dim" else want["mos"], abs=1e-4)
