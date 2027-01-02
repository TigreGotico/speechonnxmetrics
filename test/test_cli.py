"""CLI: `speechonnxmetrics list` / `speechonnxmetrics score`."""
from __future__ import annotations

import json
import os

import pytest

from speechonnxmetrics.cli import main

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "audio")
SOURCE_WAV = os.path.join(FIXTURES, "source.wav")


def test_list_table(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "stoi" in out
    assert "wer" in out


def test_list_json(capsys):
    assert main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    names = {row["name"] for row in data}
    assert "stoi" in names


def test_list_json_shows_the_licence_and_filters_by_commercial_use(capsys):
    assert main(["list", "--json", "--commercial-use", "no"]) == 0
    data = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert set(data) == {"nisqa", "nisqa_dim", "nisqa_mos_only", "nisqa_tts", "scoreq", "scoreq_ref", "scoreq_ref_synthetic", "scoreq_synthetic", "utmost"}
    assert data["nisqa"]["license"] == "CC-BY-NC-SA-4.0"
    assert data["nisqa"]["commercial_use"] == "no"
    assert data["nisqa"]["license_url"].endswith("/weights/LICENSE_model_weights")


def test_score_happy_path_table(capsys):
    rc = main(["score", SOURCE_WAV, "--ref", SOURCE_WAV, "--metrics", "stoi"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "stoi" in out
    assert SOURCE_WAV in out


def test_score_happy_path_json(capsys):
    rc = main(["score", SOURCE_WAV, "--ref", SOURCE_WAV, "--metrics", "stoi,estoi", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert set(data[SOURCE_WAV]) == {"stoi", "estoi"}


def test_score_unknown_metric_exits_nonzero(capsys):
    rc = main(["score", SOURCE_WAV, "--metrics", "not-a-metric"])
    assert rc != 0
    assert "error" in capsys.readouterr().err


def test_score_missing_ref_for_intrusive_exits_nonzero(capsys):
    rc = main(["score", SOURCE_WAV, "--metrics", "stoi"])
    assert rc != 0
    assert "error" in capsys.readouterr().err


def test_score_bad_audio_path_reports_error_but_exits_nonzero(capsys):
    rc = main(["score", "/no/such/file.wav", "--ref", SOURCE_WAV, "--metrics", "stoi"])
    assert rc != 0
    assert "error" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [
    [],
    pytest.param(["--json"], marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="speechonnxmetrics#142")),
])
def test_score_exits_1_when_a_metric_fails(flags, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"not audio")
    assert main(["score", str(clip), "--ref", str(clip), "--metrics", "stoi", *flags]) == 1
