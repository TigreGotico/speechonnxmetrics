"""URL downloads: a failed transfer leaves nothing that a later call reads as a model."""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request

import pytest

from speechonnxmetrics import resolver
from speechonnxmetrics.base import ModelEntry, OnnxMetric
from speechonnxmetrics.resolver import ChecksumError, download_url, resolve

URL = "https://example.invalid/models/m.onnx?download=1"
PAYLOAD = bytes(range(256)) * 5000


class _Broken(io.BytesIO):
    """A connection that drops after the first 1000 bytes, as ``http.client`` reports it."""

    def read(self, size=-1):
        if size is None or size < 0 or self.tell():
            raise ConnectionResetError("connection reset by peer")
        return super().read(1000)


class _Refused(io.BytesIO):
    def read(self, *args):
        raise ConnectionResetError("connection reset by peer")


def _files(folder) -> list[str]:
    return [name for _, _, names in os.walk(folder) for name in names]


@pytest.mark.parametrize("response", [_Broken, _Refused])
def test_a_failed_download_is_not_cached(tmp_path, monkeypatch, response):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: response(PAYLOAD))
    with pytest.raises(ConnectionResetError):
        download_url(URL, str(tmp_path))
    assert _files(tmp_path) == []

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(PAYLOAD))
    with open(download_url(URL, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


def test_a_complete_download_is_fetched_once(tmp_path, monkeypatch):
    requests = []

    def urlopen(url, timeout):
        requests.append(url)
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    path = resolve(URL, cache_dir=str(tmp_path))
    assert resolve(URL, cache_dir=str(tmp_path)) == path
    assert os.path.basename(path) == "m.onnx"
    assert _files(tmp_path) == ["m.onnx"]
    assert requests == [URL]


def test_a_file_with_another_checksum_is_refused_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(PAYLOAD))
    with pytest.raises(ChecksumError, match="expected " + "0" * 64):
        download_url(URL, str(tmp_path), sha256="0" * 64)
    assert _files(tmp_path) == []
    download_url(URL, str(tmp_path), sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert _files(tmp_path) == ["m.onnx"]


class _UrlMetric(OnnxMetric):
    name = "url_metric"

    def _frontend(self, audio, sr):
        return {}

    def _postprocess(self, outputs):
        return 0.0


def test_a_url_metric_resolves_its_url_and_checksum(monkeypatch):
    calls = []

    class Stop(Exception):
        pass

    def fake_resolve(ref, **kwargs):
        calls.append((ref, kwargs["sha256"]))
        raise Stop

    monkeypatch.setattr(resolver, "resolve", fake_resolve)
    metric = _UrlMetric(ModelEntry(alias="m", url=URL, sha256="ab" * 32))
    with pytest.raises(Stop):
        _ = metric.session
    assert calls == [(URL, "ab" * 32)]
    assert metric.model_info == {"url": URL, "sha256": "ab" * 32}
