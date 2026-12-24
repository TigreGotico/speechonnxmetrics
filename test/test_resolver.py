"""URL downloads: a failed transfer leaves nothing that a later call reads as a model."""
from __future__ import annotations

import hashlib
import os
import socket
import threading
from http.client import RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

import pytest

from speechonnxmetrics import resolver
from speechonnxmetrics.base import ModelEntry, OnnxMetric
from speechonnxmetrics.resolver import ChecksumError, download_url, resolve

PAYLOAD = bytes(range(256)) * 5000


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests.append(self.path)
        fault = self.server.fault if len(self.server.requests) <= self.server.failures else None
        if fault == "drop":  # the connection closes with no answer
            return
        if fault in ("404", "503"):
            self.send_error(int(fault))
            return
        self.send_response(200)
        if fault == "empty":  # the body ends where the connection closes
            self.end_headers()
            return
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(PAYLOAD if fault is None else PAYLOAD[:100_000])
        self.wfile.flush()
        if fault == "reset":
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
            self.connection.close()
        elif fault == "stall":
            self.server.release.wait(30)

    def log_message(self, *args):
        pass


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(resolver, "RETRY_PAUSES", (0, 0), raising=False)


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.requests, httpd.fault, httpd.release = [], None, threading.Event()
    httpd.failures = 100
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/models/m.onnx?download=1"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.release.set()
    httpd.shutdown()
    httpd.server_close()


def _files(folder) -> list[str]:
    return [name for _, _, names in os.walk(folder) for name in names]


@pytest.mark.parametrize("fault", ["short", "reset", "stall", "empty"])
def test_a_failed_download_is_not_cached(tmp_path, monkeypatch, server, fault):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault = fault
    with pytest.raises(OSError):
        download_url(server.url, str(tmp_path))
    assert _files(tmp_path) == []

    server.fault = None
    monkeypatch.setattr(resolver, "TIMEOUT", 60)  # the next call gets the normal timeout
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


TRANSIENT = [
    ("503", HTTPError), ("drop", RemoteDisconnected), ("short", ConnectionError),
    ("reset", ConnectionResetError), ("stall", TimeoutError),
]


@pytest.mark.xfail(strict=True, reason="a download is tried once")
@pytest.mark.parametrize("fault", [fault for fault, _ in TRANSIENT])
def test_a_download_that_fails_once_is_tried_again(tmp_path, monkeypatch, server, fault):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault, server.failures = fault, 1
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD
    assert len(server.requests) == 2
    assert _files(tmp_path) == ["m.onnx"]


@pytest.mark.xfail(strict=True, reason="a download is tried once")
@pytest.mark.parametrize("fault, error", TRANSIENT)
def test_a_download_that_always_fails_gives_its_error_after_three_tries(tmp_path, monkeypatch, server, fault, error):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault = fault
    with pytest.raises(error):
        download_url(server.url, str(tmp_path))
    assert len(server.requests) == 3
    assert _files(tmp_path) == []


def test_a_4xx_answer_is_not_tried_again(tmp_path, server):
    server.fault = "404"
    with pytest.raises(HTTPError, match="404"):
        download_url(server.url, str(tmp_path))
    assert len(server.requests) == 1


def test_a_wrong_checksum_is_not_tried_again(tmp_path, server):
    with pytest.raises(ChecksumError):
        download_url(server.url, str(tmp_path), sha256="0" * 64)
    assert len(server.requests) == 1


def test_a_complete_download_is_fetched_once(tmp_path, server):
    path = resolve(server.url, cache_dir=str(tmp_path))
    assert resolve(server.url, cache_dir=str(tmp_path)) == path
    assert os.path.basename(path) == "m.onnx"
    assert _files(tmp_path) == ["m.onnx"]
    assert len(server.requests) == 1


def test_an_empty_cached_file_is_downloaded_again(tmp_path, server):
    path = download_url(server.url, str(tmp_path))
    open(path, "wb").close()  # what a cut connection left when the response went straight to the path
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


def test_a_file_with_another_checksum_is_refused_and_not_cached(tmp_path, server):
    with pytest.raises(ChecksumError, match="expected " + "0" * 64):
        download_url(server.url, str(tmp_path), sha256="0" * 64)
    assert _files(tmp_path) == []
    download_url(server.url, str(tmp_path), sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert _files(tmp_path) == ["m.onnx"]


def test_a_cached_file_does_not_satisfy_another_checksum(tmp_path, server):
    download_url(server.url, str(tmp_path))
    download_url(server.url, str(tmp_path), sha256=hashlib.sha256(PAYLOAD).hexdigest())
    with pytest.raises(ChecksumError):
        download_url(server.url, str(tmp_path), sha256="0" * 64)


MODEL_URL = "https://example.invalid/m.onnx"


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
    metric = _UrlMetric(ModelEntry(alias="m", url=MODEL_URL, sha256="ab" * 32))
    with pytest.raises(Stop):
        _ = metric.session
    assert calls == [(MODEL_URL, "ab" * 32)]
    assert metric.model_info == {"url": MODEL_URL, "sha256": "ab" * 32}
