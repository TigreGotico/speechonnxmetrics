"""URL downloads: a failed transfer leaves nothing that a later call reads as a model."""
from __future__ import annotations

import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from speechonnxmetrics import resolver
from speechonnxmetrics.resolver import download_url, resolve

PAYLOAD = bytes(range(256)) * 5000


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests.append(self.path)
        fault = self.server.fault
        self.send_response(200)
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


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.requests, httpd.fault, httpd.release = [], None, threading.Event()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/models/m.onnx?download=1"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.release.set()
    httpd.shutdown()
    httpd.server_close()


def _files(folder) -> list[str]:
    return [name for _, _, names in os.walk(folder) for name in names]


@pytest.mark.parametrize("fault", ["short", "reset", "stall"])
def test_a_failed_download_is_not_cached(tmp_path, monkeypatch, server, fault):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault = fault
    with pytest.raises(OSError):
        download_url(server.url, str(tmp_path))
    assert _files(tmp_path) == []

    server.fault = None
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


def test_a_complete_download_is_fetched_once(tmp_path, server):
    path = resolve(server.url, cache_dir=str(tmp_path))
    assert resolve(server.url, cache_dir=str(tmp_path)) == path
    assert os.path.basename(path) == "m.onnx"
    assert _files(tmp_path) == ["m.onnx"]
    assert len(server.requests) == 1
