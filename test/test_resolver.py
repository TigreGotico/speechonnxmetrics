"""URL downloads: a failed transfer leaves nothing that a later call reads as a model."""
from __future__ import annotations

import errno
import hashlib
import os
import socket
import ssl
import threading
from http.client import IncompleteRead, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from speechonnxmetrics import resolver
from speechonnxmetrics.base import ModelEntry, OnnxMetric
from speechonnxmetrics.resolver import ChecksumError, download_url, resolve

PAYLOAD = bytes(range(256)) * 5000


class _Handler(BaseHTTPRequestHandler):
    def handle(self):
        if self.server.fault == "handshake":  # the connection closes after the TLS ClientHello
            self.server.requests.append(self.connection.recv(65536))
            return
        super().handle()

    def do_GET(self):
        self.server.requests.append(self.path)
        fault = self.server.fault if len(self.server.requests) <= self.server.failures else None
        if fault == "drop":  # the connection closes with no answer
            return
        if fault in ("404", "500", "503"):
            self.send_error(int(fault))
            return
        self.send_response(200)
        if fault == "empty":  # the body ends where the connection closes
            self.end_headers()
            return
        if fault == "chunk":  # the connection closes inside a chunk
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"1000\r\n" + PAYLOAD[:100])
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
def pauses(monkeypatch):
    """The pauses that a download asks for. The tests do not wait for them."""
    seconds = []
    monkeypatch.setattr(resolver, "time", SimpleNamespace(sleep=seconds.append))
    return seconds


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
    ("500", HTTPError), ("503", HTTPError), ("drop", RemoteDisconnected), ("short", ConnectionError),
    ("chunk", IncompleteRead), ("reset", ConnectionResetError), ("stall", TimeoutError),
]


@pytest.mark.parametrize("fault", [fault for fault, _ in TRANSIENT])
def test_a_download_that_fails_once_is_tried_again(tmp_path, monkeypatch, server, pauses, fault):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault, server.failures = fault, 1
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD
    assert len(server.requests) == 2
    assert pauses == [1]
    assert _files(tmp_path) == ["m.onnx"]


@pytest.mark.parametrize("fault, error", TRANSIENT)
def test_a_download_that_always_fails_gives_its_error_after_three_tries(
    tmp_path, monkeypatch, server, pauses, fault, error
):
    monkeypatch.setattr(resolver, "TIMEOUT", 1)
    server.fault = fault
    with pytest.raises(error):
        download_url(server.url, str(tmp_path))
    assert len(server.requests) == 3
    assert pauses == [1, 3]
    assert _files(tmp_path) == []


def test_a_connection_that_closes_in_the_tls_handshake_is_tried_again(tmp_path, server, pauses):
    server.fault = "handshake"
    with pytest.raises(URLError) as caught:
        download_url(server.url.replace("http:", "https:"), str(tmp_path))
    assert isinstance(caught.value.reason, ssl.SSLEOFError)
    assert len(server.requests) == 3
    assert pauses == [1, 3]


def _fail_first_connection(monkeypatch, error):
    connect, calls = socket.create_connection, []

    def create_connection(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise error
        return connect(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    return calls


@pytest.mark.parametrize("error", [
    OSError(errno.ENETUNREACH, "Network is unreachable"),
    OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address"),
    OSError("Tunnel connection failed: 503 Service Unavailable"),
], ids=["no route", "IPv6 disabled", "proxy"])
def test_a_connection_that_fails_starts_the_next_try(tmp_path, monkeypatch, server, pauses, error):
    # the first two are what create_connection raises for a host whose last address is IPv6,
    # also when the IPv4 address before it timed out
    calls = _fail_first_connection(monkeypatch, error)
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD
    assert len(calls) == 2
    assert pauses == [1]


@pytest.mark.parametrize("error", [
    ssl.SSLCertVerificationError(1, "certificate verify failed"),
    socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
], ids=["certificate", "name"])
def test_a_bad_certificate_or_an_unknown_host_is_not_tried_again(tmp_path, monkeypatch, server, pauses, error):
    calls = _fail_first_connection(monkeypatch, error)
    with pytest.raises(URLError) as caught:
        download_url(server.url, str(tmp_path))
    assert caught.value.reason is error
    assert len(calls) == 1
    assert pauses == []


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


REV = "0" * 40


def _linked_repo(tmp_path):
    """A cache whose folder for ``org/model`` is a symlink to another place."""
    real = tmp_path / "disk2" / "models--org--model"
    (real / "blobs").mkdir(parents=True)
    (real / "snapshots" / REV).mkdir(parents=True)
    (tmp_path / "hf" / "blobs" / "ab").mkdir(parents=True)
    repo = tmp_path / "hf" / "models--org--model"
    repo.symlink_to(real)
    return repo


def _link_to_the_shared_store(repo):
    """The layout of huggingface_hub: the blob entry is a link, relative to the lexical paths."""
    store = repo.parent / "blobs" / "ab" / "abcd"
    store.write_bytes(b"weights")
    os.symlink(os.path.relpath(store, repo / "blobs"), repo / "blobs" / "etag")
    pointer = repo / "snapshots" / REV / "m.onnx"
    os.symlink("../../blobs/etag", pointer)
    return str(pointer)


def test_a_download_into_a_linked_repo_folder_can_be_read(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda **kwargs: _link_to_the_shared_store(repo))
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


def test_a_linked_repo_folder_with_a_broken_blob_loads_offline(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    assert not os.path.exists(repo / "snapshots" / REV / "m.onnx")  # the defect
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


def test_a_link_that_another_process_replaces_loads(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    blob, readlink = str(repo / "blobs" / "etag"), os.readlink

    def replaced_first(path):
        if path == blob and os.path.islink(path):
            os.remove(path)
            (repo / "blobs" / "etag").write_bytes(b"weights")
        return readlink(path)  # the link is a file now: OSError

    monkeypatch.setattr(os, "readlink", replaced_first)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


@pytest.fixture
def read_only():
    """Take the write permission from folders for one test."""
    folders = []

    def take(*paths):
        for path in paths:
            folders.append(path)
            os.chmod(path, 0o500)

    yield take
    for path in folders:
        os.chmod(path, 0o700)


def test_a_read_only_repo_loads_its_good_file_beside_a_broken_one(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    (repo / "blobs" / "good").write_bytes(b"other")
    os.symlink("../../blobs/good", repo / "snapshots" / REV / "good.onnx")
    read_only(repo / "blobs", repo / "snapshots" / REV)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "good.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"other"
    assert os.path.islink(repo / "blobs" / "etag")


def test_a_broken_link_that_cannot_be_repaired_offline_raises_the_hub_error(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    read_only(repo / "blobs")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(LocalEntryNotFoundError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))


def test_a_repair_that_fails_after_the_download_raises(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)

    def download(**kwargs):
        pointer = _link_to_the_shared_store(repo)
        read_only(repo / "blobs")
        return pointer

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(PermissionError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))


def test_a_link_to_a_file_outside_the_shared_store_is_left(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    secret = tmp_path / "hf" / "secret"
    secret.write_bytes(b"secret")
    os.symlink(os.path.relpath(secret, repo / "blobs"), repo / "blobs" / "etag")
    os.symlink("../../blobs/etag", repo / "snapshots" / REV / "m.onnx")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(LocalEntryNotFoundError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))
    assert os.path.islink(repo / "blobs" / "etag")


def test_a_branch_name_finds_the_file_that_needs_the_repair(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(REV)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", None, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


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
