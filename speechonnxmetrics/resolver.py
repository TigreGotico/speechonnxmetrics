"""Resolve a model reference to a local ``.onnx`` file path.

Resolution rules used by the metric adapters:

1. an explicit local ``.onnx`` path (used as-is);
2. an ``http(s)://`` URL (downloaded once, checked against its SHA-256 and cached);
3. a ``(hf_repo, filename)`` pair -> HuggingFace download pinned by revision.

Downloads are cached under ``$XDG_DATA_HOME/speechonnxmetrics``
(``~/.local/share/speechonnxmetrics``).
"""
from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import time
import urllib.error
from typing import Optional


#: seconds without data after which a try of a URL download fails
TIMEOUT = 60
#: seconds of pause before each further try of a download that failed in transit
RETRY_PAUSES = (1, 3)


def xdg_data_home() -> str:
    return os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )


def get_cache_dir(cache_dir: Optional[str] = None) -> str:
    path = cache_dir or os.path.join(xdg_data_home(), "speechonnxmetrics")
    os.makedirs(path, exist_ok=True)
    return path


def is_onnx_path(name: str) -> bool:
    return name.lower().endswith(".onnx")


def is_url(name: str) -> bool:
    return name.startswith("http://") or name.startswith("https://")


class ChecksumError(ValueError):
    """Raised when a downloaded model is not the file that its SHA-256 pins."""


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _failed_in_transit(error: Exception) -> bool:
    """A timeout, a dropped connection or a 5xx answer: another try can succeed."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    return isinstance(error, (TimeoutError, ConnectionError, ssl.SSLEOFError, http.client.IncompleteRead))


def _fetch(url: str, path: str) -> None:
    """One try to write the body of ``url`` to ``path``."""
    import shutil
    import urllib.request

    with urllib.request.urlopen(url, timeout=TIMEOUT) as resp, open(path, "wb") as f:
        shutil.copyfileobj(resp, f)
        # http.client reports no error when the server closes the connection too early
        expected = resp.headers.get("Content-Length")
        if expected is not None and f.tell() != int(expected):
            raise ConnectionError(f"{url} sent {f.tell()} of {expected} bytes")
        if f.tell() == 0:
            raise ConnectionError(f"{url} sent an empty body")


def download_url(url: str, cache_dir: Optional[str] = None, sha256: Optional[str] = None) -> str:
    """Download an ONNX file from a URL into the cache (skipped if a non-empty copy is there).

    A try that ends in a timeout, a dropped connection or a 5xx answer is repeated after
    each pause of :data:`RETRY_PAUSES`. When ``sha256`` is given, a file with another digest
    raises :class:`ChecksumError` and does not enter the cache."""
    # another pin for the same URL gets its own folder; without a pin the key is the URL alone
    digest = hashlib.sha1(f"{url}{sha256 or ''}".encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(get_cache_dir(cache_dir), "url", digest)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(url.split("?")[0]) or "model.onnx")
    if not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        import tempfile

        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            partial = os.path.join(tmp, "partial")
            for pause in (*RETRY_PAUSES, None):
                try:
                    _fetch(url, partial)
                    break
                except (OSError, http.client.HTTPException) as error:
                    if pause is None or not _failed_in_transit(error):
                        raise
                    time.sleep(pause)
            if sha256 is not None and (found := _sha256(partial)) != sha256:
                raise ChecksumError(f"{url} has SHA-256 {found}, expected {sha256}")
            os.replace(partial, dest)
    return dest


def hf_download(
    repo: str,
    filename: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """Download ``filename`` from a HuggingFace repo, cached and pinned by revision."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo,
        filename=filename,
        revision=revision,
        cache_dir=os.path.join(get_cache_dir(cache_dir), "hf"),
    )


def resolve(
    ref: str,
    *,
    hf_repo: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    sha256: Optional[str] = None,
) -> str:
    """Resolve ``ref`` (a local path, a URL, or a filename within ``hf_repo``).

    When ``ref`` is a plain filename and ``hf_repo`` is given, the file is fetched
    from HuggingFace. A local ``.onnx`` path or an ``http(s)://`` URL is used directly.
    ``sha256`` pins the content of a URL.
    """
    if is_url(ref):
        return download_url(ref, cache_dir, sha256)
    if is_onnx_path(ref) and os.path.isfile(ref):
        return ref
    if hf_repo:
        return hf_download(hf_repo, ref, revision, cache_dir)
    if os.path.isfile(ref):
        return ref
    raise FileNotFoundError(
        f"cannot resolve model reference {ref!r} (no local file, URL, or hf_repo)"
    )
