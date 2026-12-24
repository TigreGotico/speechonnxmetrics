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
import os
import shutil
import tempfile
from typing import Optional


#: seconds without data after which a URL download fails
TIMEOUT = 60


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


def download_url(url: str, cache_dir: Optional[str] = None, sha256: Optional[str] = None) -> str:
    """Download an ONNX file from a URL into the cache (skipped if a non-empty copy is there).

    When ``sha256`` is given, a file with another digest raises :class:`ChecksumError`
    and does not enter the cache."""
    # another pin for the same URL gets its own folder; without a pin the key is the URL alone
    digest = hashlib.sha1(f"{url}{sha256 or ''}".encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(get_cache_dir(cache_dir), "url", digest)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(url.split("?")[0]) or "model.onnx")
    if not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        import urllib.request

        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            partial = os.path.join(tmp, "partial")
            with urllib.request.urlopen(url, timeout=TIMEOUT) as resp, open(partial, "wb") as f:
                shutil.copyfileobj(resp, f)
                # http.client reports no error when the server closes the connection too early
                expected = resp.headers.get("Content-Length")
                if expected is not None and f.tell() != int(expected):
                    raise ConnectionError(f"{url} sent {f.tell()} of {expected} bytes")
                if f.tell() == 0:
                    raise ConnectionError(f"{url} sent an empty body")
            if sha256 is not None and (found := _sha256(partial)) != sha256:
                raise ChecksumError(f"{url} has SHA-256 {found}, expected {sha256}")
            os.replace(partial, dest)
    return dest


def _repair_blob_links(repo_folder: str) -> None:
    """Put a copy of the shared blob in place of each blob link that does not resolve.

    huggingface_hub links ``blobs/<etag>`` to ``<cache>/blobs`` by a path relative to the
    repo folder as named. When that folder is a symlink, the system follows the link from
    the target of the folder, where the file is not.
    """
    blobs = os.path.join(repo_folder, "blobs")
    if not os.path.isdir(blobs):
        return
    with os.scandir(blobs) as entries:
        broken = [e.path for e in entries if e.is_symlink() and not os.path.exists(e.path)]
    for link in broken:
        source = os.path.normpath(os.path.join(blobs, os.readlink(link)))
        if os.path.isfile(source):
            with tempfile.TemporaryDirectory(dir=blobs) as tmp:
                copy = os.path.join(tmp, "blob")
                shutil.copyfile(source, copy)
                os.replace(copy, link)


def hf_download(
    repo: str,
    filename: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """Download ``filename`` from a HuggingFace repo, cached and pinned by revision."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.file_download import repo_folder_name

    hf_cache = os.path.join(get_cache_dir(cache_dir), "hf")
    folder = os.path.join(hf_cache, repo_folder_name(repo_id=repo, repo_type="model"))
    _repair_blob_links(folder)  # offline, the hub does not return a file behind a broken link
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, cache_dir=hf_cache)
    _repair_blob_links(folder)
    return path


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
