"""Resumable, checksum-verified downloads."""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from terrascope.data.catalog import CATALOG, RemoteFile
from terrascope.utils.paths import raw_dir

_CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """A file could not be fetched or failed its checksum."""


def md5sum(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch(remote: RemoteFile, folder: Path, retries: int = 8) -> Path:
    """Download one file, resuming a partial copy, then verify its checksum."""
    folder.mkdir(parents=True, exist_ok=True)
    target, partial = folder / remote.name, folder / f"{remote.name}.part"
    if target.exists():
        return target
    for attempt in range(retries):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "terrascope/0.1"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            request = urllib.request.Request(remote.url, headers=headers)  # noqa: S310
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                mode = "ab" if start and response.status == 206 else "wb"
                expected = int(response.headers.get("Content-Length") or 0)
                received = 0
                with partial.open(mode) as out:
                    while block := response.read(_CHUNK):
                        out.write(block)
                        received += len(block)
            if expected and received < expected:
                raise OSError(f"connection closed after {received} of {expected} bytes")
            break
        except urllib.error.HTTPError as err:
            if err.code == 416 and start:  # already complete
                break
            if err.code not in (429, 500, 502, 503, 504):
                raise DownloadError(f"{remote.name}: HTTP {err.code} from {remote.url}") from err
            last = err
        except OSError as err:
            if "403" in str(err):
                raise DownloadError(f"{remote.name}: blocked by the network ({err})") from err
            last = err
        time.sleep(min(60, 2**attempt))
    else:
        raise DownloadError(f"{remote.name}: gave up after {retries} attempts ({last})")
    if remote.md5 and (found := md5sum(partial)) != remote.md5:
        raise DownloadError(f"{remote.name}: MD5 {found}, expected {remote.md5}")
    partial.rename(target)
    return target


def safe_extract(archive: Path, folder: Path) -> None:
    """Extract a zip, refusing members that would land outside the folder."""
    root = folder.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise DownloadError(f"{archive.name}: unsafe path {member!r}")
        bundle.extractall(root)


def download(key: str, extract: bool = True) -> Path:
    dataset = CATALOG[key]
    folder = raw_dir() / key
    if not dataset.files:
        raise DownloadError(f"{dataset.title} has no direct download. {dataset.manual}")
    for remote in dataset.files:
        archive = fetch(remote, folder)
        marker = folder / f".{remote.name}.extracted"
        if extract and archive.suffix == ".zip" and not marker.exists():
            safe_extract(archive, folder)
            marker.touch()
    return folder
