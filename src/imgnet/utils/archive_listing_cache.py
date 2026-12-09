"""Persist remote archive member lists between indexer runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
import s3fs
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from imgnet.utils.tar_headers import TarMemberSpan

_TIMEOUT = (10, 30)
_ETAG_PREFIX = "etag:"
_VERSION_PREFIX = "version:"
_REVISION_PREFIX = "revision:"


def listing_cache_enabled() -> bool:
    raw = os.environ.get("IMGNET_ARCHIVE_LISTING_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "")


def listing_cache_dir() -> Path | None:
    if not listing_cache_enabled():
        return None
    override = os.environ.get("IMGNET_ARCHIVE_LISTING_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(cache_home) if cache_home else Path.home() / ".cache"
    return base / "imgnet" / "archive-listings"


@dataclass(frozen=True)
class CachedArchiveListing:
    url: str
    version: str
    members: list[str]
    tar_spans: list[TarMemberSpan] | None = None


def _http_listing_version(url: str) -> str | None:
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.5)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    try:
        response = session.head(url, allow_redirects=True, timeout=_TIMEOUT)
        response.raise_for_status()
        etag = response.headers.get("ETag", "").strip().strip('"')
        if etag:
            return f"{_ETAG_PREFIX}{etag}"
    except requests.RequestException:
        return None
    finally:
        session.close()
    return None


def _s3_listing_version(url: str) -> str | None:
    try:
        fs = s3fs.S3FileSystem(anon=True)
        info = fs.info(url)
    except OSError:
        return None
    version_id = info.get("VersionId")
    if version_id:
        return f"{_VERSION_PREFIX}{version_id}"
    etag = str(info.get("ETag", "")).strip().strip('"')
    if etag:
        return f"{_ETAG_PREFIX}{etag}"
    return None


def _file_listing_version(url: str) -> str | None:
    try:
        path = Path(url.removeprefix("file://"))
        stat = path.stat()
    except OSError:
        return None
    return f"file:{stat.st_mtime_ns}:{stat.st_size}"


def resolve_listing_version(
    url: str, listing_revision: str | None
) -> str | None:
    if listing_revision:
        return f"{_REVISION_PREFIX}{listing_revision}"
    if url.startswith(("http://", "https://")):
        return _http_listing_version(url)
    if url.startswith("s3://"):
        return _s3_listing_version(url)
    if url.startswith("file://"):
        return _file_listing_version(url)
    return None


def _cache_path(cache_dir: Path, url: str, version: str) -> Path:
    digest = hashlib.sha256(f"{url}\0{version}".encode()).hexdigest()
    return cache_dir / f"{digest}.json"


def _decode_tar_spans(raw_spans: object) -> list[TarMemberSpan] | None:
    if not isinstance(raw_spans, list):
        return None
    spans: list[TarMemberSpan] = []
    for item in raw_spans:
        if not isinstance(item, dict):
            return None
        spans.append(
            TarMemberSpan(
                name=str(item["name"]),
                data_offset=int(item["data_offset"]),
                size=int(item["size"]),
                is_file=bool(item["is_file"]),
            )
        )
    return spans


def load_cached_listing(
    url: str,
    version: str,
    *,
    cache_dir: Path | None = None,
) -> CachedArchiveListing | None:
    root = cache_dir if cache_dir is not None else listing_cache_dir()
    if root is None:
        return None

    path = _cache_path(root, url, version)
    if not path.is_file():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None

    members = payload.get("members")
    raw_spans = payload.get("tar_spans")
    spans = None if raw_spans is None else _decode_tar_spans(raw_spans)
    members_ok = isinstance(members, list) and all(
        isinstance(item, str) for item in members
    )
    spans_ok = spans is not None or raw_spans is None
    if (
        payload.get("url") != url
        or payload.get("version") != version
        or not members_ok
        or not spans_ok
    ):
        return None

    return CachedArchiveListing(
        url=url,
        version=version,
        members=members,
        tar_spans=spans,
    )


def store_cached_listing(
    listing: CachedArchiveListing,
    *,
    cache_dir: Path | None = None,
) -> None:
    root = cache_dir if cache_dir is not None else listing_cache_dir()
    if root is None:
        return

    root.mkdir(parents=True, exist_ok=True)
    path = _cache_path(root, listing.url, listing.version)
    payload: dict[str, object] = {
        "url": listing.url,
        "version": listing.version,
        "members": listing.members,
    }
    if listing.tar_spans is not None:
        payload["tar_spans"] = [asdict(span) for span in listing.tar_spans]

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=root,
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        tmp_path = Path(handle.name)
    tmp_path.replace(path)
