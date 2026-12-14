"""Per-archive listing cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from imgnet.utils.remote import RemoteArchive
from imgnet.utils.remote.cache import (
    CachedArchiveListing,
    load_cached_listing,
    store_cached_listing,
)
from imgnet.utils.remote.tar_headers import TarMemberSpan


def test_store_and_load_round_trip(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    listing = CachedArchiveListing(
        url="https://example.test/Task04.tar",
        version="revision:deadbeef",
        members=["Task04/imagesTr/a.nii.gz"],
        tar_spans=[
            TarMemberSpan(
                name="Task04/imagesTr/a.nii.gz",
                data_offset=512,
                size=4,
                is_file=True,
            )
        ],
    )
    store_cached_listing(listing, cache_dir=cache_dir)
    loaded = load_cached_listing(
        listing.url,
        listing.version,
        cache_dir=cache_dir,
    )
    assert loaded == listing


def test_cache_miss_when_version_changes(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    listing = CachedArchiveListing(
        url="https://example.test/a.tar",
        version="revision:one",
        members=["a.txt"],
    )
    store_cached_listing(listing, cache_dir=cache_dir)
    assert (
        load_cached_listing(
            listing.url,
            "revision:two",
            cache_dir=cache_dir,
        )
        is None
    )


def test_remote_archive_uses_cached_members(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("IMGNET_ARCHIVE_LISTING_CACHE_DIR", str(tmp_path))
    store_cached_listing(
        CachedArchiveListing(
            url="https://example.test/Task04.tar",
            version="revision:abc123",
            members=["Task04/imagesTr/a.nii.gz"],
            tar_spans=[
                TarMemberSpan(
                    name="Task04/imagesTr/a.nii.gz",
                    data_offset=512,
                    size=9,
                    is_file=True,
                )
            ],
        ),
        cache_dir=tmp_path,
    )

    def fail_stream(self: RemoteArchive) -> list[str]:
        raise AssertionError("listed from the network")

    monkeypatch.setattr(RemoteArchive, "_members_tar_stream", fail_stream)
    monkeypatch.setattr(RemoteArchive, "_members_zip", fail_stream)

    archive = RemoteArchive(
        "https://example.test/Task04.tar",
        ".tar",
        listing_revision="abc123",
    )
    assert archive.members == ["Task04/imagesTr/a.nii.gz"]
    assert archive._tar_member_spans[0].size == 9


def test_listing_cache_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("IMGNET_ARCHIVE_LISTING_CACHE", "0")
    monkeypatch.setenv("IMGNET_ARCHIVE_LISTING_CACHE_DIR", str(tmp_path))

    store_cached_listing(
        CachedArchiveListing(
            url="https://example.test/skip.tar",
            version="revision:x",
            members=["skip.txt"],
        )
    )
    assert (
        load_cached_listing("https://example.test/skip.tar", "revision:x")
        is None
    )


def test_a_failed_cache_write_does_not_fail_the_listing(
    tmp_path: Path,
) -> None:
    not_a_dir = tmp_path / "cache"
    not_a_dir.write_text("a file where the cache directory should be")

    store_cached_listing(
        CachedArchiveListing(
            url="https://x.test/a.zip", version="v", members=[]
        ),
        cache_dir=not_a_dir,
    )

    assert not_a_dir.is_file()
    assert list(tmp_path.iterdir()) == [not_a_dir]
