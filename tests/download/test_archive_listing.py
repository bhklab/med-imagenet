"""A failed archive listing is an error, not a missing member list."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from imgnet.download.downloaders import (
    GitHubDownloader,
    HuggingFaceDownloader,
    S3Downloader,
)
from imgnet.utils.archive import ArchiveListingError, RemoteArchive


def _broken_list(self: RemoteArchive) -> list[str]:
    raise ConnectionError("connection dropped")


def test_remote_archive_names_the_archive_and_the_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RemoteArchive, "_list_members", _broken_list)
    archive = RemoteArchive(
        "https://example.test/scans/liver.tar",
        ".tar",
        name="scans/liver.tar",
    )

    with pytest.raises(ArchiveListingError, match="scans/liver.tar") as raised:
        _ = archive.members

    assert "connection dropped" in str(raised.value)
    assert "https://example.test/scans/liver.tar" in str(raised.value)
    assert isinstance(raised.value.cause, ConnectionError)
    assert raised.value.__cause__ is raised.value.cause


def test_huggingface_listing_failure_is_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeHfApi:
        def dataset_info(
            self, repo_id: str, revision: str | None = None
        ) -> SimpleNamespace:
            sibling = SimpleNamespace(rfilename="abdomen/images.tar.gz")
            return SimpleNamespace(siblings=[sibling], used_storage=1)

    monkeypatch.setattr("huggingface_hub.HfApi", FakeHfApi)
    monkeypatch.setattr(
        "imgnet.download.downloaders.hf_hub_url",
        lambda **kwargs: "https://example.test/images.tar.gz",
    )
    monkeypatch.setattr(RemoteArchive, "_list_members", _broken_list)

    with pytest.raises(ArchiveListingError, match="abdomen/images.tar.gz"):
        _ = HuggingFaceDownloader("org/data").members


def test_github_listing_failure_is_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloader = GitHubDownloader("org/data")
    monkeypatch.setattr(
        downloader, "_repository_files", lambda: ["packs/scans.tar"]
    )
    monkeypatch.setattr(
        GitHubDownloader,
        "_get_raw_url",
        lambda self, file_path: f"https://example.test/{file_path}",
    )
    monkeypatch.setattr(RemoteArchive, "_list_members", _broken_list)

    with pytest.raises(ArchiveListingError, match="packs/scans.tar"):
        _ = downloader.members


def test_s3_listing_failure_names_the_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeS3:
        def __init__(self, anon: bool = True) -> None:
            return None

        def find(self, bucket: str) -> list[str]:
            return [f"{bucket}/Task03/liver.tar"]

    monkeypatch.setattr("imgnet.download.downloaders.s3fs.S3FileSystem", FakeS3)
    monkeypatch.setattr(RemoteArchive, "_list_members", _broken_list)

    with pytest.raises(ArchiveListingError, match="Task03/liver.tar"):
        _ = S3Downloader("bucket").members
