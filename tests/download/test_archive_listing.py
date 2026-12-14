"""A failed archive listing names the archive; downloaders skip it with a warning."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from imgnet.download.downloaders import (
    GitHubDownloader,
    HuggingFaceDownloader,
    S3Downloader,
)
from imgnet.utils.remote import ArchiveListingError, RemoteArchive


def _broken_list(self: RemoteArchive) -> list[str]:
    raise ConnectionError("connection dropped")


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(
        "imgnet.utils.remote.archive.logger.warning",
        lambda msg, *args, **kwargs: seen.append(str(msg)),
    )
    return seen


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


def test_huggingface_skips_an_archive_it_cannot_list(
    monkeypatch: pytest.MonkeyPatch, warnings: list[str]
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

    members = HuggingFaceDownloader("org/data").members

    assert members == ["abdomen/images.tar.gz"]
    assert any("abdomen/images.tar.gz" in w for w in warnings)


def test_github_skips_an_archive_it_cannot_list(
    monkeypatch: pytest.MonkeyPatch, warnings: list[str]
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

    assert downloader.members == ["packs/scans.tar"]
    assert any("packs/scans.tar" in w for w in warnings)


def test_s3_skips_an_object_it_cannot_list(
    monkeypatch: pytest.MonkeyPatch, warnings: list[str]
) -> None:
    class FakeS3:
        def __init__(self, anon: bool = True) -> None:
            return None

        def find(self, bucket: str) -> list[str]:
            return [f"{bucket}/Task03/liver.tar"]

    monkeypatch.setattr(
        "imgnet.download.downloaders.s3fs.S3FileSystem", FakeS3
    )
    monkeypatch.setattr(RemoteArchive, "_list_members", _broken_list)

    assert S3Downloader("bucket").members == ["Task03/liver.tar"]
    assert any("Task03/liver.tar" in w for w in warnings)


@pytest.mark.parametrize(
    ("revision", "cached_as"),
    [("main", None), ("a" * 40, "a" * 40), (None, None)],
)
def test_huggingface_keys_the_listing_cache_by_commit_only(
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
    cached_as: str | None,
) -> None:
    class FakeHfApi:
        def dataset_info(
            self, repo_id: str, revision: str | None = None
        ) -> SimpleNamespace:
            sibling = SimpleNamespace(rfilename="images.zip")
            return SimpleNamespace(siblings=[sibling], used_storage=1)

    seen: list[str | None] = []

    def fake_list(jobs: list) -> list[list[str]]:
        seen.extend(job.listing_revision for job in jobs)
        return [[] for _ in jobs]

    monkeypatch.setattr("huggingface_hub.HfApi", FakeHfApi)
    monkeypatch.setattr(
        "imgnet.download.downloaders.hf_hub_url",
        lambda **kwargs: "https://example.test/images.zip",
    )
    monkeypatch.setattr("imgnet.download.downloaders.list_archives", fake_list)

    _ = HuggingFaceDownloader("org/data", revision=revision).members

    assert seen == [cached_as]
