"""Pinning the index revision must not destroy a local copy.

An unknown ``--revision`` is rejected before the existing folder is
deleted. A Python ``revision=`` that does not match the folder raises
instead of downloading over it.
"""

import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner
from huggingface_hub import HfApi
from huggingface_hub.errors import (
    HfHubHTTPError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from imgnet.cli.__main__ import cli
from imgnet.collections.revision import (
    REVISION_FILENAME,
    read_index_revision,
    resolve_revision,
)
from imgnet.collections.store import IndexedDatasets
from imgnet.download.downloaders import HuggingFaceDownloader
from imgnet.utils.archive import RemoteArchive

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_4D_LUNG = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "index"
    / "indexed_datasets"
    / "4D-Lung"
)
SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
_SENTINEL = object()


def _http_404() -> httpx.Response:
    return httpx.Response(
        status_code=404,
        request=httpx.Request("GET", "https://huggingface.co"),
    )


def _patch_revision_lookup(
    monkeypatch: pytest.MonkeyPatch,
    sha_for: dict[str | None, str] | None = None,
) -> None:
    """Resolve every revision to ``SHA_A`` except the keys in ``sha_for``.

    ``revision="nope"`` raises, which is how a typo reaches the caller.
    """
    chosen = dict(sha_for or {})

    def dataset_info(
        self: object,
        repo_id: str,
        *,
        revision: str | None = None,
        **kwargs: object,
    ) -> object:
        if revision == "nope":
            raise RevisionNotFoundError("nope", response=_http_404())
        sha = chosen.get(revision, SHA_A)
        return SimpleNamespace(sha=sha, siblings=[], used_storage=0)

    def commits(*args: object, **kwargs: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(title="test commit")]

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)
    monkeypatch.setattr(
        "imgnet.collections.revision.list_repo_commits", commits
    )


def _patch_download(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[str | None],
    *,
    error: BaseException | None = None,
) -> None:
    """Replace the network download with a copy of the 4D-Lung fixture."""

    def fake_download(
        self: HuggingFaceDownloader,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        calls.append(self.revision)
        if error is not None:
            raise error

        destination = Path(output_path) / "indexed_datasets" / "4D-Lung"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(FIXTURE_4D_LUNG, destination)

    monkeypatch.setattr(HuggingFaceDownloader, "download", fake_download)


def _write_record(path: Path, sha: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": "bhklab2026/med-image-index",
        "requested_revision": sha,
        "commit_sha": sha,
        "commit_title": "test commit",
        "downloaded_at": "2026-11-30T15:00:00Z",
    }
    (path / REVISION_FILENAME).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    (path / "keep.txt").write_text("safe", encoding="utf-8")


def test_download_records_the_resolved_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls)

    store = IndexedDatasets(path=path, revision="v-test")

    assert calls == [SHA_A]
    record = json.loads((path / REVISION_FILENAME).read_text(encoding="utf-8"))
    assert record["commit_sha"] == SHA_A
    assert record["requested_revision"] == "v-test"
    assert record["commit_title"] == "test commit"
    assert store.revision is not None
    assert store.revision.commit_sha == SHA_A


def test_failed_download_does_not_record_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls, error=RuntimeError("download failed"))

    with pytest.raises(RuntimeError, match="download failed"):
        IndexedDatasets(path=path, revision="v-test")

    assert not (path / REVISION_FILENAME).exists()


def test_unknown_revision_leaves_the_existing_index_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    _write_record(path, SHA_A)
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls)

    with pytest.raises(ValueError, match="nope"):
        IndexedDatasets(path=path, force_download=True, revision="nope")

    assert calls == []
    assert (path / "keep.txt").read_text(encoding="utf-8") == "safe"
    assert (path / REVISION_FILENAME).is_file()


def test_matching_revision_does_not_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    _write_record(path, SHA_A)
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls)

    store = IndexedDatasets(path=path, revision="v-test")

    assert calls == []
    assert store.revision is not None
    assert store.revision.commit_sha == SHA_A


def test_different_revision_raises_and_does_not_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    _write_record(path, SHA_A)
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch, sha_for={"other": SHA_B})
    _patch_download(monkeypatch, calls)

    with pytest.raises(ValueError, match="imgnet update-index --revision"):
        IndexedDatasets(path=path, revision="other")

    assert calls == []
    assert (path / "keep.txt").read_text(encoding="utf-8") == "safe"


def test_requested_revision_on_an_unrecorded_index_does_not_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    path.mkdir()
    (path / "keep.txt").write_text("safe", encoding="utf-8")
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch, sha_for={"other": SHA_B})
    _patch_download(monkeypatch, calls)

    with pytest.raises(ValueError, match="an unknown revision"):
        IndexedDatasets(path=path, revision="other")

    assert calls == []
    assert (path / "keep.txt").read_text(encoding="utf-8") == "safe"


def test_existing_index_without_a_request_does_not_use_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    path.mkdir()

    def dataset_info(
        self: object, repo_id: str, **kwargs: object
    ) -> object:
        raise AssertionError("dataset_info should not be called")

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)
    calls: list[str | None] = []
    _patch_download(monkeypatch, calls)

    store = IndexedDatasets(path=path)

    assert store.revision is None
    assert calls == []


def test_corrupt_revision_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "indexed_datasets"
    path.mkdir()
    (path / REVISION_FILENAME).write_text("{not json", encoding="utf-8")

    assert read_index_revision(path) is None


def test_downloader_without_revision_asks_for_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def dataset_info(
        self: object,
        repo_id: str,
        *,
        revision: object = _SENTINEL,
        **kwargs: object,
    ) -> object:
        seen["revision"] = revision
        seen["repo_id"] = repo_id
        return SimpleNamespace(used_storage=0, siblings=[])

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)
    downloader = HuggingFaceDownloader("x")

    assert downloader.revision is None
    assert downloader.size == 0.0
    assert seen == {"revision": None, "repo_id": "x"}


def test_revision_is_passed_to_every_huggingface_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def dataset_info(
        self: object,
        repo_id: str,
        *,
        revision: object = _SENTINEL,
        **kwargs: object,
    ) -> object:
        seen["info"] = revision
        sibling = SimpleNamespace(rfilename="bundle.zip")
        return SimpleNamespace(siblings=[sibling], used_storage=10)

    def snapshot_download(**kwargs: object) -> str:
        seen["snapshot"] = kwargs.get("revision", _SENTINEL)
        return str(tmp_path)

    def hf_hub_url(**kwargs: object) -> str:
        seen["url"] = kwargs.get("revision", _SENTINEL)
        return "memory://bundle.zip"

    def fake_init(self: object, *args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)
    monkeypatch.setattr(
        "imgnet.download.downloaders.snapshot_download", snapshot_download
    )
    monkeypatch.setattr("imgnet.download.downloaders.hf_hub_url", hf_hub_url)
    monkeypatch.setattr(RemoteArchive, "__init__", fake_init)
    monkeypatch.setattr(
        RemoteArchive, "members", property(lambda self: ["inner.txt"])
    )

    downloader = HuggingFaceDownloader("repo/name", revision=SHA_C)
    downloader.download(tmp_path)
    listed = downloader.members

    assert seen["info"] == SHA_C
    assert seen["snapshot"] == SHA_C
    assert seen["url"] == SHA_C
    assert listed


def test_loading_an_index_logs_the_short_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / "indexed_datasets"
    _write_record(path, SHA_A)

    def dataset_info(
        self: object, repo_id: str, **kwargs: object
    ) -> object:
        raise AssertionError("dataset_info should not be called")

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)
    imgnet_logger = logging.getLogger("imgnet")
    previous_level = imgnet_logger.level
    imgnet_logger.setLevel(logging.INFO)
    imgnet_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO)

    try:
        IndexedDatasets(path=path)
    finally:
        imgnet_logger.removeHandler(caplog.handler)
        imgnet_logger.setLevel(previous_level)

    assert f"@ {SHA_A[:12]} (" in caplog.text


def test_cli_update_index_revision_prints_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls)

    result = CliRunner().invoke(
        cli,
        ["update-index", "--path", str(path), "--revision", "v-test"],
    )

    assert result.exit_code == 0, result.output
    assert SHA_A in result.output
    assert calls == [SHA_A]


def test_cli_unknown_revision_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    _write_record(path, SHA_A)
    calls: list[str | None] = []
    _patch_revision_lookup(monkeypatch)
    _patch_download(monkeypatch, calls)

    result = CliRunner().invoke(
        cli,
        ["update-index", "--path", str(path), "--revision", "nope"],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error:" in result.output
    assert "nope" in result.output
    assert (path / "keep.txt").read_text(encoding="utf-8") == "safe"
    assert calls == []


def _patch_dataset_info_error(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    """Make ``dataset_info`` raise ``error`` and never touch the network."""

    def dataset_info(
        self: object,
        repo_id: str,
        *,
        revision: str | None = None,
        **kwargs: object,
    ) -> object:
        raise error

    monkeypatch.setattr(HfApi, "dataset_info", dataset_info)


def test_missing_revision_stays_an_unknown_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dataset_info_error(
        monkeypatch,
        RevisionNotFoundError("nope", response=_http_404()),
    )

    with pytest.raises(ValueError, match="Unknown index revision 'nope'"):
        resolve_revision("nope")


def test_missing_repository_names_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dataset_info_error(
        monkeypatch,
        RepositoryNotFoundError("missing", response=_http_404()),
    )

    with pytest.raises(ValueError, match="not found or not accessible"):
        resolve_revision("main")


def test_offline_mode_reports_that_hugging_face_was_not_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dataset_info_error(monkeypatch, OfflineModeIsEnabled("offline"))

    with pytest.raises(ValueError) as caught:
        resolve_revision("a2ef215e")

    message = str(caught.value)
    assert "Could not reach Hugging Face" in message
    assert "No files were changed" in message
    assert "Unknown index revision" not in message


def test_server_error_is_not_an_unknown_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = httpx.Response(
        status_code=503,
        request=httpx.Request("GET", "https://huggingface.co"),
    )
    _patch_dataset_info_error(
        monkeypatch, HfHubHTTPError("unavailable", response=response)
    )

    with pytest.raises(ValueError) as caught:
        resolve_revision("a2ef215e")

    message = str(caught.value)
    assert "Could not reach Hugging Face" in message
    assert "Unknown index revision" not in message


def test_connection_error_reports_that_hugging_face_was_not_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dataset_info_error(monkeypatch, ConnectionError("refused"))

    with pytest.raises(ValueError, match="Could not reach Hugging Face"):
        resolve_revision("a2ef215e")


def test_unreachable_latest_revision_does_not_print_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dataset_info_error(monkeypatch, ConnectionError("refused"))

    with pytest.raises(ValueError) as caught:
        resolve_revision(None)

    message = str(caught.value)
    assert "latest" in message
    assert "None" not in message


def test_cli_offline_resolution_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexed_datasets"
    path.mkdir()
    marker = path / "keep.txt"
    marker.write_text("safe", encoding="utf-8")
    _patch_dataset_info_error(monkeypatch, OfflineModeIsEnabled("offline"))

    result = CliRunner().invoke(
        cli,
        ["update-index", "--path", str(path), "--revision", SHA_A],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error: Could not reach Hugging Face" in result.output
    assert path.is_dir()
    assert marker.read_text(encoding="utf-8") == "safe"
