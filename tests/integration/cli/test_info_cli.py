"""imgnet info reads the local revision file and does not download."""

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner
from huggingface_hub import HfApi

from imgnet.cli.__main__ import cli

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_INDEX = REPO_ROOT / "tests" / "fixtures" / "index"
SHA_B = "b" * 40


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def mock_idc_data_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "imgnet.utils.environment.idc_data_version", lambda: "v99"
    )


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("info contacted the network")

    monkeypatch.setattr(
        "imgnet.download.downloaders.HuggingFaceDownloader.download", boom
    )
    monkeypatch.setattr(
        "imgnet.collections.store.HuggingFaceDownloader.download", boom
    )
    monkeypatch.setattr(HfApi, "dataset_info", boom)


def _write_revision(index_root: Path, sha: str) -> None:
    payload = {
        "repo_id": "bhklab2026/med-image-index",
        "requested_revision": sha,
        "commit_sha": sha,
        "commit_title": "fixture",
        "downloaded_at": "2026-11-30T15:00:00Z",
    }
    path = index_root / "indexed_datasets" / ".imgnet_index_revision.json"
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_missing_index_is_not_downloaded(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(tmp_path))
    _forbid_network(monkeypatch)

    result = runner.invoke(cli, ["info"])

    assert result.exit_code == 0, result.output
    assert "not downloaded" in result.output


def test_info_prints_the_recorded_commit(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "index"
    shutil.copytree(FIXTURE_INDEX, dest)
    _write_revision(dest, SHA_B)
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(dest))
    _forbid_network(monkeypatch)

    result = runner.invoke(cli, ["info"])

    assert result.exit_code == 0, result.output
    assert SHA_B in result.output


def test_info_json_has_the_version_keys(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(tmp_path))
    _forbid_network(monkeypatch)

    result = runner.invoke(cli, ["info", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    for key in (
        "imgnet",
        "med-imagetools",
        "idc-index",
        "idc_data_version",
        "index",
    ):
        assert key in payload
    assert payload["idc_data_version"] == "v99"
    assert payload["index"]["commit_sha"] is None


def test_present_index_without_a_record_is_unknown(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "snapshot"
    (root / "indexed_datasets").mkdir(parents=True)
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(root))
    _forbid_network(monkeypatch)

    result = runner.invoke(cli, ["info"])

    assert result.exit_code == 0, result.output
    assert "unknown" in result.output
    assert "not downloaded" not in result.output


def _assert_aligned(output: str) -> None:
    """Every line is a 20-column label followed by its value."""
    for line in output.splitlines():
        label, value = line[:20], line[20:]
        assert label.strip(), line
        assert ":" not in label, line
        assert value and not value.startswith(" "), line


@pytest.mark.parametrize(
    "case", ["unknown_commit", "not_downloaded", "idc_unavailable"]
)
def test_every_info_line_uses_the_label_column(
    case: str,
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network(monkeypatch)
    if case == "not_downloaded":
        monkeypatch.setenv("IMGNET_INDEX_DIR", str(tmp_path))
    else:
        dest = tmp_path / "index"
        shutil.copytree(FIXTURE_INDEX, dest)
        monkeypatch.setenv("IMGNET_INDEX_DIR", str(dest))
    if case == "idc_unavailable":
        monkeypatch.setattr(
            "imgnet.utils.environment.idc_data_version", lambda: None
        )

    result = runner.invoke(cli, ["info"])

    assert result.exit_code == 0, result.output
    _assert_aligned(result.output)
