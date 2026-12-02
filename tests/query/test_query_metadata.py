"""Query outputs record the index commit they were produced from.

The checked-in fixture is a trimmed index, so these tests copy it and
write a revision file only into the copy.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_INDEX = REPO_ROOT / "tests" / "fixtures" / "index"
SHA_B = "b" * 40
LUNG_ROWS = 6690


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def mock_idc_data_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep query metadata tests off the IDC client."""
    monkeypatch.setattr(
        "imgnet.utils.environment.idc_data_version", lambda: "v99"
    )


@pytest.fixture
def index_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    dest = tmp_path / "index"
    shutil.copytree(FIXTURE_INDEX, dest)
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(dest))
    return dest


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


def _invoke(runner: CliRunner, output: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(output), *args])


def test_sidecar_records_the_index_commit(
    runner: CliRunner, tmp_path: Path, index_copy: Path
) -> None:
    _write_revision(index_copy, SHA_B)
    output = tmp_path / "out"
    result = _invoke(
        runner, output, ["-c", "4D-Lung", "-m", "CT", "-m", "RTSTRUCT"]
    )

    assert result.exit_code == 0, result.output
    meta = json.loads(
        (output / "query_results.meta.json").read_text(encoding="utf-8")
    )
    assert meta["environment"]["index"]["commit_sha"] == SHA_B
    assert meta["environment"]["idc_data_version"] == "v99"
    assert meta["results"]["rows"] == LUNG_ROWS
    assert meta["results"]["by_collection"] == {
        "4D-Lung": {"CT": 5890, "RTSTRUCT": 800}
    }
    assert meta["results"]["complete"] is True
    assert meta["results"]["failed_collections"] == {}

    saved = json.loads(
        (output / "valid_query.json").read_text(encoding="utf-8")
    )
    assert saved["index"]["commit_sha"] == SHA_B


def test_sidecar_without_a_revision_file(
    runner: CliRunner, tmp_path: Path, index_copy: Path
) -> None:
    output = tmp_path / "out"
    result = _invoke(runner, output, ["-c", "4D-Lung", "-m", "CT"])

    assert result.exit_code == 0, result.output
    meta = json.loads(
        (output / "query_results.meta.json").read_text(encoding="utf-8")
    )
    assert meta["environment"]["index"]["commit_sha"] is None


def test_saved_query_with_index_key_replays(
    runner: CliRunner, tmp_path: Path, index_copy: Path
) -> None:
    _write_revision(index_copy, SHA_B)
    first = tmp_path / "first"
    second = tmp_path / "second"
    original = _invoke(
        runner, first, ["-c", "4D-Lung", "-m", "CT", "-m", "RTSTRUCT"]
    )
    assert original.exit_code == 0, original.output

    replay = runner.invoke(
        cli,
        ["query", "-o", str(second), "-i", str(first / "valid_query.json")],
    )

    assert replay.exit_code == 0, replay.output
    original_rows = len(pd.read_csv(first / "query_results.csv"))
    replay_rows = len(pd.read_csv(second / "query_results.csv"))
    assert replay_rows == original_rows == LUNG_ROWS


def test_keep_going_marks_the_sidecar_incomplete(
    runner: CliRunner, tmp_path: Path, broken_index: Path
) -> None:
    output = tmp_path / "out"
    result = _invoke(
        runner, output, ["-c", "all", "-m", "CT", "--keep-going"]
    )

    assert result.exit_code != 0, result.output
    meta = json.loads(
        (output / "query_results.meta.json").read_text(encoding="utf-8")
    )
    assert meta["results"]["complete"] is False
    assert "Broken-Collection" in meta["results"]["failed_collections"]


def test_failed_query_writes_no_sidecar(
    runner: CliRunner, tmp_path: Path, broken_index: Path
) -> None:
    output = tmp_path / "out"
    result = _invoke(runner, output, ["-c", "all", "-m", "CT"])

    assert result.exit_code != 0, result.output
    assert not (output / "query_results.csv").exists()
    assert not (output / "query_results.meta.json").exists()


def test_empty_result_has_an_empty_breakdown(
    runner: CliRunner, tmp_path: Path, index_copy: Path
) -> None:
    output = tmp_path / "out"
    result = _invoke(runner, output, ["-c", "4D-Lung", "-m", "MR"])

    assert result.exit_code == 0, result.output
    meta = json.loads(
        (output / "query_results.meta.json").read_text(encoding="utf-8")
    )
    assert meta["results"]["rows"] == 0
    assert meta["results"]["by_collection"] == {}
