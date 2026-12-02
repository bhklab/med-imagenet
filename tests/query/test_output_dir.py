"""A query that fails writes nothing, not even its output folder."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli


@pytest.mark.parametrize(
    "args",
    [
        ["-c", "Nope"],
        ["-c", "4D-Lung", "-m", "CTT"],
        ["-ft", "nifti", "-c", "4D-Lung"],
    ],
    ids=["unknown-collection", "unknown-modality", "file-type-mismatch"],
)
def test_query_error_leaves_no_output_folder(
    args: list[str], tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    out = tmp_path / "out"
    result = CliRunner().invoke(cli, ["query", "-o", str(out), *args])
    assert result.exit_code == 1, result.output
    assert not out.exists()


def test_collection_failure_leaves_no_output_folder(
    tmp_path: Path, broken_index: Path
) -> None:
    assert broken_index.is_dir()
    out = tmp_path / "out"
    result = CliRunner().invoke(cli, ["query", "-o", str(out), "-c", "all"])
    assert result.exit_code == 1, result.output
    assert not out.exists()


def test_keep_going_still_writes_the_partial_result(
    tmp_path: Path, broken_index: Path
) -> None:
    assert broken_index.is_dir()
    out = tmp_path / "out"
    result = CliRunner().invoke(
        cli, ["query", "-o", str(out), "-c", "all", "--keep-going"]
    )
    assert result.exit_code == 1, result.output
    assert (out / "query_results.csv").is_file()
