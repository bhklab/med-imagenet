"""Help text and the examples it documents (#44)."""

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli
from imgnet.cli.query import QUERY_EXAMPLES


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_query_help_states_semantics(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["query", "--help"])
    assert result.exit_code == 0, result.output
    assert "(?i)" in result.output
    assert "--keep-going" in result.output
    assert "all modalities" in result.output


@pytest.mark.parametrize(
    ("title", "args"),
    QUERY_EXAMPLES,
    ids=[title for title, _args in QUERY_EXAMPLES],
)
def test_documented_example_returns_rows(
    title: str,
    args: list[str],
    runner: CliRunner,
    tmp_path: Path,
    fixture_index: Path,
) -> None:
    assert fixture_index.is_dir()
    result = runner.invoke(cli, ["query", "-o", str(tmp_path), *args])
    assert result.exit_code == 0, result.output
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) > 0, title


def test_input_path_replays_a_saved_query(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    first = tmp_path / "first"
    second = tmp_path / "second"
    title, args = QUERY_EXAMPLES[0]
    original = runner.invoke(cli, ["query", "-o", str(first), *args])
    assert original.exit_code == 0, original.output
    replay = runner.invoke(
        cli,
        ["query", "-o", str(second), "-i", str(first / "valid_query.json")],
    )
    assert replay.exit_code == 0, replay.output
    original_frame = pd.read_csv(first / "query_results.csv")
    replay_frame = pd.read_csv(second / "query_results.csv")
    assert len(replay_frame) > 0
    assert len(replay_frame) == len(original_frame), title
