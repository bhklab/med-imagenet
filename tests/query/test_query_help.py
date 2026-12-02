"""Help text and the examples it documents (#44)."""

import shlex
import shutil
import subprocess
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


def _printed_example_commands(help_text: str) -> list[str]:
    return [
        line.strip()
        for line in help_text.splitlines()
        if line.strip().startswith("imgnet query ")
    ]


def test_printed_examples_are_valid_shell(runner: CliRunner) -> None:
    """Each example in --help can be pasted into bash as printed."""
    result = runner.invoke(cli, ["query", "--help"], terminal_width=500)
    assert result.exit_code == 0, result.output
    commands = _printed_example_commands(result.output)
    assert len(commands) == len(QUERY_EXAMPLES) + 1

    for command in commands:
        assert "\n" not in command
        parsed = shlex.split(command)
        assert parsed[:2] == ["imgnet", "query"], command


@pytest.mark.parametrize(
    ("title", "args"),
    QUERY_EXAMPLES,
    ids=[title for title, _args in QUERY_EXAMPLES],
)
def test_printed_example_splits_back_to_its_arguments(
    title: str, args: list[str], runner: CliRunner
) -> None:
    """shlex.split of the printed line gives exactly the tested arguments."""
    result = runner.invoke(cli, ["query", "--help"], terminal_width=500)
    printed = [
        shlex.split(command)[2:]
        for command in _printed_example_commands(result.output)
    ]
    assert args in printed, title


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_printed_examples_pass_bash_syntax_check(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["query", "--help"], terminal_width=500)
    for command in _printed_example_commands(result.output):
        check = subprocess.run(
            ["bash", "-n", "-c", command],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{command}\n{check.stderr}"


def test_help_describes_unquoted_values_as_the_grammar_accepts(
    runner: CliRunner,
) -> None:
    """A bare word of letters parses; anything else needs double quotes."""
    from lark.exceptions import UnexpectedInput

    from imgnet.query import parse_rule_node

    assert parse_rule_node("CT(BodyPartExamined==LUNG)").value == "LUNG"
    with pytest.raises(UnexpectedInput):
        parse_rule_node("CT(BodyPartExamined==LUNG_CT)")

    result = runner.invoke(cli, ["query", "--help"], terminal_width=500)
    assert "must be double-quoted" not in result.output
    assert "single word" in result.output
