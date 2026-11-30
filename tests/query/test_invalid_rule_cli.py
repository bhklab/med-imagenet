"""Invalid -r values must be a one-line Click error.

CliRunner never puts a traceback in result.output. An uncaught Lark error
still exits 1 with no "Traceback" text, so that check would pass before
the fix. The regression is the exception type and the Error: line.
"""

from pathlib import Path

from click.testing import CliRunner

from imgnet.cli.__main__ import cli

NON_NUMERIC_RULE = "CT(SliceThickness<abc)"
SYNTAX_RULE = "CT(not valid @@)"


def _invoke(runner: CliRunner, tmp_path: Path, rule: str):
    return runner.invoke(
        cli,
        [
            "query",
            "-o",
            str(tmp_path),
            "-c",
            "4D-Lung",
            "-m",
            "CT",
            "-r",
            rule,
        ],
    )


def test_non_numeric_comparison_is_a_clean_error(tmp_path: Path) -> None:
    result = _invoke(CliRunner(), tmp_path, NON_NUMERIC_RULE)

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Error: Invalid rule" in result.output
    assert "needs a numeric value" in result.output
    assert "abc" in result.output
    assert not (tmp_path / "query_results.csv").exists()


def test_bad_syntax_is_a_clean_error(tmp_path: Path) -> None:
    result = _invoke(CliRunner(), tmp_path, SYNTAX_RULE)

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Error: Invalid rule" in result.output
    assert SYNTAX_RULE in result.output
    assert not (tmp_path / "query_results.csv").exists()
