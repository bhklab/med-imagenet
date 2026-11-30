"""Unknown collections and file-type mismatches must be a one-line Click error.

CliRunner never puts a traceback in result.output. An uncaught ValueError
still exits 1 with no "Traceback" text, so that check would pass before
the fix. The regression is the exception type and the Error: line.
"""

from pathlib import Path

from click.testing import CliRunner

from imgnet.cli.__main__ import cli


def _invoke(runner: CliRunner, tmp_path: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(tmp_path), *args])


def test_unknown_collection_is_a_clean_error(
    tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(CliRunner(), tmp_path, ["-c", "Nope", "-m", "CT"])

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Unknown collection 'Nope'" in result.output
    assert not (tmp_path / "query_results.csv").exists()


def test_wrong_case_collection_suggests_the_real_name(
    tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(CliRunner(), tmp_path, ["-c", "4d-lung", "-m", "CT"])

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Unknown collection '4d-lung'" in result.output
    assert "Did you mean: 4D-Lung?" in result.output
    assert not (tmp_path / "query_results.csv").exists()


def test_several_unknown_collections_are_one_error(
    tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        CliRunner(),
        tmp_path,
        ["-c", "Nope", "-c", "Nada", "-m", "CT"],
    )

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert result.output.count("Error:") == 1
    assert "Unknown collection 'Nope'" in result.output
    assert "Unknown collection 'Nada'" in result.output
    assert not (tmp_path / "query_results.csv").exists()


def test_file_type_mismatch_is_a_clean_error(
    tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        CliRunner(),
        tmp_path,
        ["-ft", "nifti", "-c", "4D-Lung", "-m", "CT"],
    )

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "4D-Lung" in result.output
    assert "nifti" in result.output
    assert not (tmp_path / "query_results.csv").exists()
