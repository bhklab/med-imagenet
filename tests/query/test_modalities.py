"""Comma-separated --modality values and unknown modality names (#43).

6,690 is the 4D-Lung fixture row count from pyarrow: CT 5,890 + RTSTRUCT
800. Requesting both modalities seeds every sample, and the output is
every row of those samples.
"""

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli
from imgnet.query import ValidQuery

FOUR_D_LUNG_BOTH_MODALITIES = 6690


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _invoke(runner: CliRunner, tmp_path: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(tmp_path), *args])


def _output(result: object) -> str:
    stdout = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return f"{stdout}\n{stderr}"


def _frame(tmp_path: Path) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "query_results.csv")


def test_comma_separated_modalities_are_split() -> None:
    query = ValidQuery(modalities=["CT,RTSTRUCT", "CT"])
    assert query.modalities == ["CT", "RTSTRUCT"]


def test_comma_modalities_match_repeated_flag(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    comma_dir = tmp_path / "comma"
    repeated_dir = tmp_path / "repeated"
    spaced_dir = tmp_path / "spaced"

    comma = _invoke(runner, comma_dir, ["-c", "4D-Lung", "-m", "CT,RTSTRUCT"])
    repeated = _invoke(
        runner,
        repeated_dir,
        ["-c", "4D-Lung", "-m", "CT", "-m", "RTSTRUCT"],
    )
    spaced = _invoke(
        runner, spaced_dir, ["-c", "4D-Lung", "-m", "CT, RTSTRUCT"]
    )

    assert comma.exit_code == 0, _output(comma)
    assert repeated.exit_code == 0, _output(repeated)
    assert spaced.exit_code == 0, _output(spaced)

    comma_frame = _frame(comma_dir)
    repeated_frame = _frame(repeated_dir)
    spaced_frame = _frame(spaced_dir)
    assert len(comma_frame) == FOUR_D_LUNG_BOTH_MODALITIES
    counts = comma_frame["Modality"].value_counts().to_dict()
    assert counts["CT"] == 5890
    assert counts["RTSTRUCT"] == 800
    assert comma_frame.equals(repeated_frame)
    assert comma_frame.equals(spaced_frame)


def test_unknown_modality_suggests_a_name(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-m", "CTT"])
    output = _output(result)
    assert result.exit_code != 0, output
    assert "CTT" in output
    assert "CT" in output
    assert not (tmp_path / "query_results.csv").exists()


def test_wrong_case_modality_is_rejected(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-m", "ct"])
    output = _output(result)
    assert result.exit_code != 0, output
    assert "CT" in output


def test_modality_missing_from_collection_is_empty(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-m", "MR"])
    assert result.exit_code == 0, _output(result)
    frame = _frame(tmp_path)
    assert len(frame) == 0


def test_modality_all_matches_omitting_the_flag(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    all_dir = tmp_path / "all"
    omitted_dir = tmp_path / "omitted"
    all_result = _invoke(runner, all_dir, ["-c", "4D-Lung", "-m", "all"])
    omitted = _invoke(runner, omitted_dir, ["-c", "4D-Lung"])
    assert all_result.exit_code == 0, _output(all_result)
    assert omitted.exit_code == 0, _output(omitted)
    assert _frame(all_dir).equals(_frame(omitted_dir))
    assert len(_frame(all_dir)) == FOUR_D_LUNG_BOTH_MODALITIES
