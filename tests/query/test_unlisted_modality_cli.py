"""A rule for a modality outside -m must be an error (#41).

The 1,546 row count was derived from the fixture with pyarrow, not from
``imgnet query``. Every 4D-Lung RTSTRUCT row has ROINames matching
``Tumor`` (800 rows, 800 SampleIDs). 746 CT rows share those SampleIDs.
The result is every row of the kept samples: RTSTRUCT 800 + CT 746.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli

TUMOR_RULE_ROWS = 1546
TUMOR_RULE = 'RTSTRUCT(ROINames=="Tumor")'


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _invoke(runner: CliRunner, tmp_path: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(tmp_path), *args])


def _output(result: object) -> str:
    stdout = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return f"{stdout}\n{stderr}"


def test_rule_modality_missing_from_m_is_an_error(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        runner,
        tmp_path,
        ["-c", "4D-Lung", "-m", "CT", "-r", TUMOR_RULE],
    )
    output = _output(result)
    assert result.exit_code != 0, output
    assert "RTSTRUCT" in output
    assert "-m RTSTRUCT" in output
    assert "Traceback" not in output
    assert not (tmp_path / "query_results.csv").exists()
    assert not (tmp_path / "valid_query.json").exists()


def test_rule_modality_missing_from_m_via_input_json(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    query_file = tmp_path / "input_valid_query.json"
    query_file.write_text(
        json.dumps(
            {
                "collections": ["4D-Lung"],
                "modalities": ["CT"],
                "rules": [
                    {
                        "kind": "condition",
                        "modality": "RTSTRUCT",
                        "tag": "ROINames",
                        "comparison": "==",
                        "value": "Tumor",
                    }
                ],
                "file_type": None,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    result = _invoke(runner, out, ["-i", str(query_file)])
    output = _output(result)
    assert result.exit_code != 0, output
    assert "RTSTRUCT" in output
    assert "-m RTSTRUCT" in output
    assert "Traceback" not in output
    assert not (out / "query_results.csv").exists()


def test_rule_without_modality_flag_still_runs(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-r", TUMOR_RULE])
    assert result.exit_code == 0, _output(result)
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) > 0


def test_rule_modality_included_with_repeated_m(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        runner,
        tmp_path,
        ["-c", "4D-Lung", "-m", "CT", "-m", "RTSTRUCT", "-r", TUMOR_RULE],
    )
    assert result.exit_code == 0, _output(result)
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) == TUMOR_RULE_ROWS
    counts = frame["Modality"].value_counts().to_dict()
    assert counts["RTSTRUCT"] == 800
    assert counts["CT"] == 746
