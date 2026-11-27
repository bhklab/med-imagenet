"""CLI regression tests for numeric comparisons against the fixture index.

Expected counts were derived with pyarrow from tests/fixtures/index, not
by running ``imgnet query``:

- PROSTATE-DIAGNOSIS MR: 368 rows, one per SampleID, SliceThickness in
  {3, 4, 5, 6}. 188 of those values are <= 4, and each sample has one
  row, so the kept set is 188 rows.
- Totalsegmentator fixture: 13 of the 20 CT samples have PatientAge > 50.
  The result is every row of those samples, all modalities: CT 13 + SEG
  1521 = 1534.
- 4D-Lung CT SliceThickness is 3.0 on every row, so <= 1.5 keeps nothing.
"""

import logging
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli

PROSTATE_SLICE_THICKNESS_LE_4_ROWS = 188
TOTALSEGMENTATOR_AGE_GT_50_ROWS = 1534


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _invoke(runner: CliRunner, tmp_path: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(tmp_path), *args])


def _combined_output(result: object) -> str:
    """Stdout plus stderr. Structlog writes the query error to stderr."""
    stdout = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return f"{stdout}\n{stderr}"


def test_slice_thickness_below_every_4d_lung_row_is_empty(
    runner: CliRunner,
    tmp_path: Path,
    fixture_index: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert fixture_index.is_dir()
    # imgnet's logger does not propagate, and its handler was bound before
    # CliRunner swapped stderr, so the error never lands in result.output.
    imgnet_logger = logging.getLogger("imgnet")
    imgnet_logger.addHandler(caplog.handler)
    try:
        result = _invoke(
            runner,
            tmp_path,
            ["-c", "4D-Lung", "-m", "CT", "-r", "CT(SliceThickness<=1.5)"],
        )
    finally:
        imgnet_logger.removeHandler(caplog.handler)

    output = _combined_output(result) + caplog.text
    assert result.exit_code == 0, output
    assert "Error running query" not in output
    csv_path = tmp_path / "query_results.csv"
    assert csv_path.is_file()
    frame = pd.read_csv(csv_path)
    assert len(frame) == 0


def test_prostate_slice_thickness_filters(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        runner,
        tmp_path,
        [
            "-c",
            "PROSTATE-DIAGNOSIS",
            "-m",
            "MR",
            "-r",
            "MR(SliceThickness<=4)",
        ],
    )
    assert result.exit_code == 0, _combined_output(result)
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) == PROSTATE_SLICE_THICKNESS_LE_4_ROWS
    assert 0 < len(frame) < 368


def test_totalsegmentator_patient_age_filters(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(
        runner,
        tmp_path,
        [
            "-c",
            "Totalsegmentator",
            "-m",
            "CT",
            "-r",
            "CT(PatientAge>50)",
        ],
    )
    assert result.exit_code == 0, _combined_output(result)
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) == TOTALSEGMENTATOR_AGE_GT_50_ROWS
