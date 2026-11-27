"""Per-collection failures must fail the query (#42).

``CT_SEEDED_ROWS`` is derived from the fixture with pyarrow, not from
``imgnet query``. Samples are those with a CT row. The result is every
row of those samples:

- 4D-Lung: CT 5,890 + RTSTRUCT 746 = 6,636
- MedicalDecathalon: CT 2,355 (no MR row shares a CT SampleID)
- Totalsegmentator: CT 20 + SEG 2,340 = 2,360
- PROSTATE-DIAGNOSIS and Prostate158 have no CT partition

Total: 11,351.
"""

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli
from imgnet.collections.store import IndexedDatasets
from imgnet.query import ValidQuery

CT_SEEDED_ROWS = 11351


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _invoke(runner: CliRunner, tmp_path: Path, args: list[str]):
    return runner.invoke(cli, ["query", "-o", str(tmp_path), *args])


def _output(result: object) -> str:
    stdout = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return f"{stdout}\n{stderr}"


def test_broken_collection_fails_and_writes_nothing(
    runner: CliRunner, tmp_path: Path, broken_index: Path
) -> None:
    assert (broken_index / "indexed_datasets" / "Broken-Collection").is_dir()
    result = _invoke(runner, tmp_path, ["-c", "all", "-m", "CT"])
    output = _output(result)
    assert result.exit_code != 0, output
    assert "Broken-Collection" in output
    assert not (tmp_path / "query_results.csv").exists()


def test_keep_going_writes_partial_results(
    runner: CliRunner, tmp_path: Path, broken_index: Path
) -> None:
    assert broken_index.is_dir()
    result = _invoke(
        runner, tmp_path, ["-c", "all", "-m", "CT", "--keep-going"]
    )
    output = _output(result)
    assert result.exit_code != 0, output
    assert "INCOMPLETE" in output
    assert "Broken-Collection" in output
    frame = pd.read_csv(tmp_path / "query_results.csv")
    assert len(frame) == CT_SEEDED_ROWS


def test_query_that_skips_the_broken_collection_succeeds(
    runner: CliRunner, tmp_path: Path, broken_index: Path
) -> None:
    assert broken_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-m", "CT"])
    assert result.exit_code == 0, _output(result)


def test_no_matches_is_not_an_error(
    runner: CliRunner, tmp_path: Path, fixture_index: Path
) -> None:
    assert fixture_index.is_dir()
    result = _invoke(runner, tmp_path, ["-c", "4D-Lung", "-m", "MR"])
    assert result.exit_code == 0, _output(result)


def test_process_raises_with_partial_rows(broken_index: Path) -> None:
    from imgnet.query import CollectionQueryError

    store = IndexedDatasets(broken_index / "indexed_datasets")
    query = ValidQuery(collections=["all"], modalities=["CT"])
    with pytest.raises(CollectionQueryError) as caught:
        query.process(store)
    error = caught.value
    assert "Broken-Collection" in error.errors
    assert len(error.partial) > 0
