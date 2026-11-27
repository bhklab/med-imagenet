"""Sanity checks for the checked-in query fixture.

Counts are read with pyarrow from the parquet files. They are not taken
from ``imgnet query``.
"""

from pathlib import Path

import pyarrow.parquet as pq

EXPECTED_COLLECTIONS = {
    "4D-Lung",
    "MedicalDecathalon",
    "PROSTATE-DIAGNOSIS",
    "Prostate158",
    "Totalsegmentator",
}


def _modality_row_counts(collection: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for part in (collection / "parquet").glob("Modality=*/part-0.parquet"):
        modality = part.parent.name.split("=", 1)[1]
        counts[modality] = pq.read_table(part).num_rows
    return counts


def test_fixture_collections_are_the_five(fixture_index: Path) -> None:
    root = fixture_index / "indexed_datasets"
    names = {path.name for path in root.iterdir() if path.is_dir()}
    assert names == EXPECTED_COLLECTIONS


def test_fixture_4d_lung_row_counts(fixture_index: Path) -> None:
    # pyarrow row counts of the copied 4D-Lung partitions (live index: CT 5890, RTSTRUCT 800).
    counts = _modality_row_counts(fixture_index / "indexed_datasets" / "4D-Lung")
    assert counts["CT"] == 5890
    assert counts["RTSTRUCT"] == 800
