"""Patient, sample and annotated-sample counts (issue #33)."""

import json
import shutil
from pathlib import Path

import orjson
import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli
from imgnet.cli.collections import _aggregate_index_stats
from imgnet.collections.counts import (
    ANNOTATION_MODALITIES,
    OTHER_MODALITIES,
    SCAN_MODALITIES,
    count_samples,
)
from imgnet.collections.store import IndexedDatasets

# The modalities the index accepts: SUPPORTED_MODALITIES in
# bhklab/med-image_index, src/imgindex/model.py.
INDEX_MODALITIES = {
    "CR", "CT", "DX", "FUSION", "MG", "MR", "NM", "OT", "PR", "PT", "REG",
    "RF", "RTDOSE", "RTPLAN", "RTSTRUCT", "RWV", "SC", "SEG", "SR", "US", "XA",
}  # fmt: skip

# Counted by hand from tests/fixtures/index.
FIXTURE_COUNTS = {
    # 5,944 SampleIDs, but 54 hold only an RTSTRUCT and aren't counted.
    "4D-Lung": (20, 5890, 746),
    # Masks are labelled Modality=CT/MR; file_type tells them apart.
    "MedicalDecathalon": (None, 2628, 1741),
    "PROSTATE-DIAGNOSIS": (92, 368, 0),
    "Prostate158": (None, 473, 222),
    "Totalsegmentator": (None, 20, 20),
}


def test_modality_groups_are_disjoint():
    assert not SCAN_MODALITIES & ANNOTATION_MODALITIES
    assert not SCAN_MODALITIES & OTHER_MODALITIES
    assert not ANNOTATION_MODALITIES & OTHER_MODALITIES


def test_modality_groups_cover_every_index_modality():
    groups = SCAN_MODALITIES | ANNOTATION_MODALITIES | OTHER_MODALITIES
    assert groups == INDEX_MODALITIES


def test_modality_groups_cover_the_fixture(fixture_index: Path):
    groups = SCAN_MODALITIES | ANNOTATION_MODALITIES | OTHER_MODALITIES
    assert set(IndexedDatasets().modalities) <= groups


def _dicom(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["SampleID", "Modality", "PatientID"])


def test_dicom_sample_needs_a_scan():
    rows = _dicom(
        ("s1", "CT", "p1"),
        ("s1", "RTSTRUCT", "p1"),
        ("s2", "CT", "p1"),
        ("s3", "RTSTRUCT", "p2"),  # its CT isn't in the index
        ("s4", "SR", "p2"),  # a report on its own
    )
    counts = count_samples(rows, nifti=False)
    assert counts["Samples"] == 2
    assert counts["AnnotatedSamples"] == 1
    assert counts["Patients"] == 2


def test_samples_by_modality_counts_each_sample_once_per_modality():
    rows = _dicom(
        ("s1", "CT", "p1"),
        ("s1", "PT", "p1"),  # a PET that references the CT
        ("s1", "SEG", "p1"),
        ("s2", "CT", "p2"),
        ("s2", "CT", "p2"),
    )
    counts = count_samples(rows, nifti=False)
    assert counts["Samples"] == 2
    assert counts["SamplesByModality"] == {"CT": 2, "PT": 1}


def test_nifti_uses_file_type_not_modality():
    rows = pd.DataFrame(
        {
            "SampleID": ["c1", "c1", "c2"],
            "Modality": ["CT", "CT", "CT"],
            "file_type": ["scan", "mask", "scan"],
        }
    )
    counts = count_samples(rows, nifti=True)
    assert counts["Samples"] == 2
    assert counts["AnnotatedSamples"] == 1
    assert counts["SamplesByModality"] == {"CT": 2}
    assert counts["Patients"] is None


def test_empty_patient_ids_count_as_missing():
    rows = _dicom(("s1", "CT", ""), ("s2", "CT", ""))
    assert count_samples(rows, nifti=False)["Patients"] is None


def test_empty_rows():
    counts = count_samples(pd.DataFrame(), nifti=False)
    assert counts["Samples"] == 0
    assert counts["SamplesByModality"] == {}


@pytest.mark.parametrize("collection", sorted(FIXTURE_COUNTS))
def test_fixture_counts(fixture_index: Path, collection: str):
    counts = IndexedDatasets().get_collection(collection).sample_counts
    patients, samples, annotated = FIXTURE_COUNTS[collection]
    assert counts["Patients"] == patients
    assert counts["Samples"] == samples
    assert counts["AnnotatedSamples"] == annotated


@pytest.fixture
def old_summary_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fixture index with a summary file written by a client before #33.

    The file has only the old ``Images`` row count, so loading it must not
    try to rebuild the entry (which looks up sizes online).
    """
    dest = tmp_path / "index"
    shutil.copytree(Path(__file__).parents[1] / "fixtures" / "index", dest)
    root = dest / "indexed_datasets"
    old = {
        name: {
            "Modalities": ["CT"],
            "BodyPartsExamined": [],
            "Images": 1,
            "Size": 1.0,
            "File Type": "DICOM",
            "Source": "TCIA",
        }
        for name in FIXTURE_COUNTS
    }
    old["Not-Downloaded"] = dict(old["4D-Lung"])
    (root / "collections_summary.json").write_bytes(orjson.dumps(old))
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(dest))
    return root


def test_old_summary_gets_sample_counts(old_summary_index: Path):
    db = IndexedDatasets().summary()
    assert db["4D-Lung"]["Samples"] == 5890
    assert db["4D-Lung"]["Images"] == 1  # kept for older clients
    assert "Samples" not in db["Not-Downloaded"]

    saved = json.loads((old_summary_index / "collections_summary.json").read_text())
    assert saved["MedicalDecathalon"]["AnnotatedSamples"] == 1741


def test_overview_modality_counts_are_per_sample(old_summary_index: Path):
    """A collection's samples are not counted once per modality it has."""
    db = IndexedDatasets().summary()
    db.pop("Not-Downloaded")
    stats = _aggregate_index_stats(db)
    assert stats["total_samples"] == sum(s for _, s, _ in FIXTURE_COUNTS.values())
    assert stats["modality_samples"]["CT"] == 5890 + 1410 + 20
    assert stats["modality_samples"]["MR"] == 1218 + 368 + 473
    assert "RTSTRUCT" not in stats["modality_samples"]
    assert "SEG" not in stats["modality_samples"]


@pytest.fixture
def wide_runner(monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    monkeypatch.setenv("COLUMNS", "250")
    return CliRunner()


def test_summary_table_shows_samples(old_summary_index: Path, wide_runner: CliRunner):
    result = wide_runner.invoke(cli, ["collections", "summary"])
    assert result.exit_code == 0, result.output
    # Rich may abbreviate column titles; tqdm can prefix the table with progress text.
    lines = [
        line
        for line in result.output.splitlines()
        if "Counting samples" not in line
    ]
    header = next(
        line
        for line in lines
        if "Sampl" in line and "Patie" in line and "Annot" in line
    )
    for column in ("Patie", "Sampl", "Annot"):
        assert column in header
    assert "Images" not in header
    row = next(line for line in lines if "2,628" in line and "1,741" in line)
    assert "2,628" in row and "1,741" in row and "—" in row
    assert "Sample: one scan" in result.output


def test_overview_shows_samples(old_summary_index: Path, wide_runner: CliRunner):
    result = wide_runner.invoke(cli, ["collections", "overview"])
    assert result.exit_code == 0, result.output
    assert "Samples by Scan Modality" in result.output
    assert "images" not in result.output.lower()


def test_info_json_has_sample_counts(old_summary_index: Path):
    result = CliRunner().invoke(
        cli, ["collections", "info", "4D-Lung", "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["rows"] == 6690
    assert data["patients"] == 20
    assert data["samples"] == 5890
    assert data["annotated_samples"] == 746
