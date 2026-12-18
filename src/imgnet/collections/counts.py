"""Patient, sample and scan counts for one collection.

The terms follow the tools that build the index:

- A **scan** is an image: a DICOM series of a scan modality, or a NIfTI
  file the med-imagetools NIfTI crawler tagged ``file_type == "scan"``.
- An **annotation** is a DICOM SEG or RTSTRUCT series, or a NIfTI file
  tagged ``file_type == "mask"``.
- A **sample** is the rows that share a ``SampleID``. For DICOM, the index
  groups series with the med-imagetools ``Interlacer``: a CT, MR or PT
  series and every series that references it. For NIfTI, it is one case:
  its scans and the masks linked to them by file name.

Only samples that contain a scan are counted. A sample made only of a
report, a plan or an annotation whose scan isn't in the index is not
something a model can be trained on.

NIfTI collections use ``file_type`` rather than ``Modality`` to tell scans
from masks, because some collections label mask files with the modality
of their scan (for example ``Modality=CT``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "ANNOTATION_MODALITIES",
    "OTHER_MODALITIES",
    "SCAN_MODALITIES",
    "SampleCounts",
    "count_samples",
]

SCAN_MODALITIES: frozenset[str] = frozenset(
    {"CR", "CT", "DX", "MG", "MR", "NM", "OT", "PT", "RF", "SC", "US", "XA"}
)
"""Modalities whose series are images."""

ANNOTATION_MODALITIES: frozenset[str] = frozenset({"RTSTRUCT", "SEG"})
"""Modalities whose series are contours or segmentations of a scan."""

OTHER_MODALITIES: frozenset[str] = frozenset(
    {"FUSION", "PR", "REG", "RTDOSE", "RTPLAN", "RWV", "SR"}
)
"""Modalities that are neither: reports, plans, doses, registrations."""

COUNT_COLUMNS = ("Modality", "SampleID", "PatientID", "file_type")
"""Index columns :func:`count_samples` reads, where present."""


class SampleCounts(TypedDict):
    """Counts stored for each collection in ``collections_summary.json``."""

    Patients: int | None
    """Distinct ``PatientID``; ``None`` when the index has no such column."""
    Samples: int
    """Samples with at least one scan."""
    AnnotatedSamples: int
    """Samples with at least one scan and at least one annotation."""
    SamplesByModality: dict[str, int]
    """For each scan modality, the samples with a scan of that modality."""


def count_samples(rows: pd.DataFrame, *, nifti: bool) -> SampleCounts:
    """Count the patients, samples and annotated samples in *rows*.

    Parameters
    ----------
    rows
        Index rows of one collection, with at least ``Modality`` and
        ``SampleID``. ``PatientID`` and ``file_type`` are used when present.
    nifti
        Whether the collection is a NIfTI collection. NIfTI rows are
        classified by ``file_type`` when the column exists.
    """
    if rows.empty:
        return SampleCounts(
            Patients=None, Samples=0, AnnotatedSamples=0, SamplesByModality={}
        )

    modality = rows["Modality"].astype(str)
    if nifti and "file_type" in rows.columns:
        is_scan = rows["file_type"].eq("scan")
        is_annotation = rows["file_type"].eq("mask")
    else:
        is_scan = modality.isin(SCAN_MODALITIES)
        is_annotation = modality.isin(ANNOTATION_MODALITIES)

    sample_id = rows["SampleID"]
    scanned = set(sample_id[is_scan].dropna())
    annotated = set(sample_id[is_annotation].dropna())

    by_modality = (
        rows.loc[is_scan, ["SampleID"]]
        .assign(Modality=modality[is_scan])
        .drop_duplicates()
        .groupby("Modality")
        .size()
    )

    patients: int | None = None
    if "PatientID" in rows.columns:
        ids = rows["PatientID"].dropna().astype(str)
        ids = ids[ids != ""]
        patients = int(ids.nunique()) if len(ids) else None

    return SampleCounts(
        Patients=patients,
        Samples=len(scanned),
        AnnotatedSamples=len(scanned & annotated),
        SamplesByModality={
            str(m): int(n) for m, n in sorted(by_modality.items())
        },
    )
