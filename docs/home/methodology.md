# Methodology

## Overview

Med-ImageNet addresses the gap between raw, heterogeneous public oncology
imaging and the harmonized, well-documented datasets that AI practitioners
need. This page describes the principles and processes that guide data
collection, curation, and publication.

## Data Collection and Curation

### Source Selection

Collections are drawn from publicly accessible, institutional-quality
archives — primarily [TCIA](https://www.cancerimagingarchive.net/) via
the [Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/)
(IDC), with additional sources on S3, Zenodo, HuggingFace, and Dropbox.
A collection from a source other than TCIA has a `source.json` file that
records its backend and file type, validated with Pydantic schemas.
A collection without one is read from TCIA/IDC as DICOM.

### Indexing

The index is a set of Parquet files, one folder per collection,
partitioned by modality:

```text
indexed_datasets/
├── collections_summary.json
└── <Collection>/
    ├── source.json                 # non-TCIA collections only
    └── parquet/
        └── Modality=<Modality>/
            └── part-0.parquet
```

Each row is one DICOM series or one NIfTI file. For DICOM collections, a
row holds the series' DICOM tag values (for example `SeriesInstanceUID`,
`BodyPartExamined`, `SliceThickness`, and `ROINames` for RTSTRUCTs). For
NIfTI collections, a row holds the file path and the labels the
collection publishes. Related rows share a `SampleID`, which is how a
query links a CT to its RTSTRUCT or segmentation. The columns
differ between collections, because each source publishes different
metadata. Tag values are stored as published and aren't harmonised.

The index is published as the Hugging Face dataset
[`bhklab2026/med-image-index`](https://huggingface.co/datasets/bhklab2026/med-image-index).
Every change is a commit, and the client can download any commit; see
[Reproducibility](../usage/reproducibility.md).

### Preprocessing

For DICOM collections, `imgnet download -p` converts the downloaded DICOM
to NIfTI (`.nii.gz`) under `procdata/`, using the `Autopipeline` of
[med-imagetools](https://github.com/bhklab/med-imagetools) at its default
settings. What the conversion does is documented by med-imagetools: see
its [documentation](https://bhklab.github.io/med-imagetools) and
paper[^imgtools]. Each run writes `procdata/provenance.json`, which
records the med-imagetools version and settings used
([details](../usage/reproducibility.md#record-how-outputs-were-made)).
NIfTI collections are already in NIfTI and are downloaded as they are.

## Standards and Formats

Med-ImageNet supports two internationally recognized medical imaging
formats as first-class data types:

- **DICOM** — the standard acquisition format for clinical imaging,
  used for raw data from TCIA/IDC and other clinical archives. DICOM's
  rich header metadata enables tag-based query rules for fine-grained
  series selection.
- **NIfTI** (`.nii.gz`) — a volumetric format widely adopted in
  neuroimaging and AI research, used both as the output of
  the `-p` conversion and as the native format for
  collections that are published directly in NIfTI (e.g., from
  HuggingFace or Zenodo sources).

The index uses Parquet. Query results are CSV, and queries, their
metadata, and processing provenance are JSON. A saved query
(`valid_query.json`) can be re-run with `imgnet query -i`. A compact
query token for sharing queries is planned
([#22](https://github.com/bhklab/med-imagenet/issues/22)).

## FAIR Principles

The platform's architecture embodies the FAIR principles:

| Principle | Implementation |
|---|---|
| **Findable** | All collections are indexed by SeriesInstanceUID (or file path), modality, and DICOM metadata. The index is a public Hugging Face dataset in which every version is a commit. A DOI for an archived snapshot is to be assigned: `DOI: <to be assigned>`. |
| **Accessible** | Open-source CLI and Python API; data retrieved from public archives via standard protocols (HTTPS, S3). |
| **Interoperable** | Both DICOM and NIfTI are domain-standard formats with broad tooling support; the unified query interface abstracts over format differences so users interact with a single API regardless of source file type. Validated Pydantic schemas enforce consistent structure across heterogeneous sources. |
| **Reusable** | Open-source software (see [License](https://github.com/bhklab/med-imagenet/blob/main/LICENSE)); commit-pinned index versions; query and processing outputs record the index commit and software versions; configurable query rules enable adaptation to diverse research questions. |

[^imgtools]: Kim S, Kazmierski M, Qu K, et al. Med-ImageTools: An
    open-source Python package for robust data processing pipelines and
    curating medical imaging data [version 3; peer review: 2 approved].
    *F1000Research* 2025, 12:118.
    [doi:10.12688/f1000research.127142.3](https://doi.org/10.12688/f1000research.127142.3)
