# Getting Started

## Installation

```console
pip install med-imagenet
```

```console
imgnet --help
```

## Quick Start

### 1. Update the dataset index

On first use, Med-ImageNet downloads its collection index from HuggingFace.
You can also force an update:

```console
imgnet update-index
```

### 2. Browse available collections

```console
imgnet collections summary
```

Get details on a specific collection:

```console
imgnet collections info 4D-Lung
```

### 3. Query for datasets

Find CT scans with associated RTSTRUCTs in the 4D-Lung collection:

```console
imgnet query -c 4D-Lung -m CT,RTSTRUCT
```

### 4. Download and process

Pipe query results directly into the download command:

```console
imgnet query -c 4D-Lung -m CT,RTSTRUCT | imgnet download -p
```

The `-p` flag runs the Med-ImageTools autopipeline on downloaded DICOM files,
producing AI-ready NIfTI outputs.

## Output Layout

```
imgnet_output_YYYYMMDD_HHMMSS/
├── srcdata/                                        # Raw downloaded DICOM files
│   └── 4D-Lung/
│       └── 119_HM10395/                            # Patient ID
│           └── <StudyInstanceUID>/
│               ├── CT_<SeriesInstanceUID>/          # DICOM series folders
│               │   └── *.dcm
│               └── RTSTRUCT_<SeriesInstanceUID>/
│                   └── *.dcm
├── procdata/                                       # AI-ready processed outputs
│   └── 4D-Lung/
│       ├── 4D-Lung_index.csv                       # Per-collection metadata index
│       ├── 0000__119_HM10395/                      # Subject folder
│       │   ├── CT_17647495/
│       │   │   └── CT.nii.gz                       # Processed CT
│       │   └── RTSTRUCT_62947.72/
│       │       ├── ROI__[Carina_c10].nii.gz        # Processed RTSTRUCT 
│       │       ├── ROI__[LN2_c10].nii.gz
│       │       ├── ROI__[LN_c10].nii.gz
│       │       ├── ROI__[Tumor_c10].nii.gz
│       │       └── ROI__[Vertebra_c10].nii.gz
│       ├── 0001__119_HM10395/
│       │   └── ...
│       └── ...                                     
```

## Processed output provenance

`imgnet download -p` writes `procdata/provenance.json`. The file is written
before the first collection is processed, and rewritten after each DICOM
collection finishes or fails, so a run that stops midway still leaves a
record. Running `-p` again overwrites the file. It describes the latest run.

The file contains:

- `created_at` and `updated_at`: UTC times for the start of the run and the
  last time the file was written
- `environment`: imgnet, Python, med-imagetools, idc-index, and IDC data
  versions, plus the local index revision. This is the same block
  `imgnet info` prints
- `manifest`: absolute path of the manifest CSV used for the run
- `autopipeline`: the `imgtools.autopipeline.Autopipeline` class, the two
  arguments this client passes (`input_directory` and `output_directory`),
  and the other defaults of the installed class
- `collections`: one entry per manifest collection. DICOM collections move
  from `running` to `completed` or `failed`. NIfTI collections are
  `skipped (NIfTI collections are not processed)`

`med-imagetools` is not pinned. The dependency is a version range, so the
same command can produce different NIfTI output when another 2.x release is
installed. `provenance.json` records the version that produced the output.

## Reproducible queries: pinning the index version

`imgnet update-index` with no `--revision` downloads the latest index. To
repeat a query against the same index later, pin a commit. Only a commit
hash is reproducible: branch names move, and the index has no tags yet.

```console
imgnet update-index --revision a2ef215e876d8c4fcfd327abeb8d916e7d70d522
```

```python
from imgnet.collections.store import IndexedDatasets

IndexedDatasets(
    force_download=True,
    revision="a2ef215e876d8c4fcfd327abeb8d916e7d70d522",
)
```

Queries then use that local copy and record its commit.
`imgnet info` prints the commit you have, along with the imgnet,
med-imagetools, idc-index, and IDC data versions. `imgnet info --json`
prints the same record for scripts.

Every query that writes `query_results.csv`, including a partial result
from `--keep-going`, also writes `query_results.meta.json` beside it.
The sidecar contains:

- `created_at`: UTC time the file was written
- `environment`: imgnet, Python, med-imagetools, idc-index, and IDC data
  versions, plus an `index` object with the local path, repository,
  commit hash, commit title, download time, and the revision that was
  requested
- `query`: the query that produced the rows
- `results`: `rows`, `by_collection`, `complete`, and
  `failed_collections`. `complete` is false when `--keep-going` saved a
  partial result

`valid_query.json` includes the same `index` object. `imgnet query -i`
ignores that extra key, so an older file still replays.

### Using a local copy of a frozen snapshot

Point `IMGNET_INDEX_DIR` at a directory whose layout is
`/path/to/snapshot/indexed_datasets/<Collection>/...`:

```console
export IMGNET_INDEX_DIR=/path/to/snapshot
imgnet info
```

A copy made by hand has no revision record, so query outputs show the
revision as unknown. The record is only written by `imgnet update-index`
(or `IndexedDatasets(force_download=True)`).

A citable archived snapshot will be linked here: `<DOI to be assigned>`.

`imgnet update-index` deletes the folder at the target path and replaces
it. Do not point it at your only copy of a snapshot.
