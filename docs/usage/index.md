# Getting Started

This page walks through one complete run: install the client, get the
index, find a collection, query it, and download the result. Each step
links to a page with the details.

!!! note "Example output"

    The output on these pages comes from real runs against index commit
    `a2ef215e`. Counts, versions and paths in your output will differ if
    your index is at another commit.

## Installation

```console
pip install med-imagenet
```

Check that the `imgnet` command is available:

```console
imgnet --help
```

## 1. Get the index

The index lists every series and file that Med-ImageNet can query. The
client downloads it from Hugging Face the first time a command needs it.
To download it yourself, or to replace it with the latest version:

```console
imgnet update-index
```

To download one fixed version instead, see
[Pin the index version](reproducibility.md#pin-the-index-version).

## 2. Browse the collections

List every collection with its modalities, counts, size and source:

```console
imgnet collections summary
```

The output is a table with one row per collection. Three of the rows:

```text
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Collection          ┃ BodyPartsExamined    ┃ Modalities          ┃ Patients ┃ Samples ┃ Annotated ┃       Size ┃ File Type ┃ Source      ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ 4D-Lung             │ LUNG                 │ CT, RTSTRUCT        │       20 │   5,890 │       746 │  183.04 GB │ DICOM     │ TCIA        │
│ ACRIN-6698          │ BREAST, TSPINE       │ MR, SEG             │      385 │  16,533 │     1,048 │  841.95 GB │ DICOM     │ TCIA        │
│ AMOS                │ ABDOMEN              │ CT, MR, SEG         │        — │     600 │       360 │   24.23 GB │ NIFTI     │ ZENODO      │
└─────────────────────┴──────────────────────┴─────────────────────┴──────────┴─────────┴───────────┴────────────┴───────────┴─────────────┘
```

- **Samples** is the number of samples in the collection. A sample is one
  scan, or one multi-sequence case, together with the segmentations and
  RTSTRUCTs drawn on it. It's the unit a query keeps.
- **Annotated** is the number of samples with at least one segmentation
  or RTSTRUCT.
- **Patients** is shown as `—` when the source doesn't publish patient
  IDs, as for the NIfTI collections.

[Scans, samples and annotations](../home/methodology.md#scans-samples-and-annotations)
explains how they're counted.

Show the details of one collection:

```console
imgnet collections info 4D-Lung
```

```text
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Field               ┃ Value                                                                      ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ File type           │ DICOM                                                                      │
│ Source              │ TCIA                                                                       │
│ Patients            │ 20                                                                         │
│ Samples             │ 5,890                                                                      │
│ Annotated samples   │ 746                                                                        │
│ Size (est.)         │ 183.04 GB                                                                  │
│ Modalities          │ CT, RTSTRUCT                                                               │
│ Body parts examined │ LUNG                                                                       │
```

## 3. Query

Find the CT series in 4D-Lung that have an RTSTRUCT with a contour named
`Tumor`:

```console
imgnet query -o query_results -c 4D-Lung -m CT -m RTSTRUCT -r 'RTSTRUCT(ROINames=="Tumor")'
```

The command prints the path of the result file:

```text
query_results/query_results.csv
```

The result has 1,546 rows: 746 CT series and 800 RTSTRUCTs. The folder
also holds `valid_query.json`, which re-runs the same query, and
`query_results.meta.json`, which records the index version and row
counts. See [Querying](querying.md) for how rules work, and
[Output files](outputs.md) for what each file contains.

## 4. Download and process

Pass the result file to `imgnet download`. Add `-p` to convert the
downloaded DICOM to NIfTI:

```console
imgnet download -p query_results/query_results.csv
```

`imgnet query` prints the path of its result, so the two commands can
also be piped:

```console
imgnet query -c 4D-Lung -m CT -m RTSTRUCT -r 'RTSTRUCT(ROINames=="Tumor")' | imgnet download -p
```

Without `-o`, `imgnet download` writes to a new folder named
`imgnet_output_<YYYYMMDD_HHMMSS>` in the current directory. The raw DICOM
goes in `srcdata/` and the NIfTI output in `procdata/`.

`-p` converts DICOM to NIfTI with the `Autopipeline` of
[med-imagetools](https://github.com/bhklab/med-imagetools) at its default
settings. For what the conversion does, see the med-imagetools
[documentation](https://bhklab.github.io/med-imagetools) and paper[^imgtools].
NIfTI collections are already in NIfTI and are downloaded as they are.
`procdata/provenance.json` records the med-imagetools version and settings
used; see [Reproducibility](reproducibility.md#record-how-outputs-were-made).

!!! warning "Download size"

    A query can match terabytes of data. Check the `Size` column of
    `imgnet collections summary` before you download a whole collection.

## Next steps

- [Querying](querying.md): rules, operators and worked examples
- [Reproducibility](reproducibility.md): pin the index version and record
  how outputs were made
- [Output files](outputs.md): every file the client writes, with examples
- [Errors](errors.md): what each error message means and how to fix it
- [Python API](python.md): the same steps from Python

[^imgtools]: Kim S, Kazmierski M, Qu K, et al. Med-ImageTools: An
    open-source Python package for robust data processing pipelines and
    curating medical imaging data [version 3; peer review: 2 approved].
    *F1000Research* 2025, 12:118.
    [doi:10.12688/f1000research.127142.3](https://doi.org/10.12688/f1000research.127142.3)
