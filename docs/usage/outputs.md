# Output files

This page lists every file the client writes, with a real example of
each. The examples come from runs against index commit `a2ef215e`; paths
are shortened to `/home/user/...`.

## Query output

`imgnet query -o <DIR>` writes four files to `<DIR>`. Without `-o`, it
writes them to `./query_results`.

```text
query_results/
├── query_results.csv         # the matching rows; input to imgnet download
├── query_results.meta.json   # index commit, environment, query, row counts
├── valid_query.json          # the query, for imgnet query -i
└── valid_query_schema.json   # JSON Schema of valid_query.json
```

When a query fails, nothing is written, not even the folder, unless you
pass `--keep-going`
(see [Querying](querying.md#when-a-collection-fails)).

### `query_results.csv`

One row per matching DICOM series or NIfTI file, with the index columns
for that row. The columns depend on the collections and modalities in the
result; `Collection`, `Modality` and `SampleID` are always present. Pass
this file to `imgnet download`.

### `query_results.meta.json`

Describes how the CSV next to it was made. Example from the
[tumour query](querying.md#tumour-contoured-ct-series-in-4d-lung):

```json
--8<-- "docs/usage/examples/query_results.meta.json"
```

| Field | Meaning |
|---|---|
| `created_at` | When the file was written (UTC) |
| `environment` | The same information as [`imgnet info --json`](reproducibility.md#check-which-version-you-have) |
| `environment.index.commit_sha` | The index commit the query ran against. `null` if the local index has no revision record |
| `environment.index.requested_revision` | The `--revision` passed to `update-index`. `null` means the latest commit was downloaded |
| `query` | The query, in the same form as `valid_query.json` |
| `results.rows` | Number of rows in `query_results.csv` |
| `results.by_collection` | Row counts per collection and modality |
| `results.complete` | `false` when `--keep-going` wrote a partial result |
| `results.failed_collections` | Each failed collection and its error. Empty when `complete` is `true` |

### `valid_query.json`

The query, in a form `imgnet query -i` can run again:

```json
--8<-- "docs/usage/examples/valid_query.json"
```

The `index` key records the index the query ran against. `imgnet query -i`
ignores it and runs against your current index, so check that the commits
match if you need the same rows.

## Download output

`imgnet download -o <DIR>` writes to `<DIR>`. Without `-o`, it creates
`imgnet_output_<YYYYMMDD_HHMMSS>` in the current directory. This is the
layout after `imgnet download -p` for one 4D-Lung sample:

```text
imgnet_output_YYYYMMDD_HHMMSS/
├── srcdata/                               # downloaded files, as published
│   ├── .imgtools/                         # med-imagetools crawl cache (with -p)
│   └── 4D-Lung/
│       └── 119_HM10395/                   # patient
│           └── <StudyInstanceUID>/
│               ├── CT_<SeriesInstanceUID>/
│               │   └── *.dcm
│               └── RTSTRUCT_<SeriesInstanceUID>/
│                   └── *.dcm
└── procdata/                              # only with -p
    ├── provenance.json                    # how this folder was made
    └── 4D-Lung/
        ├── 4D-Lung_index.csv              # med-imagetools output index
        ├── 4D-Lung_index-simple.csv
        ├── 4D-Lung_successful_<timestamp>.json
        └── 0000__119_HM10395/             # sample
            ├── CT_33969935/
            │   └── CT.nii.gz
            └── RTSTRUCT_62947.60/
                ├── ROI__[Carina_c90].nii.gz
                ├── ROI__[LN2_c90].nii.gz
                ├── ROI__[LN_c90].nii.gz
                ├── ROI__[Tumor_c90].nii.gz
                └── ROI__[Vertebra_c90].nii.gz
```

Everything under `procdata/<Collection>/` and `srcdata/.imgtools/` is
written by med-imagetools; see its
[documentation](https://bhklab.github.io/med-imagetools) for the file
formats. NIfTI collections are downloaded into `srcdata/` and aren't
converted. `--delete-srcdata` removes each DICOM collection's `srcdata/`
folder, and `srcdata/.imgtools/`, after the collection has been
converted.

### `procdata/provenance.json`

Written by `imgnet download -p`. Example from the run above:

```json
--8<-- "docs/usage/examples/provenance.json"
```

| Field | Meaning |
|---|---|
| `created_at` | When the run started (UTC) |
| `updated_at` | When the file was last rewritten (after each collection) |
| `environment` | The same information as `imgnet info --json`, including the med-imagetools version |
| `manifest` | Absolute path of the `query_results.csv` the run used |
| `autopipeline.class` | The med-imagetools class that did the conversion |
| `autopipeline.explicit_arguments` | The arguments the client sets. Everything else is at its default |
| `autopipeline.effective_defaults` | The default value of every other argument in the installed med-imagetools, as text |
| `collections.<name>.status` | `running` while in progress, then `completed` or `failed`. NIfTI collections are `skipped (NIfTI collections are not processed)` |
| `collections.<name>.error` | The error for a `failed` collection, otherwise `null` |

When a collection fails, the file records it and the command stops with
the error, as it did before this file existed.

## Index revision record

`imgnet update-index` writes `.imgnet_index_revision.json` inside the
`indexed_datasets` folder. Example after
`imgnet update-index --revision a2ef215e876d8c4fcfd327abeb8d916e7d70d522`:

```json
--8<-- "docs/usage/examples/imgnet_index_revision.json"
```

The client reads this file to fill the `index` block in the files above.
Don't edit it by hand. An index copied without it reports its commit as
unknown.
