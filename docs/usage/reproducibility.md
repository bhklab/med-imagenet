# Reproducibility

The index on Hugging Face changes as collections are added and fixed, so
the same query can return different rows later. This page shows how to
pin the index to one commit, check which version you have, and find out
afterwards how a result or a processed output was made.

## Pin the index version

`imgnet update-index` with no options downloads the latest index. To
download one fixed commit instead:

=== "CLI"

    ```console
    imgnet update-index --revision <COMMIT_SHA>
    ```

=== "Python"

    ```python
    from imgnet.collections.store import IndexedDatasets

    IndexedDatasets(force_download=True, revision="<COMMIT_SHA>")
    ```

Replace the following:

- `<COMMIT_SHA>`: the commit hash of the index version you want, for
  example `a2ef215e876d8c4fcfd327abeb8d916e7d70d522`. The commits are
  listed on the
  [index's history page](https://huggingface.co/datasets/bhklab2026/med-image-index/commits/main).

When the download finishes, the command prints the commit it installed:

```text
Index updated to a2ef215e876d8c4fcfd327abeb8d916e7d70d522 (fix: CancerVerse index file structure) at /home/user/.local/share/med-imagenet/indexed_datasets
```

Every later query uses that local copy and records its commit. There's no
`--revision` option on `imgnet query`: pin the index once, then query.

!!! warning "Use a commit hash"

    `--revision` also accepts branch names, but a branch moves when new
    commits are added, so it doesn't pin anything. Only a commit hash
    gives the same index every time. The index has no release tags yet.

`imgnet update-index` checks the revision with Hugging Face before it
touches your local copy. A revision that doesn't exist, or a network
error, stops the command and leaves the existing index in place (see
[Errors](errors.md#index-and-revision-errors)).

!!! warning "`update-index` replaces the folder"

    `imgnet update-index` deletes the index folder and downloads a new
    one. Don't point `--path` at your only copy of an index.

In Python, `IndexedDatasets(revision=...)` without `force_download=True`
doesn't download anything. If the local copy is at another commit, it
raises a `ValueError` that tells you the command to run.

## Check which version you have

`imgnet info` prints the client version, the versions of the libraries it
uses, and the commit of your local index. It reads local files only and
doesn't download the index.

```console
imgnet info
```

```text
--8<-- "docs/usage/examples/imgnet_info.txt"
```

For scripts, `--json` prints the same information as JSON:

```console
imgnet info --json
```

```json
--8<-- "docs/usage/examples/imgnet_info.json"
```

Include this output when you report a problem or describe a dataset in a
paper.

## Use a local copy of the index

To use an index that isn't in the default location, such as a copy kept
alongside a project, set `IMGNET_INDEX_DIR` to the folder that contains
`indexed_datasets/`:

```console
export IMGNET_INDEX_DIR=<SNAPSHOT_DIR>
imgnet info
```

Replace the following:

- `<SNAPSHOT_DIR>`: a folder laid out as
  `<SNAPSHOT_DIR>/indexed_datasets/<Collection>/...`.

The client knows a copy's commit only if `imgnet update-index` (or
`IndexedDatasets(force_download=True)`) downloaded it, because that is
what writes the `.imgnet_index_revision.json` record. For a copy made any
other way, `imgnet info` and every query output report the commit as
unknown:

```text
Index commit: unknown (no revision record at <SNAPSHOT_DIR>/indexed_datasets; run 'imgnet update-index' to record it)
```

A citable, archived copy of the index will be linked here:
`DOI: <to be assigned>`.

## What is recorded where

| File | Written by | Records |
|---|---|---|
| `indexed_datasets/.imgnet_index_revision.json` | `imgnet update-index` | The commit that was downloaded, what was asked for, and when |
| `query_results.meta.json` | every `imgnet query` that writes results | Index commit, library versions, the query, and row counts. `complete` is `false` for a `--keep-going` partial result |
| `valid_query.json` (`index` key) | every `imgnet query` that writes results | The query, plus the same index block |
| `procdata/provenance.json` | `imgnet download -p` | Library versions, index commit, the `Autopipeline` settings used, and each collection's status |

[Output files](outputs.md) has a full example of each file.

## Record how outputs were made

`imgnet download -p` converts DICOM to NIfTI with the `Autopipeline` of
[med-imagetools](https://github.com/bhklab/med-imagetools) at its default
settings. This page doesn't describe what the conversion does; see the
med-imagetools [documentation](https://bhklab.github.io/med-imagetools)
and paper[^imgtools].

med-imagetools isn't pinned to one version: Med-ImageNet accepts any 2.x
release, and different releases can produce different NIfTI files from the
same DICOM. So `-p` writes `procdata/provenance.json`, which records:

- the med-imagetools version that was installed
- the arguments the client passed to `Autopipeline` (`input_directory` and
  `output_directory`), and the defaults of every other argument
- the index commit and the other library versions, as in `imgnet info`
- each collection's status: `completed`, `failed` with the error, or
  `skipped` for NIfTI collections, which aren't converted

The file is written before the first collection is processed and
rewritten after each one, so a run that stops halfway still leaves a
record. A new `-p` run in the same folder replaces it.

To reproduce a processed dataset, install the med-imagetools version from
`provenance.json`, pin the index to the recorded commit, and re-run the
query from `valid_query.json`.

[^imgtools]: Kim S, Kazmierski M, Qu K, et al. Med-ImageTools: An
    open-source Python package for robust data processing pipelines and
    curating medical imaging data [version 3; peer review: 2 approved].
    *F1000Research* 2025, 12:118.
    [doi:10.12688/f1000research.127142.3](https://doi.org/10.12688/f1000research.127142.3)
