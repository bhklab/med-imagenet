# Python API

Everything the `imgnet` command does is also available from Python. This
page covers opening the index, running a query and handling errors. For
every class and function, see the [API reference](../reference/imgnet.md).

The printed values come from index commit `a2ef215e`.

## Open the index

```python
from imgnet.collections.store import IndexedDatasets

store = IndexedDatasets()
print(store.revision.commit_sha if store.revision else "unknown")
```

```text
a2ef215e876d8c4fcfd327abeb8d916e7d70d522
```

`IndexedDatasets()` uses the same index as the CLI. It downloads the
index only if the folder doesn't exist yet. Its arguments:

- `path`: an `indexed_datasets` folder to use instead of the default
- `force_download=True`: download again and replace the folder
- `revision`: a commit to download (with `force_download=True`) or to
  require; see [Pin the index version](reproducibility.md#pin-the-index-version)

`store.revision` holds the local
[revision record][imgnet.collections.revision.IndexRevision], or `None`
for a copy that has none.

## Run a query

Build a [`ValidQuery`][imgnet.query.valid_query.ValidQuery] and call
`process`. Rules are parsed from the same text the CLI accepts:

```python
from imgnet.query import ValidQuery, parse_rule_node

query = ValidQuery(
    collections=["4D-Lung"],
    modalities=["CT", "RTSTRUCT"],
    rules=[parse_rule_node('RTSTRUCT(ROINames=="Tumor")')],
)
results = query.process(store)
print(len(results))
print(results.groupby("Modality").size().to_dict())
```

```text
1546
{'CT': 746, 'RTSTRUCT': 800}
```

`results` is a pandas `DataFrame` with the same rows as
`query_results.csv`. The query rules are described in
[Querying](querying.md). `collections`, `modalities` and `rules` can each
be left out, which means "all".

`ImgNet.query(valid_query)` does the same thing, and
`ImgNet.download(results)` downloads a result, as `imgnet download` does
without `-p`.

## Handle errors

A query that can't run raises
[`QueryError`][imgnet.query.valid_query.QueryError], a subclass of
`ValueError`:

```python
from imgnet.query import QueryError

try:
    ValidQuery(collections=["Nope"]).process(store)
except QueryError as exc:
    print(f"QueryError: {exc}")
```

```text
QueryError: Unknown collection 'Nope'. Inspect IndexedDatasets.collections for valid names.
```

When some collections fail and others succeed, `process` raises
[`CollectionQueryError`][imgnet.query.valid_query.CollectionQueryError]
instead of returning a partial result. `errors` maps each failed
collection to its exception, and `partial` holds the rows from the
collections that worked:

```python
from imgnet.query import CollectionQueryError

query = ValidQuery(collections=["4D-Lung", "Prostate-3T"], modalities=["CT", "MR"])
try:
    results = query.process(store)
except CollectionQueryError as exc:
    print(sorted(exc.errors))
    print(len(exc.partial))
```

This output comes from an index with a damaged Prostate-3T file:

```text
['Prostate-3T']
6636
```

Two problems are caught before `process` runs: a rule for a modality
that isn't in `modalities` raises `pydantic.ValidationError` when the
`ValidQuery` is built, and a rule that can't be parsed raises an error
from `parse_rule_node`. The table at the end of [Errors](errors.md#python-exceptions)
lists each case.

## Record the environment

[`environment_info`][imgnet.utils.environment.environment_info] returns
the dictionary that `imgnet info --json` prints, for your own provenance
files:

```python
from imgnet.utils.environment import environment_info

info = environment_info(store.path)
print(info["med-imagetools"], info["index"]["commit_sha"])
```

```text
2.16.0 a2ef215e876d8c4fcfd327abeb8d916e7d70d522
```
