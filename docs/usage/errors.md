# Errors

Every error below prints one `Error: ...` line (or a short block) and
exits with status 1. A query that fails this way writes no result files.
The messages are copied from real runs.

## Query errors

### Unknown collection

```text
Error: Unknown collection 'Nope'. Inspect IndexedDatasets.collections for valid names.
Unknown collection '4d-lung'. Did you mean: 4D-Lung?
```

**Cause:** a `-c` value isn't a collection in your index. Names are
case-sensitive. Every unknown name is reported at once, with a suggestion
when one is close.

**Fix:** use the exact name from `imgnet collections summary`.

### Collection is the wrong file type

```text
Error: Collection '4D-Lung' is of type dicom, but query requested nifti.
```

**Cause:** `-ft` asks for one file type, and a `-c` collection is the
other type.

**Fix:** drop `-ft`, or drop that collection. The `File Type` column of
`imgnet collections summary` shows each collection's type.

### Unknown modality

```text
Error: Unknown modality 'CTT'. Did you mean 'CT'? Known modalities: CR, CT, DX, FUSION, MG, MR, NM, OT, PR, PT, REG, RF, RTDOSE, RTPLAN, RTSTRUCT, RWV, SC, SEG, SR, US, XA
```

**Cause:** a `-m` value isn't a modality anywhere in the index.

**Fix:** use one of the listed modalities. A modality that exists in the
index but not in your collections isn't an error; it returns no rows.

### Rule for a modality that isn't in `-m`

```text
Error: Rule RTSTRUCT(ROINames=="Tumor") applies to modality RTSTRUCT, which is not in the requested modalities ['CT']. Add -m RTSTRUCT to include it.
```

**Cause:** each rule filters rows of one modality, so that modality must
be part of the query. Versions before 0.5.0 skipped such a rule silently
and returned unfiltered rows.

**Fix:** add the modality with `-m`, as the message says. Loading an old
`valid_query.json` with `-i` gives the same error if it has this problem.

### Invalid rule

A comparison value that isn't a number:

```text
Error: Invalid rule 'CT(SliceThickness<abc)': Comparison '<' needs a numeric value, got 'abc'.
```

A rule the parser can't read, here a condition with no operator:

```text
Error: Invalid rule 'CT(SliceThickness)': No terminal matches ')' in the current parser context, at line 1 col 18

CT(SliceThickness)
                 ^
Expected one of:
	* OP
```

**Fix:** check the rule against the [rule syntax](querying.md#write-rules).
On the command line, put the whole rule in single quotes.

### A collection failed

```text
Query failed for 1 collection(s):
Prostate-3T: ArrowInvalid: Error creating dataset. Could not read schema from '…/Prostate-3T/parquet/Modality=MR/part-0.parquet'. …
```

**Cause:** reading one collection's index files failed. The other
collections ran, but nothing was written. The example comes from a
deliberately damaged index file.

**Fix:** run `imgnet update-index` to replace a damaged local index. To
keep the rows from the collections that worked, add `--keep-going`; see
[When a collection fails](querying.md#when-a-collection-fails).

## Index and revision errors

### Unknown revision

```text
Error: Unknown index revision 'deadbeef' for bhklab2026/med-image-index.
```

**Cause:** `imgnet update-index --revision` was given a commit, tag or
branch that doesn't exist on Hugging Face. Your local index is unchanged.

**Fix:** copy the full commit hash from the
[index history](https://huggingface.co/datasets/bhklab2026/med-image-index/commits/main).

### Hugging Face can't be reached

```text
Error: Could not reach Hugging Face to resolve index revision 'a2ef215e876d8c4fcfd327abeb8d916e7d70d522' (ConnectError: [Errno 111] Connection refused). No files were changed.
```

**Cause:** no network, a proxy or firewall, or a Hugging Face outage. The
error in parentheses varies. Your local index is unchanged.

**Fix:** retry when the connection works. Queries don't need the network
once the index is downloaded.

### Local index is at another commit (Python)

```text
ValueError: Local index at /home/user/.local/share/med-imagenet/indexed_datasets is at a2ef215e876d8c4fcfd327abeb8d916e7d70d522, not f247215295fe34675380be4aa605fdbe0b88bd11. Run: imgnet update-index --revision f247215295
```

**Cause:** `IndexedDatasets(revision=...)` was called without
`force_download=True`, and the local index is at a different commit. It
doesn't download on its own, so a script can't replace your index by
accident.

**Fix:** run the command in the message, or pass `force_download=True`.

## Python exceptions

In Python, the same problems raise these exceptions:

| Error | Raised by | Exception |
|---|---|---|
| Unknown collection, wrong file type, unknown modality | `ValidQuery.process` | `QueryError` (a `ValueError`) |
| A collection failed | `ValidQuery.process` | `CollectionQueryError` (a `QueryError`) |
| Rule for a modality that isn't in `modalities` | `ValidQuery(...)` | `pydantic.ValidationError` |
| Non-numeric value for `<` `<=` `>` `>=` | `parse_rule_node` | `pydantic.ValidationError` |
| Rule syntax | `parse_rule_node` | `lark.exceptions.UnexpectedInput` |

See [Python API](python.md#handle-errors).
