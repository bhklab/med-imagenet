# Querying

`imgnet query` selects rows from the index and writes them to
`query_results.csv`, which `imgnet download` reads. This page explains how
a query picks rows, the rule syntax, and what happens when part of a query
fails. For every option, see the [CLI reference](../cli/imgnet.md#query).

!!! note "Example counts"

    Every count on this page comes from index commit `a2ef215e`. To get the
    same numbers, pin that commit; see
    [Reproducibility](reproducibility.md#pin-the-index-version).

## How a query selects rows

The index has one row per DICOM series or NIfTI file. Rows that share a
`SampleID` form a **sample**. For example, a CT series and the RTSTRUCT
drawn on it are two rows of one sample
([how samples are formed](../home/methodology.md#scans-samples-and-annotations)).

A query runs in four steps:

1. `-m` chooses which modalities' rows seed the set of samples. With no
   `-m`, or `-m all`, every modality is used.
2. Each `-r` rule names one modality, such as `CT(...)` or
   `RTSTRUCT(...)`. A sample is kept only if, **for every rule**, at
   least one of its rows of that modality matches.
3. `-c` limits the query to some collections, and `-ft` to DICOM or NIfTI
   collections.
4. The output is **every row of every kept sample**, in all modalities,
   not only the modality a rule names.

Step 4 is why a query with `-m MR` can return SEG rows: the SEG masks
belong to the same samples as the matching MR series.

## Choose modalities

Repeat `-m`, or separate the values with commas. These two commands are
the same query, and both return 6,690 rows (5,890 CT and 800 RTSTRUCT):

```console
imgnet query -c 4D-Lung -m CT -m RTSTRUCT
```

```console
imgnet query -c 4D-Lung -m CT,RTSTRUCT
```

A modality that isn't in the index is an error, and the message suggests
the closest name:

```console
imgnet query -c 4D-Lung -m CTT
```

```text
Error: Unknown modality 'CTT'. Did you mean 'CT'? Known modalities: CR, CT, DX, FUSION, MG, MR, NM, OT, PR, PT, REG, RF, RTDOSE, RTPLAN, RTSTRUCT, RWV, SC, SEG, SR, US, XA
```

A modality that exists in the index but not in the collections you chose
isn't an error. It returns no rows.

## Write rules

A rule has the form `MODALITY(condition)`. A condition compares an index
column with a value, and conditions can be combined with `AND` and `OR`
inside one rule:

```text
MR(BodyPartExamined=="(?i)prostate" OR BodyPartExamined=="(?i)brain")
```

Several `-r` rules are combined with AND. A single rule can't span two
modalities; write one rule per modality instead.

Put each rule in single quotes on the command line, so the shell passes
the parentheses and double quotes through unchanged. Put text values in
double quotes inside the rule. A value that is a single word of letters,
such as `LUNG`, also works without quotes, but anything else (spaces,
digits mixed with letters, `_`, or regular-expression characters such as
`(?i)` and `^`) needs them.

### Operators

| Operator | Matches when | Example |
|---|---|---|
| `==` | the regular expression is found anywhere in the value (Python `re.search`). Case-sensitive. | `MR(BodyPartExamined=="PROSTATE")` |
| `!=` | the regular expression is **not** found in the value | `CT(Manufacturer!="SIEMENS")` |
| `<` `<=` `>` `>=` | the value, read as a number, compares true | `CT(SliceThickness<=3)` |

Details that change results:

- `==` and `!=` don't need to match the whole value: `"LUNG"` also
  matches `"LUNG_CT"`. Anchor with `^` and `$` to match the whole value:
  `"^LUNG$"`.
- Add `(?i)` at the start of the pattern to ignore case:
  `"(?i)prostate"`.
- `==` and `!=` compare a number by its text form, so a `SliceThickness`
  of 3 matches `"3.0"`, not `"3"`. Use `<`, `>` or an anchored pattern
  for numbers.
- For `<`, `<=`, `>` and `>=`, text that holds a number is read as a
  number. Text that doesn't is skipped and doesn't match, and the client
  logs one warning per rule per collection. The value in the rule must be
  a number; `CT(SliceThickness<abc)` is an error.
- A missing or empty value never matches any operator, including `!=`.

!!! warning "Values are raw DICOM strings"

    The index stores tag values as they appear in the source data. They
    aren't harmonised across collections. At `a2ef215e`, `BodyPartExamined`
    has 120 distinct values (108 if case is ignored), and `PatientSex` is
    stored as `m` and `f`, not `M` and `F`. Use `(?i)` when a value's case
    can vary.

## Examples

These are the examples from `imgnet query --help`. Each one runs as
written.

### Tumour-contoured CT series in 4D-Lung

```console
imgnet query -c 4D-Lung -m CT -m RTSTRUCT -r 'RTSTRUCT(ROINames=="Tumor")'
```

1,546 rows: 800 RTSTRUCTs whose ROI names contain `Tumor`, and the 746 CT
series in the same samples.

### Prostate MR, ignoring case

Compare a case-sensitive pattern with a case-insensitive one:

```console
imgnet query -m MR -r 'MR(BodyPartExamined=="PROSTATE")'
```

```console
imgnet query -m MR -r 'MR(BodyPartExamined=="(?i)prostate")'
```

| Pattern | Rows | Collections |
|---|---|---|
| `"PROSTATE"` | 21,725 | 9 |
| `"(?i)prostate"` | 21,805 | 10 |

The extra 80 rows are MedicalDecathalon MR files, whose
`BodyPartExamined` is `Prostate`. Both results include SEG rows from the
same samples (step 4 above).

### Prostate or brain MR, with OR inside one rule

```console
imgnet query -m MR -r 'MR(BodyPartExamined=="(?i)prostate" OR BodyPartExamined=="(?i)brain")'
```

23,238 rows from 18 collections.

### Female patients over 50, with a numeric comparison

```console
imgnet query -m CT -r 'CT(PatientSex=="f" AND PatientAge>50)'
```

48,380 rows, all from Totalsegmentator: 410 CT files and 47,970 SEG
masks. At `a2ef215e`, only Totalsegmentator and TotalsegmentatorMRI have
`PatientAge` and `PatientSex` columns, so demographic rules match nothing
in other collections.

### Two rules, combined with AND

```console
imgnet query -c 4D-Lung -m CT -m RTSTRUCT -r 'CT(SliceThickness<=3)' -r 'RTSTRUCT(ROINames=="Tumor")'
```

1,492 rows (746 CT, 746 RTSTRUCT). A sample is kept only if it has a CT
series with `SliceThickness` of 3 or less **and** an RTSTRUCT with a
`Tumor` contour.

### NIfTI MR files

```console
imgnet query -ft nifti -m MR
```

43,302 rows from 6 NIfTI collections: AMOS, HNTSMRG 2024, LLD-MMRI,
MedicalDecathalon, Prostate158 and TotalsegmentatorMRI.

## When a collection fails

Each collection is queried separately. If one fails, for example because
its index files are damaged, the others still run. By default the command
then prints every failure, writes no result files and exits with a
non-zero status:

```console
imgnet query -c 4D-Lung -c Prostate-3T -m CT,MR
```

```text
Query failed for 1 collection(s):
Prostate-3T: ArrowInvalid: Error creating dataset. Could not read schema from '…/Prostate-3T/parquet/Modality=MR/part-0.parquet'. …
```

To keep the rows from the collections that worked, add `--keep-going`.
The result files are written, the output is labelled as incomplete, and
the command still exits non-zero so scripts notice:

```console
imgnet query -c 4D-Lung -c Prostate-3T -m CT,MR --keep-going
```

```text
query_results/query_results.csv
INCOMPLETE RESULT: Query failed for 1 collection(s):
Prostate-3T: ArrowInvalid: Error creating dataset. …
```

`query_results.meta.json` records the failure, so a partial result can
be recognised later:

```json
"results": {
  "rows": 6636,
  "by_collection": {"4D-Lung": {"CT": 5890, "RTSTRUCT": 746}},
  "complete": false,
  "failed_collections": {"Prostate-3T": "ArrowInvalid: Error creating dataset. …"}
}
```

## Re-run a query

Every query saves `valid_query.json`. Pass it to `-i` to run the same
query again:

```console
imgnet query -i query_results/valid_query.json -o query_results_again
```

The query runs against the index you have now. To get the same rows as
before, the index must be at the same commit; `valid_query.json` records
that commit in its `index` key (see [Output files](outputs.md#valid_queryjson)).
`-i` ignores the `index` key, so files saved by older versions still load.

## See also

- [Errors](errors.md): every query error and how to fix it
- [Python API](python.md): run queries from Python
