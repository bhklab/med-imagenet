"""Build the checked-in query fixture from a local index checkout.

Usage:
    pixi run -e test python tests/fixtures/build_fixture_index.py \\
        <source indexed_datasets dir>

``<source indexed_datasets dir>`` is the directory that contains the
collection folders (``4D-Lung/parquet``, ...). For the ``a2ef215e87``
snapshot that is::

    $HOME/imgnet-index-a2ef215e/indexed_datasets/indexed_datasets

Full collections are copied byte-for-byte. Totalsegmentator is trimmed
with pyarrow so its schema stays intact. The script rewrites
``tests/fixtures/index`` on every run.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SOURCE_REPO = "bhklab2026/med-image-index"
SOURCE_REVISION = "a2ef215e87"

# Copied in full. source.json is included only when the source has one.
FULL_COLLECTIONS = (
    "4D-Lung",
    "PROSTATE-DIAGNOSIS",
    "MedicalDecathalon",
    "Prostate158",
)

TRIMMED_COLLECTION = "Totalsegmentator"

# First N sorted SampleIDs, extended if that prefix misses a quota.
TARGET_SAMPLE_COUNT = 20
MIN_FEMALE_OVER_50 = 3
MIN_MALE = 3
MIN_AGE_AT_MOST_50 = 3

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "index"
INDEX_OUT = FIXTURE_ROOT / "indexed_datasets"


def _require_collection(source: Path, name: str) -> Path:
    collection = source / name
    parquet = collection / "parquet"
    if not parquet.is_dir():
        hint = ""
        nested = source / "indexed_datasets" / name / "parquet"
        if nested.is_dir():
            hint = (
                " Collections were found one level down, in "
                f"{source / 'indexed_datasets'}."
            )
        msg = (
            f"Collection {name!r} has no parquet directory at {parquet}."
            f"{hint}"
        )
        raise SystemExit(msg)
    return collection


def _copy_full(source_collection: Path, dest_collection: Path) -> None:
    """Copy parquet files and source.json without rewriting them."""
    shutil.copytree(source_collection / "parquet", dest_collection / "parquet")
    source_json = source_collection / "source.json"
    if source_json.is_file():
        shutil.copy2(source_json, dest_collection / "source.json")


def _read_physical_table(part: Path) -> pa.Table:
    """Read one partition using the columns actually stored in the file.

    ``read_table`` reattaches ``Modality`` from pandas metadata. That column
    is not stored: it is the hive partition. Writing the reattached column
    makes it a dictionary, which then will not merge with the hive key
    (a string) when a query reads more than one modality.
    """
    parquet_file = pq.ParquetFile(part)
    table = pq.read_table(part)
    physical = [
        name
        for name in parquet_file.schema_arrow.names
        if name in table.column_names
    ]
    return table.select(physical)


def _partition_tables(collection: Path) -> list[tuple[str, pa.Table]]:
    """Read every Hive partition. Order is the sorted modality directory name."""
    tables: list[tuple[str, pa.Table]] = []
    for part in sorted((collection / "parquet").glob("Modality=*/part-0.parquet")):
        modality = part.parent.name.split("=", 1)[1]
        tables.append((modality, _read_physical_table(part)))
    if not tables:
        msg = f"No part-0.parquet files under {collection / 'parquet'}"
        raise SystemExit(msg)
    return tables


def _sample_flags(tables: list[pa.Table]) -> dict[str, dict[str, bool]]:
    """Per-SampleID flags used by the trim quotas.

    A sample counts toward a quota when any of its rows qualifies.
    ``f`` with ``PatientAge > 50`` must be the same row, so a male row
    and a separate age do not combine into a female-over-50 sample.
    """
    flags: dict[str, dict[str, bool]] = {}
    for table in tables:
        sample_ids = table.column("SampleID").to_pylist()
        sexes = table.column("PatientSex").to_pylist()
        ages = table.column("PatientAge").to_pylist()
        for sample_id, sex, age in zip(sample_ids, sexes, ages, strict=True):
            record = flags.setdefault(
                sample_id,
                {"female_over_50": False, "male": False, "age_at_most_50": False},
            )
            if sex == "m":
                record["male"] = True
            if age is not None and age <= 50:
                record["age_at_most_50"] = True
            if sex == "f" and age is not None and age > 50:
                record["female_over_50"] = True
    return flags


def _select_sample_ids(tables: list[pa.Table]) -> list[str]:
    """Sorted SampleID prefix that meets the sex and age quotas.

    Walk SampleIDs in sorted order. Keep at least
    ``TARGET_SAMPLE_COUNT``. If that prefix is short of a quota, keep
    walking. The result is deterministic for a given source file.
    """
    flags = _sample_flags(tables)
    chosen: list[str] = []
    female_over_50 = 0
    male = 0
    age_at_most_50 = 0

    for sample_id in sorted(flags):
        record = flags[sample_id]
        chosen.append(sample_id)
        female_over_50 += int(record["female_over_50"])
        male += int(record["male"])
        age_at_most_50 += int(record["age_at_most_50"])

        quotas_met = (
            female_over_50 >= MIN_FEMALE_OVER_50
            and male >= MIN_MALE
            and age_at_most_50 >= MIN_AGE_AT_MOST_50
        )
        if len(chosen) >= TARGET_SAMPLE_COUNT and quotas_met:
            return chosen

    msg = (
        "Totalsegmentator trim did not meet its quotas: "
        f"kept {len(chosen)} samples, "
        f"f with PatientAge>50: {female_over_50}, "
        f"m: {male}, "
        f"PatientAge<=50: {age_at_most_50}."
    )
    raise SystemExit(msg)


def _write_trimmed(
    source_collection: Path,
    dest_collection: Path,
    sample_ids: list[str],
) -> None:
    """Filter each partition with pyarrow and write the original schema."""
    keep = pa.array(sample_ids)
    for modality, table in _partition_tables(source_collection):
        mask = pc.is_in(table.column("SampleID"), value_set=keep)
        filtered = table.filter(mask)
        dest = dest_collection / "parquet" / f"Modality={modality}"
        dest.mkdir(parents=True, exist_ok=True)
        # write_table keeps the table schema, including the Modality column.
        pq.write_table(filtered, dest / "part-0.parquet")

    source_json = source_collection / "source.json"
    if source_json.is_file():
        shutil.copy2(source_json, dest_collection / "source.json")


def _row_counts(collection: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for modality, table in _partition_tables(collection):
        counts[modality] = table.num_rows
    return counts


def _write_info(
    *,
    how: dict[str, str],
    kept_sample_ids: list[str],
    counts: dict[str, dict[str, int]],
) -> None:
    lines = [
        "# Query fixture index",
        "",
        "Generated by `tests/fixtures/build_fixture_index.py`. Do not edit by hand.",
        "",
        "## Source",
        "",
        f"- Repository: `{SOURCE_REPO}`",
        f"- Revision: `{SOURCE_REVISION}`",
        "",
        "## Collections",
        "",
    ]
    for name, description in how.items():
        lines.append(f"- `{name}`: {description}")

    lines.extend(
        [
            "",
            "## Totalsegmentator trim",
            "",
            "SampleIDs are sorted. The kept set is the shortest prefix of that",
            f"order that contains at least {TARGET_SAMPLE_COUNT} samples and all of:",
            "",
            f"- at least {MIN_FEMALE_OVER_50} samples with a row `PatientSex == \"f\"` and `PatientAge > 50`",
            f"- at least {MIN_MALE} samples with a row `PatientSex == \"m\"`",
            f"- at least {MIN_AGE_AT_MOST_50} samples with a row `PatientAge <= 50`",
            "",
            "Every CT and SEG row for those samples is kept. The filter is",
            "`pyarrow.compute.is_in` on the physical columns from",
            "`pyarrow.parquet.read_table` (the `Modality` column that `read_table`",
            "reattaches from pandas metadata is dropped; it is not stored in the",
            "source files). Written with `pyarrow.parquet.write_table`.",
            "",
            "### Kept SampleIDs",
            "",
        ]
    )
    for sample_id in kept_sample_ids:
        lines.append(f"- `{sample_id}`")

    lines.extend(["", "## Row counts", ""])
    for name, modalities in counts.items():
        parts = ", ".join(
            f"{modality} {n}" for modality, n in sorted(modalities.items())
        )
        lines.append(f"- `{name}`: {parts}")
    lines.append("")

    (FIXTURE_ROOT / "FIXTURE_INFO.md").write_text("\n".join(lines), encoding="utf-8")


def build(source: Path) -> None:
    source = source.resolve()
    if not source.is_dir():
        msg = f"Source directory does not exist: {source}"
        raise SystemExit(msg)

    if INDEX_OUT.exists():
        shutil.rmtree(INDEX_OUT)
    INDEX_OUT.mkdir(parents=True)

    how: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}

    for name in FULL_COLLECTIONS:
        source_collection = _require_collection(source, name)
        dest_collection = INDEX_OUT / name
        _copy_full(source_collection, dest_collection)
        has_source = (dest_collection / "source.json").is_file()
        how[name] = "full copy" + (" + source.json" if has_source else "")
        counts[name] = _row_counts(dest_collection)

    source_total = _require_collection(source, TRIMMED_COLLECTION)
    tables = [table for _, table in _partition_tables(source_total)]
    kept = _select_sample_ids(tables)
    dest_total = INDEX_OUT / TRIMMED_COLLECTION
    _write_trimmed(source_total, dest_total, kept)
    how[TRIMMED_COLLECTION] = (
        f"trimmed to {len(kept)} SampleIDs + source.json"
    )
    counts[TRIMMED_COLLECTION] = _row_counts(dest_total)

    _write_info(how=how, kept_sample_ids=kept, counts=counts)
    print(f"Wrote {FIXTURE_ROOT}")
    for name, modalities in counts.items():
        print(name, modalities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Directory containing <Collection>/parquet (the inner indexed_datasets).",
    )
    args = parser.parse_args()
    build(args.source)


if __name__ == "__main__":
    main()
