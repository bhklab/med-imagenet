import json
import shlex
from pathlib import Path
from typing import cast

import click
import pandas as pd
from lark.exceptions import UnexpectedInput
from pydantic import ValidationError

from imgnet.collections.revision import utc_timestamp
from imgnet.collections.source import FileType
from imgnet.collections.store import IndexedDatasets
from imgnet.imgnet import ImgNet
from imgnet.loggers import logger
from imgnet.query import (
    CollectionQueryError,
    QueryError,
    ValidQuery,
    parse_rule_node,
)
from imgnet.utils.environment import environment_info


def _validation_message(exc: ValidationError) -> str:
    """The user's sentence from a ValidationError, without pydantic's dump."""
    errors = exc.errors()
    if not errors:
        return str(exc)
    message = str(errors[0].get("msg", exc))
    prefix = "Value error, "
    if message.startswith(prefix):
        return message[len(prefix) :]
    return message


# Runnable examples. The --input-path replay is documented in the help
# but is not in this list: the parametrised test runs every entry.
QUERY_EXAMPLES: list[tuple[str, list[str]]] = [
    (
        "Tumor-contoured CT series in 4D-Lung",
        [
            "-c",
            "4D-Lung",
            "-m",
            "CT",
            "-m",
            "RTSTRUCT",
            "-r",
            'RTSTRUCT(ROINames=="Tumor")',
        ],
    ),
    (
        "CT and RTSTRUCT in 4D-Lung, comma-separated modality",
        ["-c", "4D-Lung", "-m", "CT,RTSTRUCT"],
    ),
    (
        "Case-insensitive prostate MR",
        ["-m", "MR", "-r", 'MR(BodyPartExamined=="(?i)prostate")'],
    ),
    (
        "Prostate or brain MR, OR inside one modality",
        [
            "-m",
            "MR",
            "-r",
            'MR(BodyPartExamined=="(?i)prostate" OR BodyPartExamined=="(?i)brain")',
        ],
    ),
    (
        "Female patients over 50, numeric comparison and lower-case sex",
        ["-m", "CT", "-r", 'CT(PatientSex=="f" AND PatientAge>50)'],
    ),
    (
        "Two rules are ANDed",
        [
            "-c",
            "4D-Lung",
            "-m",
            "CT",
            "-m",
            "RTSTRUCT",
            "-r",
            "CT(SliceThickness<=3)",
            "-r",
            'RTSTRUCT(ROINames=="Tumor")',
        ],
    ),
    (
        "NIfTI MR files",
        ["-ft", "nifti", "-m", "MR"],
    ),
]

REPLAY_EXAMPLE: tuple[str, list[str]] = (
    "Re-run a previous query",
    ["-i", "./previous_query/valid_query.json"],
)


def _render_examples(examples: list[tuple[str, list[str]]]) -> str:
    """One click no-wrap block per example.

    A blank line ends the ``\\b`` paragraph, so each example needs its own.
    """
    blocks: list[str] = []
    for title, args in examples:
        # Quote for a POSIX shell, so the printed line can be pasted as is.
        command = shlex.join(["imgnet", "query", *args])
        blocks.append(f"\b\n  # {title}\n  {command}")
    return "\n\n".join(blocks)


def _query_help() -> str:
    """Help text. ``\\b`` lines tell click not to rewrap the block that follows."""
    examples = _render_examples([*QUERY_EXAMPLES, REPLAY_EXAMPLE])
    return (
        "Query the index and save the matching rows "
        "(DICOM series and NIfTI files).\n"
        "\n"
        "Results are saved as query_results.csv, which can be piped into "
        "imgnet download. valid_query.json can be reused with --input-path.\n"
        "\n"
        "\b\n"
        "HOW A QUERY WORKS:\n"
        "  1. -m chooses which modalities' rows seed the set of samples.\n"
        "     Comma-separated or repeated. No -m, or -m all, means every modality.\n"
        "  2. Each -r rule names one modality, for example CT(...). A rule\n"
        "     cannot span modalities. AND/OR combine conditions inside a rule.\n"
        "     Multiple -r rules are ANDed.\n"
        "  3. A sample is kept only if, for every rule, at least one of its\n"
        "     rows of that modality matches.\n"
        "  4. The output is every row of every kept sample, all modalities,\n"
        "     not only the rule's modality.\n"
        "  5. == and != are unanchored, case-sensitive regular expressions\n"
        "     (re.search). (?i) makes them case-insensitive; ^...$ anchors\n"
        "     them. Put text values in double quotes; only a single word\n"
        "     of letters may be left unquoted.\n"
        "  6. < <= > >= compare numerically. Text that holds a number is\n"
        "     parsed; non-numeric text does not match.\n"
        "  7. Null or missing columns never match any operator, including !=.\n"
        "  8. A rule whose modality is not in -m is an error. An unknown\n"
        "     modality is an error. If any collection fails, the command exits\n"
        "     non-zero and writes nothing unless --keep-going.\n"
        "  9. Tag values are raw, not harmonised. For example, PatientSex is\n"
        "     m/f, and BodyPartExamined varies in case between collections.\n"
        "\n"
        "\b\n"
        "EXAMPLES:\n"
        "\n"
        f"{examples}\n"
    )


QUERY_HELP = _query_help()


def _by_collection(results: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Row counts per collection and modality. Empty results are ``{}``."""
    if results.empty:
        return {}
    if (
        "Collection" not in results.columns
        or "Modality" not in results.columns
    ):
        return {}

    counts: dict[str, dict[str, int]] = {}
    grouped = results.groupby(["Collection", "Modality"]).size()
    for key, count in grouped.items():
        collection, modality = cast("tuple[object, object]", key)
        modality_counts = counts.setdefault(str(collection), {})
        modality_counts[str(modality)] = int(count)
    return counts


def _failed_collections(
    incomplete: CollectionQueryError | None,
) -> dict[str, str]:
    if incomplete is None:
        return {}
    return {
        name: f"{type(exc).__name__}: {exc}"
        for name, exc in incomplete.errors.items()
    }


def _index_label(store: IndexedDatasets) -> str:
    if store.revision is None:
        return "unknown revision"
    return store.revision.commit_sha[:12]


def _write_query_metadata(
    output_path: Path,
    store: IndexedDatasets,
    valid_query: ValidQuery,
    results: pd.DataFrame,
    incomplete: CollectionQueryError | None,
) -> None:
    """Write the sidecar and the ``index`` key beside the CSV.

    ``index`` is not a field of ``ValidQuery``. ``--input-path`` ignores it.
    """
    environment = environment_info(store.path)
    metadata = {
        "created_at": utc_timestamp(),
        "environment": environment,
        "query": valid_query.model_dump(mode="json"),
        "results": {
            "rows": int(len(results)),
            "by_collection": _by_collection(results),
            "complete": incomplete is None,
            "failed_collections": _failed_collections(incomplete),
        },
    }
    meta_path = output_path / "query_results.meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=False)
        handle.write("\n")

    # The extra key is outside the query schema on purpose.
    query_document = {
        **valid_query.model_dump(mode="json"),
        "index": environment["index"],
    }
    query_path = output_path / "valid_query.json"
    with query_path.open("w", encoding="utf-8") as handle:
        json.dump(query_document, handle, indent=2)
        handle.write("\n")


@click.command(no_args_is_help=True, help=QUERY_HELP)
@click.help_option("--help", "-h")
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(
        exists=False,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
    ),
    default=None,
    help="Directory to save query results (default: ./query_results).",
)
@click.option(
    "--input-path",
    "-i",
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    default=None,
    help="Re-run a previous query by loading a saved valid_query.json file.",
)
@click.option(
    "--collection",
    "-c",
    type=str,
    multiple=True,
    default=None,
    help="Include only files from this dataset collection. Can be specified multiple times. Use 'all' to query every collection.",
)
@click.option(
    "--modality",
    "-m",
    type=str,
    multiple=True,
    default=None,
    help=(
        "Modalities whose rows seed the sample set (e.g. CT, MR, RTSTRUCT). "
        "Comma-separated or repeated. 'all' means every modality."
    ),
)
@click.option(
    "--file-type",
    "-ft",
    type=click.Choice(
        [ft.value for ft in FileType], case_sensitive=False
    ),
    default=None,
    help="Include only files in this format: 'dicom' or 'nifti' (default: both).",
)
@click.option(
    "--rules",
    "-r",
    type=str,
    default=None,
    multiple=True,
    help=(
        "One modality per rule. AND/OR combine conditions inside that rule; "
        "multiple -r rules are ANDed. "
        "Example: -r 'MR(BodyPartExamined==\"(?i)prostate\")' "
        "Example: -r 'CT(PatientSex==\"f\" AND PatientAge>50)' "
        "Example: -r 'RTSTRUCT(ROINames==\"Tumor\")'"
    ),
)
@click.option(
    "--keep-going",
    is_flag=True,
    help=(
        "Write partial results when some collections fail. The result is "
        "incomplete and the command still exits non-zero."
    ),
)


def query(
    output_dir: Path | None,
    input_path: Path | None,
    collection: list[str],
    modality: list[str],
    file_type: str | None,
    rules: list[str] | None,
    keep_going: bool,
) -> None:
    """Query the index and save the matching rows (DICOM series and NIfTI files)."""
    # Validate before creating the output directory so a bad query writes nothing.
    try:
        if input_path:
            with open(input_path, 'rb') as f:
                valid_query = ValidQuery.model_validate_json(f.read())
            logger.info(f"Loaded ValidQuery from {input_path}.")
        else:
            collections = list(collection) if collection else None
            modalities = list(modality) if modality else None
            parsed_rules = None
            if rules:
                parsed_rules = []
                for rule in rules:
                    try:
                        parsed_rules.append(parse_rule_node(rule))
                    except UnexpectedInput as exc:
                        raise click.ClickException(
                            f"Invalid rule {rule!r}: {exc}"
                        ) from None
                    except ValidationError as exc:
                        raise click.ClickException(
                            f"Invalid rule {rule!r}: {_validation_message(exc)}"
                        ) from None

            kwargs: dict[str, object] = {
                "collections": collections,
                "modalities": modalities,
                "rules": parsed_rules,
            }
            if file_type is not None:
                kwargs["file_type"] = file_type.lower()

            valid_query = ValidQuery(**kwargs)  # type: ignore[arg-type]
            logger.info(
                "Generated ValidQuery: \n"
                f"{valid_query.__repr__()}"
            )
    except ValidationError as exc:
        raise click.ClickException(_validation_message(exc)) from None

    if output_dir is not None:
        output_path = Path(output_dir)
    else:
        output_path = Path.cwd() / "query_results"
        logger.warning(f"No output path provided, using: {output_path}")

    store = IndexedDatasets()
    imgnet = ImgNet(output_path, store=store)
    incomplete: CollectionQueryError | None = None
    try:
        results = imgnet.query(valid_query)
    except CollectionQueryError as exc:
        if not keep_going:
            click.echo(str(exc), err=True)
            raise SystemExit(1) from None
        results = exc.partial
        incomplete = exc
    except QueryError as exc:
        raise click.ClickException(str(exc)) from None

    # Created only once there is something to write, so a failed query
    # leaves no empty folder behind.
    output_path.mkdir(exist_ok=True)
    csv_path = output_path / "query_results.csv"
    results.to_csv(csv_path)
    _write_query_metadata(
        output_path, store, valid_query, results, incomplete
    )
    logger.info(
        f"Saved query results to {csv_path} (index @ {_index_label(store)})."
    )

    with open(output_path / "valid_query_schema.json", "w") as handle:
        json.dump(valid_query.model_json_schema(), handle, indent=2)
    logger.info(
        f"Saved json schema to {output_path / 'valid_query_schema.json'}."
    )
    logger.info(f"Saved ValidQuery json to {output_path / 'valid_query.json'}.")

    click.echo(str(csv_path))
    if incomplete is not None:
        click.echo("INCOMPLETE RESULT: " + str(incomplete), err=True)
        raise SystemExit(1)
