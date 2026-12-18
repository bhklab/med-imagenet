import json
from collections import Counter
from textwrap import fill

import click
from rich import print as rprint
from rich.align import Align
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

_console = Console(force_terminal=True, color_system="truecolor")

from imgnet.collections.store import IndexedDatasets

SAMPLE_NOTE = (
    "Sample: one scan, or one multi-sequence case, with the annotations "
    "linked to it; the unit a query returns. Annotated: samples with at "
    "least one segmentation or RTSTRUCT. Patients: — when the source "
    "publishes no patient IDs."
)


def _count(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def _build_collection_info_payload(
    store: IndexedDatasets, collection: str, *, include_tags: bool
) -> dict:
    col = store.get_collection(collection)
    summ = col.summary
    modalities = summ.get("Modalities", [])
    if not isinstance(modalities, list):
        modalities = [str(modalities)]
    body_parts = summ.get("BodyPartsExamined", [])
    if not isinstance(body_parts, list):
        body_parts = [str(body_parts)]
    counts = col.sample_counts
    payload: dict = {
        "collection": collection,
        "file_type": str(summ["File Type"]),
        "source": str(summ["Source"]),
        "rows": len(col.index),
        "patients": counts["Patients"],
        "samples": counts["Samples"],
        "annotated_samples": counts["AnnotatedSamples"],
        "size_gb": float(summ["Size"]),
        "modalities": modalities,
        "body_parts_examined": body_parts,
        "description": col.description.strip(),
    }
    if include_tags:
        payload["supported_query_tags"] = store.supported_query_tags(collection)
    return payload


def _print_collection_overview(store: IndexedDatasets, collection: str) -> None:
    data = _build_collection_info_payload(
        store, collection, include_tags=False
    )
    table = Table(
        title=f"Collection: {data['collection']}",
        caption=fill(SAMPLE_NOTE, width=100),
    )
    table.add_column("Field", justify="left", style="cyan")
    table.add_column("Value", justify="left")
    table.add_row("File type", data["file_type"])
    table.add_row("Source", data["source"])
    table.add_row("Patients", _count(data["patients"]))
    table.add_row("Samples", _count(data["samples"]))
    table.add_row("Annotated samples", _count(data["annotated_samples"]))
    table.add_row("Size (est.)", f"{data['size_gb']:.2f} GB")
    table.add_row(
        "Modalities",
        ", ".join(data["modalities"]) if data["modalities"] else "—",
    )
    table.add_row(
        "Body parts examined",
        ", ".join(data["body_parts_examined"])
        if data["body_parts_examined"]
        else "—",
    )
    desc = data["description"]
    table.add_row(
        "Description",
        fill(desc, width=88) if desc else "—",
    )
    rprint(table)


def _print_supported_query_tags(store: IndexedDatasets, collection: str) -> None:
    supported_tags = store.supported_query_tags(collection)
    table = Table(title=f"Supported query tags - {collection}")
    table.add_column("Modality", justify="left")
    table.add_column("Tags", justify="left")
    first = True
    for modality, tags in supported_tags.items():
        if not first:
            table.add_row("", "")
        table.add_row(modality, ", ".join(tags))
        first = False
    rprint(table)


def _print_collections_summary(store: IndexedDatasets, update: bool) -> None:
    table = Table(title="Collections Summary", caption=SAMPLE_NOTE)
    table.add_column("Collection", justify="left")
    table.add_column("BodyPartsExamined", justify="left")
    table.add_column("Modalities", justify="left")
    table.add_column("Patients", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("Annotated", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("File Type", justify="left")
    table.add_column("Source", justify="left")
    collection_db = store.summary(update)

    for collection, info in collection_db.items():
        table.add_row(
            collection,
            ", ".join(info["BodyPartsExamined"]),
            ", ".join(info["Modalities"]),
            _count(info.get("Patients")),
            _count(info.get("Samples")),
            _count(info.get("AnnotatedSamples")),
            f"{info['Size']} GB",
            f"{info['File Type']}",
            f"{info['Source']}",
        )

    rprint(table)


def _aggregate_index_stats(collection_db: dict) -> dict:
    """Compute aggregate statistics across all collections.

    ``modality_samples`` adds up each collection's per-modality sample
    counts. Summing a collection's total for every modality it contains
    would count every sample once per modality.
    """
    total_samples = 0
    total_annotated = 0
    total_size = 0.0
    modality_samples: Counter[str] = Counter()
    modality_collections: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    filetype_counts: Counter[str] = Counter()
    source_samples: Counter[str] = Counter()
    filetype_samples: Counter[str] = Counter()

    for _name, info in collection_db.items():
        samples = info.get("Samples", 0)
        total_samples += samples
        total_annotated += info.get("AnnotatedSamples", 0)
        total_size += info.get("Size", 0.0)

        source = info.get("Source", "UNKNOWN")
        source_counts[source] += 1
        source_samples[source] += samples

        ftype = info.get("File Type", "UNKNOWN")
        filetype_counts[ftype] += 1
        filetype_samples[ftype] += samples

        modality_samples.update(info.get("SamplesByModality", {}))
        for mod in info.get("Modalities", []):
            modality_collections[mod] += 1

    return {
        "total_collections": len(collection_db),
        "total_samples": total_samples,
        "total_annotated": total_annotated,
        "total_size": total_size,
        "modality_samples": modality_samples,
        "modality_collections": modality_collections,
        "source_counts": source_counts,
        "source_samples": source_samples,
        "filetype_counts": filetype_counts,
        "filetype_samples": filetype_samples,
    }


_BAR_CHAR = "█"
_BAR_MAX_WIDTH = 30


def _bar(value: int, max_value: int, color: str = "green") -> Text:
    """Render a proportional horizontal bar using block characters."""
    if max_value == 0:
        return Text("")
    width = max(1, round(value / max_value * _BAR_MAX_WIDTH))
    bar = Text(_BAR_CHAR * width, style=color)
    bar.append(f" {value:,}", style="bold")
    return bar


def _distribution_table(
    title: str,
    counter: Counter,
    *,
    color: str = "green",
    top_n: int = 15,
    label_header: str = "Category",
    value_header: str = "Samples",
) -> Table:
    """Build a Rich table with horizontal bar chart rows."""
    table = Table(
        title=title, show_header=True, header_style="bold", expand=False
    )
    table.add_column(label_header, justify="left", style="cyan", min_width=18)
    table.add_column(value_header, justify="left", min_width=38)

    items = counter.most_common(top_n)
    max_val = items[0][1] if items else 1
    for label, count in items:
        table.add_row(label or "(empty)", _bar(count, max_val, color))

    remaining = len(counter) - top_n
    if remaining > 0:
        table.add_row(f"... +{remaining} more", Text("", style="dim"))
    return table


def _render_overview(collection_db: dict) -> None:
    """Render the full index overview to the terminal."""
    stats = _aggregate_index_stats(collection_db)
    out = _console

    header = Table.grid(padding=(0, 4))
    for _ in range(4):
        header.add_column(justify="center")
    header.add_row(
        Text(f"{stats['total_collections']}", style="bold cyan")
        + Text(" collections"),
        Text(f"{stats['total_samples']:,}", style="bold cyan")
        + Text(" samples"),
        Text(f"{stats['total_annotated']:,}", style="bold cyan")
        + Text(" annotated"),
        Text(f"{stats['total_size']:,.1f} GB", style="bold cyan")
        + Text(" total size"),
    )
    out.print(Align.center(Panel(header, title="[bold]Med-ImageNet Index Overview[/bold]")))

    src_table = Table(
        title="Sources", show_header=True, header_style="bold", expand=False
    )
    src_table.add_column("Source", style="cyan")
    src_table.add_column("Collections", justify="right")
    src_table.add_column("Samples", justify="right")
    for src, cnt in stats["source_counts"].most_common():
        src_table.add_row(src, str(cnt), f"{stats['source_samples'][src]:,}")

    ft_table = Table(
        title="File Types",
        show_header=True,
        header_style="bold",
        expand=False,
    )
    ft_table.add_column("Type", style="cyan")
    ft_table.add_column("Collections", justify="right")
    ft_table.add_column("Samples", justify="right")
    for ft, cnt in stats["filetype_counts"].most_common():
        ft_table.add_row(ft, str(cnt), f"{stats['filetype_samples'][ft]:,}")

    out.print(Align.center(Columns([src_table, ft_table], padding=(0, 4))))

    out.print(Align.center(
        _distribution_table(
            "Samples by Scan Modality",
            stats["modality_samples"],
            color="magenta",
            top_n=10,
            label_header="Modality",
        )
    ))

    sorted_by_size = sorted(
        collection_db.items(),
        key=lambda kv: kv[1].get("Size", 0),
        reverse=True,
    )
    size_table = Table(
        title="Largest Collections (by size)",
        show_header=True,
        header_style="bold",
    )
    size_table.add_column("Collection", style="cyan")
    size_table.add_column("Size (GB)", justify="right")
    size_table.add_column("Samples", justify="right")
    size_table.add_column("Modalities", justify="left")
    for name, info in sorted_by_size[:5]:
        size_table.add_row(
            name,
            f"{info.get('Size', 0):,.2f}",
            _count(info.get("Samples")),
            ", ".join(info.get("Modalities", [])) or "—",
        )
    out.print(Align.center(size_table))
    out.print(Align.center(Text(fill(SAMPLE_NOTE, width=100), style="dim")))


@click.group("collections", no_args_is_help=True)
@click.help_option("--help", "-h")
def collections() -> None:
    """Explore datasets available in the ImgNet index.

    Collections are indexed medical imaging datasets that can be searched,
    inspected, and downloaded using ImgNet commands.
    """


@collections.command("summary")
@click.help_option("--help", "-h")
@click.option(
    "--update",
    "-u",
    is_flag=True,
    help="Rebuild the collections summary before generating the overview."
)


def collections_summary(update: bool) -> None:
    """Display a summary of all indexed collections.

    Shows each collection's body parts, modalities, patient, sample and
    annotated-sample counts, size, file format and data source.

    A sample is one scan, or one multi-sequence case, with the annotations
    linked to it: the unit a query returns. Patient counts are shown only
    where the source publishes patient IDs.

    Use --update to rebuild the summary from the collection metadata.
    """
    store = IndexedDatasets()
    _print_collections_summary(store, update)


@collections.command("info")
@click.help_option("--help", "-h")
@click.argument("collection_name", type=str)
@click.option(
    "--tags",
    "-t",
    is_flag=True,
    help="Show metadata fields available for querying, grouped by modality.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output collection metadata as JSON instead of a formatted table.",
)
def collections_info(collection_name: str, tags: bool, as_json: bool) -> None:
    """Display detailed information about an indexed collection.

    Shows metadata such as the data source, file format, patient, sample
    and annotated-sample counts, modalities, body regions, and collection
    description.

    Use --tags to display the metadata fields available for filtering
    when building ImgNet queries.
    """
    store = IndexedDatasets()
    try:
        if as_json:
            payload = _build_collection_info_payload(
                store, collection_name, include_tags=tags
            )
            click.echo(json.dumps(payload, indent=2))
            return
        _print_collection_overview(store, collection_name)
        if tags:
            rprint()
            _print_supported_query_tags(store, collection_name)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@collections.command("overview")
@click.help_option("--help", "-h")
@click.option(
    "--update",
    "-u",
    is_flag=True,
    help="Rebuild the collections summary before generating the overview.",
)
def collections_overview(update: bool) -> None:
    """Display a visual overview of the ImgNet dataset index.

    Shows aggregate statistics across all collections, including:
    number of collections, samples and annotated samples, storage size,
    data sources, file formats, samples per scan modality, and largest
    collections.
    """
    store = IndexedDatasets()
    collection_db = store.summary(update)
    _render_overview(collection_db)
