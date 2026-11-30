"""Print the client, index, and IDC versions without downloading."""

import json
from pathlib import Path

import click

from imgnet.collections.revision import INDEX_REPO_ID
from imgnet.collections.utils import _default_indexed_datasets_path
from imgnet.utils.environment import environment_info


def _line(label: str, value: str) -> str:
    return f"{label:<20}{value}"


def _display(value: object) -> str:
    if value is None or value == "":
        return "unavailable"
    return str(value)


def _echo_human(details: dict[str, object]) -> None:
    index = details["index"]
    if not isinstance(index, dict):
        message = "Index version information is missing."
        raise click.ClickException(message)

    index_path = Path(str(index["path"]))
    click.echo(_line("imgnet", _display(details["imgnet"])))
    click.echo(_line("Python", _display(details["python"])))
    click.echo(_line("med-imagetools", _display(details["med-imagetools"])))
    click.echo(_line("idc-index", _display(details["idc-index"])))

    idc_version = details["idc_data_version"]
    if idc_version is None:
        click.echo("IDC data version: unavailable")
    else:
        click.echo(_line("IDC data version", str(idc_version)))

    repo_id = index["repo_id"] or INDEX_REPO_ID
    click.echo(_line("Index repo", str(repo_id)))
    click.echo(_line("Index path", str(index_path)))

    # IndexedDatasets would download a missing folder. This command only
    # reads the revision file, so a missing folder stays missing.
    if not index_path.exists():
        click.echo(
            "Index commit: not downloaded (run 'imgnet update-index')"
        )
        return

    commit_sha = index["commit_sha"]
    if not commit_sha:
        click.echo(
            "Index commit: unknown (no revision record at "
            f"{index_path}; run 'imgnet update-index' to record it)"
        )
        return

    shown = str(commit_sha)
    title = index["commit_title"]
    if title:
        shown = f"{shown} ({title})"
    click.echo(_line("Index commit", shown))
    click.echo(_line("Index downloaded", _display(index["downloaded_at"])))


@click.command()
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the same information as JSON.",
)
def info(as_json: bool) -> None:
    """Show imgnet, index, med-imagetools, idc-index, and IDC data versions.

    Reads the local revision file only. Does not download the index.
    """
    path = _default_indexed_datasets_path()
    details = environment_info(path)
    if as_json:
        click.echo(json.dumps(details, indent=2))
        return
    _echo_human(details)
