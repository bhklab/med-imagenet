from pathlib import Path

import click

from imgnet.collections.store import IndexedDatasets


@click.command(
    no_args_is_help=False,
    epilog="""
    Examples:

    Update the default ImgNet index:

        imgnet update-index

    Update an index stored at a custom location:

        imgnet update-index --path /custom/indexed_datasets

    Download one commit:

        imgnet update-index --revision a2ef215e876d8c4fcfd327abeb8d916e7d70d522
    """
)
@click.option(
    "--path",
    "-p",
    "path_option",
    type=click.Path(path_type=Path, resolve_path=True),
    default=None,
    help=(
        "Path where the ImgNet indexed datasets will be stored. "
        "Defaults to $IMGNET_INDEX_DIR/indexed_datasets or the platform "
        "user data directory if the environment variable is not set."
    ),
)
@click.option(
    "--revision",
    "-r",
    default=None,
    help=(
        "Index commit hash or tag to download (default: latest). "
        "Branch names also work but are not reproducible; prefer a commit hash."
    ),
)
def update_index(
    path_option: Path | None,
    revision: str | None,
) -> None:
    """Download and update the local ImgNet dataset index.

    The index contains metadata describing available imaging collections,
    including information required for searching and downloading datasets.

    By default, the index is stored in the ImgNet user data directory.
    Use --path to store or update the index in a custom location.
    ``--revision`` selects a commit or tag. The default is the latest commit.
    """
    try:
        store = IndexedDatasets(
            path=path_option, force_download=True, revision=revision
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None

    record = store.revision
    if record is None:
        message = "Index download did not record a revision."
        raise click.ClickException(message)

    click.echo(
        f"Index updated to {record.commit_sha} ({record.commit_title}) "
        f"at {store.path}"
    )