"""Versions of the client, its dependencies, and the local index.

This stays free of query-specific fields so later provenance output can
reuse it. It reads the revision file and never downloads the index.
"""

import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from imgnet.collections.revision import read_index_revision
from imgnet.loggers import logger
from imgnet.utils.idc import get_idc_client


def package_version(name: str) -> str | None:
    """Installed distribution version, or None when it is not installed."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def idc_data_version() -> str | None:
    """IDC data release used by the installed idc-index.

    Returns None if the client cannot be created or the version cannot be
    read. This must never raise.
    """
    try:
        value = get_idc_client().get_idc_version()
    except Exception as exc:  # noqa: BLE001
        logger.debug("IDC data version unavailable: %s", exc)
        return None

    if value is None:
        return None
    return str(value)


def _index_block(index_path: Path) -> dict[str, str | None]:
    """Revision fields for ``index_path``. Missing records are all None."""
    record = read_index_revision(index_path)
    if record is None:
        return {
            "path": str(index_path),
            "repo_id": None,
            "commit_sha": None,
            "commit_title": None,
            "downloaded_at": None,
            "requested_revision": None,
        }

    return {
        "path": str(index_path),
        "repo_id": record.repo_id,
        "commit_sha": record.commit_sha,
        "commit_title": record.commit_title,
        "downloaded_at": record.downloaded_at,
        "requested_revision": record.requested_revision,
    }


def environment_info(index_path: Path) -> dict[str, object]:
    """Client, dependency, IDC, and local-index versions.

    ``index_path`` is the indexed_datasets folder. A missing revision file
    leaves the index commit fields as None and does not contact the network.
    """
    return {
        "imgnet": package_version("med-imagenet"),
        "python": platform.python_version(),
        "med-imagetools": package_version("med-imagetools"),
        "idc-index": package_version("idc-index"),
        "idc_data_version": idc_data_version(),
        "index": _index_block(index_path),
    }
