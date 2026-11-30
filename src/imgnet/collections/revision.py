"""Local record of which index commit was downloaded.

The file lives in the user's indexed_datasets folder. It is not part of
the Hugging Face index.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, list_repo_commits
from huggingface_hub.errors import (
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from pydantic import BaseModel, ValidationError

from imgnet.loggers import logger

INDEX_REPO_ID = "bhklab2026/med-image-index"
REVISION_FILENAME = ".imgnet_index_revision.json"


class IndexRevision(BaseModel):
    """The commit that was downloaded into a local index folder."""

    repo_id: str
    requested_revision: str | None
    commit_sha: str
    commit_title: str | None
    downloaded_at: str


def utc_timestamp() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_revision(
    revision: str | None, repo_id: str = INDEX_REPO_ID
) -> tuple[str, str | None]:
    """Return ``(full commit sha, commit title)``.

    ``revision`` may be a commit, tag, or branch. ``None`` means the latest
    commit. A missing revision and a missing repository are reported
    separately. Any other failure means Hugging Face could not be reached.
    """
    label = "latest" if revision is None else repr(revision)

    try:
        info = HfApi().dataset_info(repo_id, revision=revision)
    except RevisionNotFoundError as exc:
        message = f"Unknown index revision {revision!r} for {repo_id}."
        raise ValueError(message) from exc
    except RepositoryNotFoundError as exc:
        message = f"Index repository {repo_id} not found or not accessible."
        raise ValueError(message) from exc
    except Exception as exc:  # noqa: BLE001
        # This call only reads from the network, before anything is deleted.
        message = (
            "Could not reach Hugging Face to resolve index revision "
            f"{label} ({type(exc).__name__}: {exc}). "
            "No files were changed."
        )
        raise ValueError(message) from exc

    sha = str(info.sha)
    return sha, _commit_title(repo_id, sha)


def _commit_title(repo_id: str, sha: str) -> str | None:
    """Commit subject, or None when the hub cannot provide one."""
    try:
        commits = list_repo_commits(
            repo_id, repo_type="dataset", revision=sha
        )
    except Exception:  # noqa: BLE001
        # The sha is already known. The title is optional metadata.
        return None

    if not commits:
        return None

    title = commits[0].title
    if title is None:
        return None
    return str(title)


def read_index_revision(path: Path) -> IndexRevision | None:
    """Read ``<path>/.imgnet_index_revision.json``.

    Returns None when the file is missing or unreadable. Never raises and
    never uses the network.
    """
    file_path = Path(path) / REVISION_FILENAME
    if not file_path.is_file():
        return None

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        return IndexRevision.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.warning(
            "Ignoring unreadable index revision file %s: %s",
            file_path,
            exc,
        )
        return None


def write_index_revision(path: Path, record: IndexRevision) -> None:
    """Write the revision record into the indexed_datasets folder."""
    file_path = Path(path) / REVISION_FILENAME
    file_path.write_text(
        record.model_dump_json(indent=2), encoding="utf-8"
    )
