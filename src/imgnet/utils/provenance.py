"""Record which tools and settings produced a processed download.

``med-imagetools`` stays unpinned. This file is how a later reader can
see which installed version, and which Autopipeline defaults, produced
``procdata``.
"""

from __future__ import annotations

import inspect
import json
import os
from enum import Enum
from pathlib import Path
from typing import TypedDict

from imgnet.collections.revision import utc_timestamp
from imgnet.collections.source import FileType
from imgnet.utils.environment import environment_info

_EXPLICIT_ARGUMENTS = ("input_directory", "output_directory")
_SKIPPED_PARAMETERS = frozenset({"self", *_EXPLICIT_ARGUMENTS})
_NIFTI_STATUS = "skipped (NIfTI collections are not processed)"


class _CollectionRecord(TypedDict, total=False):
    file_type: str
    status: str
    error: str | None


# Functional form so the JSON key can be the reserved name "class".
_AutopipelineRecord = TypedDict(
    "_AutopipelineRecord",
    {
        "class": str,
        "explicit_arguments": list[str],
        "effective_defaults": dict[str, str],
    },
)


class ProvenanceRecord(TypedDict):
    """One ``procdata/provenance.json`` document."""

    created_at: str
    updated_at: str
    environment: dict[str, object]
    manifest: str
    autopipeline: _AutopipelineRecord
    collections: dict[str, _CollectionRecord]


def autopipeline_defaults(pipeline_cls: type) -> dict[str, str]:
    """Defaults of ``pipeline_cls.__init__``, excluding the two explicit args.

    Each default is ``str(default)``. Enum defaults use ``str(default.value)``
    so the file stores the value the pipeline actually applies.
    Parameters with no default are omitted.
    """
    # mypy treats `cls.__init__` on a class object as unsound.
    constructor = pipeline_cls.__init__  # type: ignore[misc]
    signature = inspect.signature(constructor)
    rendered: dict[str, str] = {}

    for name, parameter in signature.parameters.items():
        if name in _SKIPPED_PARAMETERS:
            continue
        if parameter.default is inspect.Parameter.empty:
            continue
        rendered[name] = _render_default(parameter.default)

    return rendered


def _render_default(default: object) -> str:
    if isinstance(default, Enum):
        return str(default.value)
    return str(default)


def new_provenance(
    *,
    index_path: Path,
    manifest_path: Path,
    collections: list[tuple[str, FileType]],
    pipeline_cls: type,
) -> ProvenanceRecord:
    """Build the record written before the first collection is processed.

    DICOM collections start as ``running``. NIfTI collections are already
    ``skipped``, because this client does not process them.
    """
    created_at = utc_timestamp()
    autopipeline: _AutopipelineRecord = {
        "class": "imgtools.autopipeline.Autopipeline",
        "explicit_arguments": list(_EXPLICIT_ARGUMENTS),
        "effective_defaults": autopipeline_defaults(pipeline_cls),
    }
    return {
        "created_at": created_at,
        "updated_at": created_at,
        "environment": environment_info(index_path),
        "manifest": str(Path(manifest_path).resolve()),
        "autopipeline": autopipeline,
        "collections": {
            name: _collection_entry(file_type)
            for name, file_type in collections
        },
    }


def _collection_entry(file_type: FileType) -> _CollectionRecord:
    if file_type is FileType.DICOM:
        return {
            "file_type": file_type.value,
            "status": "running",
            "error": None,
        }
    if file_type is FileType.NIFTI:
        return {
            "file_type": file_type.value,
            "status": _NIFTI_STATUS,
        }

    message = f"Unsupported file type {file_type!r}."
    raise ValueError(message)


def mark_dicom_result(
    record: ProvenanceRecord,
    collection: str,
    error: BaseException | None,
) -> None:
    """Set one DICOM collection to completed or failed, and refresh the time."""
    entry = record["collections"][collection]
    if error is None:
        entry["status"] = "completed"
        entry["error"] = None
    else:
        entry["status"] = "failed"
        entry["error"] = f"{type(error).__name__}: {error}"

    record["updated_at"] = utc_timestamp()


def write_provenance(path: Path, record: ProvenanceRecord) -> None:
    """Atomically replace ``path`` with ``record``.

    Writes ``<name>.tmp`` in the same directory, then ``os.replace``.
    A crash mid-write leaves the previous ``provenance.json`` in place.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")

    # Atomic on one filesystem. Path.replace is the same call, but the
    # file is specified to be published with os.replace.
    os.replace(temporary, destination)  # noqa: PTH105
