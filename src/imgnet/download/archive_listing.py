"""List several remote archives concurrently."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from imgnet.utils.archive import RemoteArchive


def archive_list_workers() -> int:
    raw = os.environ.get("IMGNET_ARCHIVE_LIST_WORKERS", "4").strip()
    try:
        workers = int(raw)
    except ValueError:
        workers = 4
    return max(1, workers)


@dataclass(frozen=True)
class ArchiveListJob:
    url: str
    extension: str
    name: str | None = None
    listing_revision: str | None = None
    parts: list[str] | None = None


def _list_one(job: ArchiveListJob) -> list[str]:
    archive = RemoteArchive(
        job.url,
        job.extension,
        name=job.name,
        listing_revision=job.listing_revision,
        parts=job.parts,
    )
    return archive.members


def list_archives_parallel(jobs: list[ArchiveListJob]) -> list[list[str]]:
    """Return inner member paths in the same order as ``jobs``."""
    if not jobs:
        return []

    workers = min(archive_list_workers(), len(jobs))
    if workers == 1:
        return [_list_one(job) for job in jobs]

    results: list[list[str] | None] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_index = {
            pool.submit(_list_one, job): index
            for index, job in enumerate(jobs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            results[index] = future.result()
    return [members if members is not None else [] for members in results]
