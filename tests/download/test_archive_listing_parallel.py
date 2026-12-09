"""Downloaders list several archives concurrently."""

from __future__ import annotations

import threading
import time

import pytest

from imgnet.download.archive_listing import ArchiveListJob, list_archives_parallel
from imgnet.utils.archive import RemoteArchive


def test_parallel_listing_runs_several_archives_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMGNET_ARCHIVE_LIST_WORKERS", "2")
    monkeypatch.setenv("IMGNET_ARCHIVE_LISTING_CACHE", "0")

    lock = threading.Lock()
    active = 0
    peak = 0

    def slow_list(self: RemoteArchive) -> list[str]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return [f"{self.name}/inside.txt"]

    monkeypatch.setattr(RemoteArchive, "_list_members", slow_list)

    jobs = [
        ArchiveListJob(
            url=f"https://example.test/archive{i}.tar",
            extension=".tar",
            name=f"archive{i}.tar",
        )
        for i in range(4)
    ]
    lists = list_archives_parallel(jobs)
    assert lists == [[f"archive{i}.tar/inside.txt"] for i in range(4)]
    assert peak >= 2