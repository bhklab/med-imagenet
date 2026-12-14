"""Split zip parts are one archive. HTTP is fsspec over local files, not the network."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

from imgnet.download.downloaders import ZenodoDownloader
from imgnet.utils.remote import (
    RemoteArchive,
    is_split_zip_volume,
    split_zip_groups,
)


def test_split_zip_groups_order_parts_and_ignore_a_lone_zip() -> None:
    groups = split_zip_groups(
        [
            "scan.z02",
            "notes.txt",
            "scan.zip",
            "scan.z01",
            "other.zip",
            "nested/scan.Z01",
            "nested/scan.zip",
        ]
    )
    assert groups == {
        "scan.zip": ["scan.z01", "scan.z02", "scan.zip"],
        "nested/scan.zip": ["nested/scan.Z01", "nested/scan.zip"],
    }
    assert is_split_zip_volume("scan.z01")
    assert not is_split_zip_volume("scan.zip")
    assert not RemoteArchive.is_supported_archive("scan.z01")


def test_split_zip_groups_dot_numbered_volumes() -> None:
    groups = split_zip_groups(
        [
            "SD-Tooth.zip.015",
            "SD-Tooth.zip.001",
            "SD-Tooth.zip.002",
            "readme.txt",
        ]
    )
    assert groups == {
        "SD-Tooth.zip": [
            "SD-Tooth.zip.001",
            "SD-Tooth.zip.002",
            "SD-Tooth.zip.015",
        ]
    }
    assert is_split_zip_volume("SD-Tooth.zip.001")
    assert not is_split_zip_volume("SD-Tooth.zip")


class _Ranged:
    """File that records each read's offset, the way an HTTP range read does."""

    def __init__(self, path: Path) -> None:
        self._handle = path.open("rb")
        self.reads: list[tuple[int, int]] = []

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._handle.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        pos = self._handle.tell()
        data = self._handle.read(size)
        self.reads.append((pos, len(data)))
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._handle.tell()

    def close(self) -> None:
        self._handle.close()


def _write_split_zip(directory: Path) -> tuple[list[Path], dict[str, bytes]]:
    payload = {
        "span.bin": b"S" * 70_000,
        "tail.bin": b"T" * 20_000,
        "nested/n.nii.gz": b"N" * 1000,
    }
    for name, data in payload.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    subprocess.run(
        [
            "zip",
            "-0",
            "-s",
            "64k",
            "-r",
            "scan.zip",
            "span.bin",
            "tail.bin",
            "nested",
        ],
        cwd=directory,
        check=True,
        capture_output=True,
    )
    parts = [directory / "scan.z01", directory / "scan.zip"]
    assert all(part.exists() for part in parts)
    return parts, payload


def test_split_zip_lists_and_extracts_across_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts, payload = _write_split_zip(tmp_path)
    opened: list[_Ranged] = []

    def fake_open(url: str, mode: str = "rb", **kwargs: object) -> object:
        path = Path(unquote(urlparse(url).path))

        class _Opener:
            def open(self) -> io.BufferedIOBase:
                handle = _Ranged(path)
                opened.append(handle)
                return handle  # type: ignore[return-value]

        return _Opener()

    monkeypatch.setattr("imgnet.utils.remote.archive.fsspec.open", fake_open)

    urls = [part.resolve().as_uri() for part in parts]
    archive = RemoteArchive(urls[-1], ".zip", name="scan.zip", parts=urls)
    assert archive.members == ["span.bin", "tail.bin", "nested/n.nii.gz"]

    # The central directory is at the end of the last part, not byte 0.
    last_part_reads = opened[-1].reads
    assert any(offset > 0 for offset, _size in last_part_reads)

    destination = tmp_path / "out"
    extracted = archive.extract(
        ["scan/span.bin", "scan/tail.bin", "scan/nested/n.nii.gz"],
        destination,
    )
    assert extracted == [
        "scan/span.bin",
        "scan/tail.bin",
        "scan/nested/n.nii.gz",
    ]
    assert (destination / "scan/span.bin").read_bytes() == payload["span.bin"]
    assert (destination / "scan/tail.bin").read_bytes() == payload["tail.bin"]
    assert (destination / "scan/nested/n.nii.gz").read_bytes() == payload[
        "nested/n.nii.gz"
    ]


def test_zenodo_lists_a_split_zip_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts, _payload = _write_split_zip(tmp_path)
    urls = {part.name: part.resolve().as_uri() for part in parts}
    files = [
        {"key": name, "size": 1, "links": {"self": url}}
        for name, url in urls.items()
    ]
    files.append(
        {
            "key": "readme.txt",
            "size": 1,
            "links": {"self": "file:///readme.txt"},
        }
    )
    monkeypatch.setattr(
        ZenodoDownloader, "files_info", property(lambda self: files)
    )

    members = ZenodoDownloader("10597292").members
    assert members.count("scan/span.bin") == 1
    assert members.count("scan/nested/n.nii.gz") == 1
    assert "scan.z01" in members
    assert "scan.zip" in members
    assert "readme.txt" in members
    # The numbered part is not given its own member listing.
    assert "scan.z01/span.bin" not in members


def test_zenodo_extracts_a_member_that_crosses_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts, payload = _write_split_zip(tmp_path)
    files = [
        {
            "key": part.name,
            "size": part.stat().st_size,
            "links": {"self": part.resolve().as_uri()},
        }
        for part in parts
    ]
    monkeypatch.setattr(
        ZenodoDownloader, "files_info", property(lambda self: files)
    )

    destination = tmp_path / "download"
    ZenodoDownloader("10597292").download(
        destination, instance_ids=["scan/span.bin"]
    )
    assert (destination / "scan/span.bin").read_bytes() == payload["span.bin"]
    assert not (destination / "scan.z01").exists()


def test_offset_past_4_gib_is_a_clear_error() -> None:
    from imgnet.utils.remote.split_zip import _pack_u32

    buf = bytearray(4)
    _pack_u32(buf, 0, 2**32 - 2)
    with pytest.raises(ValueError, match="does not fit in 32 bits"):
        _pack_u32(buf, 0, 2**32)
