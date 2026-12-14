"""Uncompressed tars are listed from headers when the server can seek."""

from __future__ import annotations

import io
import tarfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from imgnet.utils.remote import ArchiveListingError, RemoteArchive
from imgnet.utils.remote.tar_headers import (
    list_tar_members,
    parse_pax_records,
)


def _pax_record(keyword: str, value: str) -> bytes:
    text = f" {keyword}={value}\n".encode()
    size = len(text)
    while True:
        record = f"{size}{text.decode()}".encode()
        if len(record) == size:
            return record
        size = len(record)


def _header(name: str, size: int, type_code: bytes) -> bytes:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.type = type_code
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    return info.tobuf()


def _archive_without_end_marker(builder) -> bytes:  # noqa: ANN001
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w", format=builder[0]) as tar:
        for name, payload in builder[1]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    data = blob.getvalue()
    while data.endswith(b"\0" * 512):
        data = data[:-512]
    return data


def _pad(data: bytes) -> bytes:
    extra = (-len(data)) % 512
    return data + (b"\0" * extra)


def test_parse_pax_path_and_size() -> None:
    raw = _pax_record("path", "imagesTr/liver.nii.gz") + _pax_record(
        "size", "5"
    )
    assert parse_pax_records(raw) == {
        "path": "imagesTr/liver.nii.gz",
        "size": "5",
    }


def test_gnu_long_name_and_pax_path_match_tarfile() -> None:
    long_name = "imagesTr/" + ("liver_" * 20) + ".nii.gz"
    gnu = _archive_without_end_marker(
        (tarfile.GNU_FORMAT, [(long_name, b"scan")])
    )
    pax_blob = io.BytesIO()
    with tarfile.open(
        fileobj=pax_blob, mode="w", format=tarfile.PAX_FORMAT
    ) as tar:
        payload = b"mask"
        info = tarfile.TarInfo(name="masks/very/nested/label.nii.gz")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    archive = gnu + pax_blob.getvalue()

    spans = list_tar_members(
        lambda start, length: archive[start : start + length]
    )
    files = [span for span in spans if span.is_file]

    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        expected = [member.name for member in tar if member.isfile()]

    assert [span.name for span in files] == expected
    assert all(span.size > 0 for span in files)
    assert files[0].data_offset > 512


def test_pax_size_override_skips_to_the_next_member() -> None:
    """The octal size is 0; only the PAX size says the body is 5 bytes."""
    records = _pax_record("path", "real/name.nii.gz") + _pax_record(
        "size", "5"
    )
    pax_header = _header("././@PaxHeader", len(records), b"x")
    file_header = _header("short", 0, b"0")
    other_header = _header("next.txt", 3, b"0")
    archive = b"".join(
        [
            pax_header,
            _pad(records),
            file_header,
            _pad(b"hello"),
            other_header,
            _pad(b"bye"),
            b"\0" * 1024,
        ]
    )

    spans = list_tar_members(
        lambda start, length: archive[start : start + length]
    )
    files = [span for span in spans if span.is_file]

    assert [(span.name, span.size) for span in files] == [
        ("real/name.nii.gz", 5),
        ("next.txt", 3),
    ]
    assert archive[files[0].data_offset : files[0].data_offset + 5] == b"hello"
    assert archive[files[1].data_offset : files[1].data_offset + 3] == b"bye"


def test_header_listing_does_not_read_member_bodies() -> None:
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        big = tarfile.TarInfo(name="big.bin")
        big.size = 2 * 1024 * 1024
        tar.addfile(big, io.BytesIO(b"\0" * big.size))
        small = tarfile.TarInfo(name="small.txt")
        small.size = 4
        tar.addfile(small, io.BytesIO(b"tiny"))
    archive = blob.getvalue()
    read_bytes = 0

    def read_at(start: int, length: int) -> bytes:
        nonlocal read_bytes
        read_bytes += length
        return archive[start : start + length]

    spans = [span for span in list_tar_members(read_at) if span.is_file]

    assert [span.name for span in spans] == ["big.bin", "small.txt"]
    assert spans[0].size == 2 * 1024 * 1024
    assert read_bytes < 8192


class _RangeHandler(BaseHTTPRequestHandler):
    payload = b""
    honour_range = True
    served: list[int] = []

    def do_GET(self) -> None:  # noqa: N802
        data = type(self).payload
        range_header = self.headers.get("Range")
        if not type(self).honour_range or not range_header:
            body = data
            status = 200
            extra: list[tuple[str, str]] = []
        else:
            spec = range_header.split("=", 1)[1]
            start_text, end_text = spec.split("-", 1)
            start = int(start_text)
            end = int(end_text) if end_text else len(data) - 1
            if start >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            end = min(end, len(data) - 1)
            body = data[start : end + 1]
            status = 206
            type(self).served.append(len(body))
            extra = [("Content-Range", f"bytes {start}-{end}/{len(data)}")]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return None


def _serve(payload: bytes, *, honour_range: bool) -> tuple:
    _RangeHandler.served = []
    handler = type(
        "Handler",
        (_RangeHandler,),
        {"payload": payload, "honour_range": honour_range},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_http_listing_uses_ranges_and_keeps_the_stem_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stem = "Task04_Hippocampus"
    member = f"{stem}/imagesTr/hippocampus_001.nii.gz"
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        info = tarfile.TarInfo(name=member)
        info.size = 4
        tar.addfile(info, io.BytesIO(b"scan"))

    server, thread = _serve(blob.getvalue(), honour_range=True)
    host, port = server.server_address
    monkeypatch.setattr(
        RemoteArchive,
        "_members_tar_stream",
        lambda self: (_ for _ in ()).throw(AssertionError("streamed the tar")),
    )
    try:
        archive = RemoteArchive(f"http://{host}:{port}/{stem}.tar", ".tar")
        assert archive.members == [f"{stem}/imagesTr/hippocampus_001.nii.gz"]
        assert archive._tar_member_spans[0].size == 4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_listing_streams_when_range_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        info = tarfile.TarInfo(name="a.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"a"))

    server, thread = _serve(blob.getvalue(), honour_range=False)
    host, port = server.server_address
    monkeypatch.setattr(
        RemoteArchive, "_members_tar_stream", lambda self: ["plain/a.txt"]
    )
    try:
        archive = RemoteArchive(f"http://{host}:{port}/plain.tar", ".tar")
        assert archive.members == ["plain/a.txt"]
        assert archive._tar_member_spans == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_extract_reads_only_the_requested_member(
    tmp_path: Path,
) -> None:
    stem = "Task04_Hippocampus"
    member = f"{stem}/imagesTr/hippocampus_001.nii.gz"
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        big = tarfile.TarInfo(name=f"{stem}/imagesTr/skipped.bin")
        big.size = 1024 * 1024
        tar.addfile(big, io.BytesIO(b"\0" * big.size))
        info = tarfile.TarInfo(name=member)
        info.size = 4
        tar.addfile(info, io.BytesIO(b"scan"))

    server, thread = _serve(blob.getvalue(), honour_range=True)
    host, port = server.server_address
    try:
        archive = RemoteArchive(f"http://{host}:{port}/{stem}.tar", ".tar")
        written = archive.extract(
            filenames=[member],
            output_path=tmp_path,
            keep_stem=False,
        )
        assert written == [member]
        assert (tmp_path / member).read_bytes() == b"scan"
        assert sum(_RangeHandler.served) < 64 * 1024
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _two_member_tar() -> bytes:
    blob = io.BytesIO()
    with tarfile.open(
        fileobj=blob, mode="w", format=tarfile.USTAR_FORMAT
    ) as tar:
        for name in ("case_00000/imaging.nii.gz", "case_00001/imaging.nii.gz"):
            info = tarfile.TarInfo(name=name)
            info.size = 3000
            tar.addfile(info, io.BytesIO(b"x" * 3000))
    return blob.getvalue()


def _range_reader(data: bytes):  # noqa: ANN202
    # Like a 206 response: bytes up to the end, then nothing (a 416).
    return lambda start, length: data[start : start + length]


@pytest.mark.parametrize(
    ("cut", "message"),
    [
        (3700, "header has 116 of 512 bytes"),
        (5000, "inside the last member's data"),
        (2000, "inside the last member's data"),
        (0, "empty tar"),
    ],
)
def test_a_truncated_tar_raises(cut: int, message: str) -> None:
    data = _two_member_tar()[:cut]
    with pytest.raises(ValueError, match=message):
        list_tar_members(_range_reader(data))


def test_a_tar_without_end_marker_at_a_member_boundary_lists() -> None:
    data = _two_member_tar()
    while data.endswith(b"\0" * 512):
        data = data[:-512]
    names = [member.name for member in list_tar_members(_range_reader(data))]
    assert names == ["case_00000/imaging.nii.gz", "case_00001/imaging.nii.gz"]


def test_http_listing_of_a_truncated_tar_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, thread = _serve(_two_member_tar()[:5000], honour_range=True)
    host, port = server.server_address
    monkeypatch.setattr(
        RemoteArchive,
        "_members_tar_stream",
        lambda self: (_ for _ in ()).throw(AssertionError("streamed the tar")),
    )
    try:
        archive = RemoteArchive(f"http://{host}:{port}/kits.tar", ".tar")
        with pytest.raises(
            ArchiveListingError, match="kits.tar.*truncated tar"
        ):
            _ = archive.members
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gzip_body_named_tar_is_streamed_instead(tmp_path: Path) -> None:
    import gzip
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        data = b"hello"
        info = tarfile.TarInfo("scans/a.nii.gz")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    path = tmp_path / "scans.tar"
    path.write_bytes(gzip.compress(raw.getvalue()))

    archive = RemoteArchive(f"file://{path}", ".tar")

    assert archive.members == ["scans/a.nii.gz"]
