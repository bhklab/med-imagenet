"""Zips are read over HTTP with retries, against a local server that fails."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import requests

from imgnet.utils.remote import ArchiveListingError, RemoteArchive
from imgnet.utils.remote.http import RangeNotSupportedError, RangeReader

DATA = bytes(range(256)) * 8

# What to do with one request: None serves it, "drop" closes the connection
# halfway through the body, "whole" ignores Range, and a number is a status.
Fault = int | str | None


class _Server:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.ranges: list[str | None] = []
        self.faults: list[Fault] = []
        self.always: Fault = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                owner.respond(self)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/scan.zip"

    def respond(self, request: BaseHTTPRequestHandler) -> None:
        wanted = request.headers.get("Range")
        self.ranges.append(wanted)
        fault = self.faults.pop(0) if self.faults else self.always
        if isinstance(fault, int):
            request.send_response(fault)
            request.send_header("Content-Length", "0")
            request.end_headers()
            return
        body, total = self.body, len(self.body)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", wanted or "")
        if match is None or fault == "whole":
            request.send_response(200)
        else:
            start, end = int(match[1]), min(int(match[2]), total - 1)
            body = body[start : end + 1]
            request.send_response(206)
            request.send_header(
                "Content-Range", f"bytes {start}-{end}/{total}"
            )
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        if fault == "drop":
            body = body[: len(body) // 2]
            request.close_connection = True
        request.wfile.write(body)


@pytest.fixture
def serve(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[bytes], _Server]]:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    monkeypatch.setenv("IMGNET_ARCHIVE_LISTING_CACHE", "0")
    servers: list[_Server] = []

    def start(body: bytes) -> _Server:
        server = _Server(body)
        servers.append(server)
        Thread(target=server.httpd.serve_forever, daemon=True).start()
        return server

    yield start
    for server in servers:
        server.httpd.shutdown()
        server.httpd.server_close()


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("case/ct.nii.gz", DATA)
    return buffer.getvalue()


def test_reads_match_the_file_and_fetch_no_byte_twice(
    serve: Callable[[bytes], _Server],
) -> None:
    server = serve(DATA)
    with RangeReader(server.url, block_size=500) as reader:
        out = b"".join(iter(lambda: reader.read(70), b""))
        assert out == DATA
        assert server.ranges == [
            "bytes=0-0",
            "bytes=0-499",
            "bytes=500-999",
            "bytes=1000-1499",
            "bytes=1500-1999",
            "bytes=2000-2047",
        ]
        reader.seek(-10, io.SEEK_END)
        assert reader.read() == DATA[-10:]
        reader.seek(3)
        assert reader.read(1200) == DATA[3:1203]
        assert reader.tell() == 1203


@pytest.mark.parametrize("fault", [500, 504, "drop"])
def test_a_brief_failure_is_retried(
    serve: Callable[[bytes], _Server], fault: Fault
) -> None:
    server = serve(DATA)
    with RangeReader(server.url) as reader:
        server.faults = [fault, fault]
        assert reader.read() == DATA


def test_an_archive_survives_failures_while_extracting(
    serve: Callable[[bytes], _Server], tmp_path: Path
) -> None:
    server = serve(_zip_bytes())
    server.faults = [500, None, "drop", 504]
    archive = RemoteArchive(server.url, ".zip")
    assert archive.members == ["case/ct.nii.gz"]
    server.faults = [None, 500, "drop"]
    archive.extract(["scan/case/ct.nii.gz"], tmp_path)
    (written,) = tmp_path.rglob("ct.nii.gz")
    assert written.read_bytes() == DATA


def test_a_lasting_failure_is_an_error_not_a_full_download(
    serve: Callable[[bytes], _Server],
) -> None:
    server = serve(_zip_bytes())
    server.always = 500
    with pytest.raises(ArchiveListingError):
        _ = RemoteArchive(server.url, ".zip").members
    assert None not in server.ranges


def test_a_missing_file_is_not_retried(
    serve: Callable[[bytes], _Server],
) -> None:
    server = serve(DATA)
    server.always = 404
    with pytest.raises(requests.HTTPError):
        RangeReader(server.url)
    assert len(server.ranges) == 1


def test_a_server_without_ranges_is_read_whole(
    serve: Callable[[bytes], _Server],
) -> None:
    server = serve(_zip_bytes())
    server.always = "whole"
    with pytest.raises(RangeNotSupportedError):
        RangeReader(server.url)
    assert RemoteArchive(server.url, ".zip").members == ["case/ct.nii.gz"]
