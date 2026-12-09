"""The streaming reader reconnects with Range and stays one stream."""

from __future__ import annotations

import io
import tarfile

import pytest
import requests

from imgnet.utils.resumable_http import ArchiveStreamError, ResumableHTTPReader


class _ScriptedRaw:
    def __init__(self, payload: bytes, *, break_after: int | None) -> None:
        self.payload = payload
        self.offset = 0
        self.break_after = break_after

    def read(self, size: int) -> bytes:
        if self.break_after is not None and self.offset >= self.break_after:
            raise ConnectionResetError("connection reset")
        take = size
        if self.break_after is not None:
            take = min(size, self.break_after - self.offset)
        chunk = self.payload[self.offset : self.offset + take]
        self.offset += len(chunk)
        return chunk


class _ScriptedResponse:
    def __init__(
        self,
        status_code: int,
        payload: bytes,
        headers: dict[str, str],
        *,
        break_after: int | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers
        self.raw = _ScriptedRaw(payload, break_after=break_after)
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def close(self) -> None:
        self.closed = True


class _ScriptedSession:
    def __init__(self, responses: list[_ScriptedResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        stream: bool,
        timeout: tuple[float, float],
    ) -> _ScriptedResponse:
        self.calls.append(headers)
        if not self.responses:
            raise AssertionError(f"unexpected GET {url}")
        return self.responses.pop(0)


def _tar_bytes() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, payload in (("a.txt", b"alpha"), ("b.txt", b"bravo")):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def test_broken_read_continues_from_the_next_byte() -> None:
    payload = _tar_bytes()
    cut = 80
    session = _ScriptedSession(
        [
            _ScriptedResponse(200, payload, {}, break_after=cut),
            _ScriptedResponse(
                206,
                payload[cut:],
                {"Content-Range": f"bytes {cut}-{len(payload) - 1}/{len(payload)}"},
            ),
        ]
    )
    reader = ResumableHTTPReader(
        "https://example.test/scans.tar",
        session=session,  # type: ignore[arg-type]
        backoff_seconds=0,
    )

    with tarfile.open(fileobj=reader, mode="r|*") as archive:
        names = [member.name for member in archive if member.isfile()]

    assert names == ["a.txt", "b.txt"]
    assert session.calls[1]["Range"] == f"bytes={cut}-"
    assert reader.position == len(payload)


def test_partial_incomplete_read_is_kept() -> None:
    import urllib3.exceptions

    payload = b"abcdefghij"

    class _PartialRaw:
        def __init__(self) -> None:
            self.calls = 0

        def read(self, size: int) -> bytes:
            self.calls += 1
            if self.calls == 1:
                raise urllib3.exceptions.IncompleteRead(
                    partial=b"abcd", expected=6
                )
            return payload[4 : 4 + size]

    first = _ScriptedResponse(200, payload, {})
    first.raw = _PartialRaw()  # type: ignore[assignment]
    session = _ScriptedSession(
        [
            first,
            _ScriptedResponse(
                206,
                payload[4:],
                {"Content-Range": "bytes 4-9/10"},
            ),
        ]
    )
    reader = ResumableHTTPReader(
        "https://example.test/scans.tar",
        session=session,  # type: ignore[arg-type]
        backoff_seconds=0,
    )

    assert reader.read(10) == payload
    assert session.calls[1]["Range"] == "bytes=4-"


def test_resume_requires_206() -> None:
    session = _ScriptedSession(
        [
            _ScriptedResponse(200, b"hello world", {}, break_after=5),
            _ScriptedResponse(200, b"hello world", {}),
        ]
    )
    reader = ResumableHTTPReader(
        "https://example.test/scans.tar",
        session=session,  # type: ignore[arg-type]
        backoff_seconds=0,
        max_retries=1,
    )

    with pytest.raises(ArchiveStreamError, match="does not honour Range"):
        reader.read(20)


def test_retries_then_gives_up() -> None:
    payload = b"abcdefghij"
    session = _ScriptedSession(
        [
            _ScriptedResponse(200, payload, {}, break_after=3),
            _ScriptedResponse(
                206,
                payload[3:],
                {"Content-Range": "bytes 3-9/10"},
                break_after=0,
            ),
        ]
    )
    reader = ResumableHTTPReader(
        "https://example.test/scans.tar",
        session=session,  # type: ignore[arg-type]
        backoff_seconds=0,
        max_retries=1,
    )

    with pytest.raises(ArchiveStreamError, match="after 1 retries"):
        reader.read(10)
