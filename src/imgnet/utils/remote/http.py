"""HTTP and S3 access shared by the downloaders and remote archives.

``http_session`` is the one place retries and timeouts are set.
``ResumableHTTPReader`` streams one body and reconnects with a Range
request after a broken read: gzip and tarfile sit above it and only call
``read``, so the reconnect happens inside ``read`` and hands back the next
bytes as if the socket never dropped. That only works when the server
answers the resume with 206. A 200 would restart the archive and corrupt
the decompressor, so that response is an error.
"""

from __future__ import annotations

import io
import re
import time
from http.client import IncompleteRead
from typing import IO, Any

import requests
import urllib3.exceptions
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT = (10, 30)  # (connect, read) in seconds
# Streaming a whole archive can stall longer between chunks.
STREAM_TIMEOUT = (30, 300)
_RETRY = Retry(
    total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504]
)


def http_session() -> requests.Session:
    """Return a requests Session with retry and timeout defaults."""
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=_RETRY)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def is_http(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def storage_options(url: str) -> dict[str, object]:
    """fsspec options for ``url``: public S3 buckets are read anonymously."""
    if url.startswith("s3://"):
        return {"anon": True}
    return {}


class RangeNotSupportedError(Exception):
    """The server sent the whole object instead of the requested range."""


class LimitedReader(io.RawIOBase):
    """Read at most ``remaining`` bytes from an already positioned body."""

    def __init__(self, source: IO[bytes], remaining: int) -> None:
        super().__init__()
        self._source = source
        self._remaining = remaining

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        if size is None or size < 0 or size > self._remaining:
            size = self._remaining
        chunk = self._source.read(size)
        if not chunk:
            return b""
        self._remaining -= len(chunk)
        return chunk


def read_range(
    session: requests.Session, url: str, start: int, length: int
) -> bytes:
    """Return ``length`` bytes from ``start``, or b"" past the end."""
    if length <= 0:
        return b""
    end = start + length - 1
    response = session.get(
        url,
        headers={"Range": f"bytes={start}-{end}"},
        stream=True,
        timeout=TIMEOUT,
    )
    try:
        if response.status_code == 416:
            return b""
        if response.status_code != 206:
            msg = f"status {response.status_code}"
            raise RangeNotSupportedError(msg)
        return response.content
    finally:
        response.close()


# Failures that mean the socket died or the payload ended early.
# Status errors are raised separately and are not retried as resumes.
_BROKEN_READ = (
    TimeoutError,
    ConnectionError,
    OSError,
    IncompleteRead,
    urllib3.exceptions.HTTPError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)


# A resume answered with one of these is retried like a dropped connection.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")


class ResumableHTTPReader(io.RawIOBase):
    """Read one HTTP body, reopening with ``Range`` after a broken read."""

    def __init__(
        self,
        url: str,
        *,
        session: requests.Session | None = None,
        max_retries: int = 5,
        backoff_seconds: float = 1.0,
        timeout: tuple[float, float] = STREAM_TIMEOUT,
    ) -> None:
        super().__init__()
        self.url = url
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self.position = 0
        # Full body length, from Content-Length or Content-Range, when known.
        self.total: int | None = None
        self._buffer = b""
        self._consecutive_failures = 0
        self._response: requests.Response | None = None
        self._body: Any = None
        self._open(resume_from=None)

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        """Return the next bytes, reconnecting if the current body breaks."""
        if self.closed:
            msg = "read of closed archive stream"
            raise ValueError(msg)
        if size is None or size < 0:
            size = 1024 * 1024

        pieces: list[bytes] = []
        remaining = size
        while remaining > 0:
            buffered = self._take_buffer(remaining)
            if buffered:
                pieces.append(buffered)
                remaining -= len(buffered)
                continue
            chunk = self._read_body(remaining)
            if not chunk:
                break
            pieces.append(chunk)
            remaining -= len(chunk)
        return b"".join(pieces)

    def close(self) -> None:
        self._close_response()
        super().close()

    def _read_body(self, size: int) -> bytes:
        while True:
            try:
                chunk = self._body.read(size)
            except _BROKEN_READ as exc:
                self._keep_partial(exc)
                self._resume(exc)
                buffered = self._take_buffer(size)
                if buffered:
                    return buffered
                continue
            if chunk:
                self.position += len(chunk)
                self._consecutive_failures = 0
                return bytes(chunk)
            if self.total is not None and self.position < self.total:
                # The body ended cleanly but early: a short range, or a
                # connection closed before Content-Length. Not the end.
                self._resume(
                    EOFError(
                        f"body ended at byte {self.position} of {self.total}"
                    )
                )
                continue
            return b""

    def _take_buffer(self, size: int) -> bytes:
        if not self._buffer:
            return b""
        taken = self._buffer[:size]
        self._buffer = self._buffer[size:]
        return taken

    def _keep_partial(self, exc: BaseException) -> None:
        partial = getattr(exc, "partial", None)
        if isinstance(partial, bytes) and partial:
            self._buffer += partial
            self.position += len(partial)

    def _resume(self, exc: BaseException) -> None:
        while True:
            self._consecutive_failures += 1
            if self._consecutive_failures > self.max_retries:
                msg = (
                    f"Gave up resuming {self.url} at byte {self.position} "
                    f"after {self.max_retries} retries: {exc}"
                )
                raise RuntimeError(msg) from exc

            delay = self.backoff_seconds * (
                2 ** (self._consecutive_failures - 1)
            )
            if delay:
                time.sleep(delay)
            try:
                self._open(
                    resume_from=self.position if self.position else None
                )
            except _BROKEN_READ as retry_exc:
                # The reconnect failed too (refused, timed out, or a 5xx).
                exc = retry_exc
                continue
            return

    def _open(self, resume_from: int | None) -> None:
        self._close_response()
        headers: dict[str, str] = {}
        if resume_from is not None:
            headers["Range"] = f"bytes={resume_from}-"

        response = self.session.get(
            self.url,
            headers=headers,
            stream=True,
            timeout=self.timeout,
        )
        accepted = False
        try:
            self._accept_response(response, resume_from)
            accepted = True
        finally:
            if not accepted:
                response.close()
        self._response = response
        body = response.raw
        # Byte position has to match the tar bytes, not a decoded encoding.
        body.decode_content = False
        self._body = body

    def _accept_response(
        self, response: requests.Response, resume_from: int | None
    ) -> None:
        if resume_from is None:
            response.raise_for_status()
            if self.total is None:
                self.total = _content_length(response)
            return
        if response.status_code in _RETRY_STATUSES:
            msg = (
                f"status {response.status_code} resuming {self.url} "
                f"at byte {resume_from}"
            )
            raise requests.HTTPError(msg)
        if response.status_code != 206:
            msg = (
                f"{self.url} does not honour Range requests "
                f"(status {response.status_code} resuming at byte {resume_from})"
            )
            raise RuntimeError(msg)
        content_range = response.headers.get("Content-Range", "")
        match = _CONTENT_RANGE.match(content_range.strip())
        if match is None or int(match.group(1)) != resume_from:
            msg = (
                f"{self.url} resumed at byte {resume_from} "
                f"but Content-Range was {content_range!r}"
            )
            raise RuntimeError(msg)
        if match.group(3) != "*":
            total = int(match.group(3))
            if self.total is not None and total != self.total:
                msg = (
                    f"{self.url} changed size while streaming: "
                    f"{self.total} bytes, then {total}"
                )
                raise RuntimeError(msg)
            self.total = total

    def _close_response(self) -> None:
        response = self._response
        self._response = None
        self._body = None
        if response is not None:
            response.close()


def _content_length(response: requests.Response) -> int | None:
    """Raw body length. The body is read undecoded, so this is its size."""
    value = response.headers.get("Content-Length")
    if value is None or not value.strip().isdigit():
        return None
    return int(value)
