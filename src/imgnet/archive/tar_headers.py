"""List an uncompressed tar by reading headers and skipping member data."""

from __future__ import annotations

import tarfile
from collections.abc import Callable
from dataclasses import dataclass

BLOCK_SIZE = 512

ReadAt = Callable[[int, int], bytes]

# A ".tar" that is really gzip, bzip2 or xz: tarfile's stream mode reads it.
_COMPRESSED_MAGIC = (b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")


class TarNeedsStreamError(Exception):
    """This tar cannot be listed from headers alone."""


@dataclass(frozen=True)
class TarMemberSpan:
    """Where a member's data sits in the uncompressed archive."""

    name: str
    data_offset: int
    size: int
    is_file: bool


def list_tar_members(read_at: ReadAt) -> list[TarMemberSpan]:
    """Walk 512-byte headers, using each size field to reach the next one."""
    members: list[TarMemberSpan] = []
    offset = 0
    long_name: str | None = None
    global_pax: dict[str, str] = {}
    local_pax: dict[str, str] | None = None

    if read_at(0, 6).startswith(_COMPRESSED_MAGIC):
        msg = "compressed body"
        raise TarNeedsStreamError(msg)

    while True:
        header_block = read_at(offset, BLOCK_SIZE)
        if not header_block:
            # The archive ended without an end-of-archive marker. tar allows
            # that, but only at a member boundary the archive really reaches.
            _check_reaches(read_at, offset)
            break
        if len(header_block) < BLOCK_SIZE:
            msg = (
                f"truncated tar at byte {offset}: header has "
                f"{len(header_block)} of {BLOCK_SIZE} bytes"
            )
            raise ValueError(msg)
        if header_block == b"\0" * BLOCK_SIZE:
            break

        header = tarfile.TarInfo.frombuf(
            header_block, tarfile.ENCODING, "surrogateescape"
        )
        if header.type == tarfile.GNUTYPE_SPARSE:
            msg = "GNU sparse member"
            raise TarNeedsStreamError(msg)

        special = _consume_special(
            read_at,
            header,
            offset,
            global_pax,
        )
        if special is not None:
            new_offset, long_name, local_pax = _apply_special(
                special, long_name, local_pax
            )
            offset = new_offset
            continue

        pax = {**global_pax, **(local_pax or {})}
        if _is_sparse_pax(pax):
            msg = "PAX sparse member"
            raise TarNeedsStreamError(msg)

        name = _member_name(header, long_name, pax)
        size = _member_size(header, pax)
        data_offset = offset + BLOCK_SIZE
        members.append(
            TarMemberSpan(
                name=name,
                data_offset=data_offset,
                size=size,
                is_file=header.isfile(),
            )
        )
        offset = data_offset + _padded(size)
        long_name = None
        local_pax = None

    return members


def _apply_special(
    special: tuple[int, str | None, dict[str, str] | None],
    long_name: str | None,
    local_pax: dict[str, str] | None,
) -> tuple[int, str | None, dict[str, str] | None]:
    new_offset, special_name, special_pax = special
    if special_name is not None:
        long_name = special_name
    if special_pax is not None:
        local_pax = special_pax
    return new_offset, long_name, local_pax


def _consume_special(
    read_at: ReadAt,
    header: tarfile.TarInfo,
    offset: int,
    global_pax: dict[str, str],
) -> tuple[int, str | None, dict[str, str] | None] | None:
    """Return the next offset when ``header`` is metadata, else None.

    The optional name is a GNU long name. The optional dict is a local
    PAX header. Global PAX headers update ``global_pax`` in place.
    """
    data_offset = offset + BLOCK_SIZE
    body_size = header.size
    if header.type in (tarfile.XHDTYPE, tarfile.XGLTYPE):
        parsed = parse_pax_records(
            _read_exact(read_at, data_offset, body_size)
        )
        if header.type == tarfile.XGLTYPE:
            global_pax.update(parsed)
            parsed_local = None
        else:
            parsed_local = parsed
        return data_offset + _padded(body_size), None, parsed_local

    if header.type == tarfile.GNUTYPE_LONGNAME:
        raw = _read_exact(read_at, data_offset, body_size)
        name = raw.rstrip(b"\0").decode("utf-8", "surrogateescape")
        return data_offset + _padded(body_size), name, None

    if header.type == tarfile.GNUTYPE_LONGLINK:
        return data_offset + _padded(body_size), None, None
    return None


def _member_name(
    header: tarfile.TarInfo, long_name: str | None, pax: dict[str, str]
) -> str:
    if "path" in pax:
        return pax["path"].rstrip("/")
    if long_name is not None:
        return long_name
    return header.name


def _member_size(header: tarfile.TarInfo, pax: dict[str, str]) -> int:
    # A PAX size overrides the octal field, which is 0 when the size
    # does not fit in 11 octal digits.
    if "size" in pax:
        return int(pax["size"])
    return header.size


def _is_sparse_pax(pax: dict[str, str]) -> bool:
    return any(keyword.startswith("GNU.sparse") for keyword in pax)


def parse_pax_records(buf: bytes) -> dict[str, str]:
    """Parse ``len keyword=value\\n`` records from an extended header."""
    records: dict[str, str] = {}
    position = 0
    while position < len(buf) and buf[position] != 0:
        length, length_width = _pax_length(buf, position)
        record = buf[position : position + length]
        if len(record) < length or not record.endswith(b"\n"):
            msg = "truncated PAX record"
            raise ValueError(msg)
        body = record[length_width:-1]
        keyword, separator, value = body.partition(b"=")
        if separator != b"=":
            msg = "PAX record has no '='"
            raise ValueError(msg)
        records[keyword.decode("utf-8", "surrogateescape")] = value.decode(
            "utf-8", "surrogateescape"
        )
        position += length
    return records


def _pax_length(buf: bytes, position: int) -> tuple[int, int]:
    end = buf.find(b" ", position)
    if end < 0:
        msg = "PAX record has no length"
        raise ValueError(msg)
    try:
        length = int(buf[position:end])
    except ValueError as exc:
        msg = "PAX record length is not a number"
        raise ValueError(msg) from exc
    return length, end - position + 1


def _padded(size: int) -> int:
    blocks = -(-size // BLOCK_SIZE)
    return blocks * BLOCK_SIZE


def _read_exact(read_at: ReadAt, start: int, size: int) -> bytes:
    if size <= 0:
        return b""
    data = read_at(start, size)
    if len(data) < size:
        msg = f"truncated tar at byte {start}: wanted {size}, got {len(data)}"
        raise ValueError(msg)
    return data


def _check_reaches(read_at: ReadAt, offset: int) -> None:
    """Raise unless the archive holds every byte before ``offset``.

    ``offset`` is where the next header would start, just past the previous
    member's padded data. An archive cut inside that data ends earlier.
    """
    if offset == 0:
        msg = "empty tar: no header at byte 0"
        raise ValueError(msg)
    if len(read_at(offset - 1, 1)) != 1:
        msg = (
            f"truncated tar: the archive ends before byte {offset}, "
            "inside the last member's data"
        )
        raise ValueError(msg)
