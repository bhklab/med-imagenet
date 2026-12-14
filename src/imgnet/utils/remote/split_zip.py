"""Read a split zip as one archive.

Info-ZIP names the parts ``name.z01``, ``name.z02``, ..., ``name.zip``.
Some hosts (e.g. Zenodo) use ``name.zip.001``, ``name.zip.002``, ...
``SplitZip`` joins the parts into one seekable stream for ``zipfile``.
"""

import io
import re
import struct
from pathlib import PurePosixPath
from typing import IO, Any, cast

_SPLIT_VOLUME = re.compile(
    r"^(?P<base>.*)\.z(?P<number>\d{2})$", re.IGNORECASE
)
_SPLIT_DOT_VOLUME = re.compile(
    r"^(?P<base>.*\.zip)\.(?P<number>\d+)$", re.IGNORECASE
)

# Layouts zipfile itself unpacks. Split zips store offsets relative to a
# part; the patches below rewrite those fields into one disk so ZipFile's
# ``concat = eocd_location - cd_size - cd_offset`` becomes 0.
_EOCD = struct.Struct("<4s4H2LH")
_EOCD_SIG = b"PK\x05\x06"
_CD = struct.Struct("<4s4B4HL2L5H2L")
_CD_SIG = b"PK\x01\x02"
_ZIP64_LOC = struct.Struct("<4sLQL")
_ZIP64_LOC_SIG = b"PK\x06\x07"
_ZIP64_EOCD = struct.Struct("<4sQ2H2L4Q")
_ZIP64_EOCD_SIG = b"PK\x06\x06"
_ZIP64_EXTRA = 0x0001
_U32 = 0xFFFFFFFF
_U16 = 0xFFFF


def is_split_zip_volume(filename: str) -> bool:
    """Return whether ``filename`` is one part of a split zip archive."""
    name = PurePosixPath(filename).name
    return (
        _SPLIT_VOLUME.match(name) is not None
        or _SPLIT_DOT_VOLUME.match(name) is not None
    )


def split_zip_groups(filenames: list[str]) -> dict[str, list[str]]:
    """Map each logical ``.zip`` path to its parts in disk order.

    Info-ZIP uses ``.z01`` .. ``.zNN`` then a ``.zip`` tail. Other tools use
    only ``.zip.001``, ``.zip.002``, ... The map key is always the logical
    archive path ending in ``.zip``.
    """
    z_volumes: dict[str, list[tuple[int, str]]] = {}
    dot_volumes: dict[str, list[tuple[int, str]]] = {}
    zips: dict[str, str] = {}
    for filename in filenames:
        path = PurePosixPath(filename)
        volume = _SPLIT_VOLUME.match(path.name)
        if volume:
            base = (path.parent / volume.group("base")).as_posix()
            z_volumes.setdefault(base, []).append(
                (int(volume.group("number")), filename)
            )
            continue
        dot = _SPLIT_DOT_VOLUME.match(path.name)
        if dot:
            base = (path.parent / dot.group("base")).as_posix()
            dot_volumes.setdefault(base, []).append(
                (int(dot.group("number")), filename)
            )
            continue
        if path.suffix.lower() == ".zip":
            base = (path.parent / path.stem).as_posix()
            zips[base] = filename

    groups: dict[str, list[str]] = {}
    for base, zip_name in zips.items():
        parts = z_volumes.get(base)
        if not parts:
            continue
        ordered = [name for _, name in sorted(parts)]
        ordered.append(zip_name)
        groups[zip_name] = ordered

    for base, parts in dot_volumes.items():
        if len(parts) < 2:
            continue
        ordered = [name for _, name in sorted(parts)]
        groups[base] = ordered

    return groups


class SplitZip:
    """One file-like view of ordered zip parts.

    Reads are mapped to ``(part, offset)`` and issued with ``seek``/``read``
    on each part, which is how fsspec's HTTP files send range requests.
    Byte ranges that cover the central directory are served from ``patches``:
    zipfile adds the start of the part that holds the directory to every
    local-header offset, but those offsets are already relative to their own
    part, so the directory is rewritten with offsets from byte 0.
    """

    def __init__(self, handles: list[IO[bytes]]) -> None:
        self._handles = handles
        self._sizes: list[int] = []
        self._starts: list[int] = []
        total = 0
        for handle in handles:
            handle.seek(0, io.SEEK_END)
            size = handle.tell()
            handle.seek(0)
            self._sizes.append(size)
            self._starts.append(total)
            total += size
        self._total = total
        self._pos = 0
        self._patches: list[tuple[int, bytes]] = []
        self._patches = _split_zip_patches(self, self._starts)
        self.seek(0)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == io.SEEK_CUR:
            offset += self._pos
        elif whence == io.SEEK_END:
            offset += self._total
        elif whence != io.SEEK_SET:
            msg = f"invalid whence {whence}"
            raise ValueError(msg)
        if offset < 0:
            raise OSError("negative seek position")
        self._pos = offset
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._total:
            return b""
        if size is None or size < 0:
            size = self._total - self._pos
        end = min(self._pos + size, self._total)
        start = self._pos
        chunks: list[bytes] = []
        for handle, part_start, part_size in zip(
            self._handles, self._starts, self._sizes, strict=True
        ):
            part_end = part_start + part_size
            if end <= part_start or start >= part_end:
                continue
            lo = max(start, part_start)
            hi = min(end, part_end)
            handle.seek(lo - part_start)
            chunks.append(handle.read(hi - lo))
        self._pos = end
        return _overlay(start, b"".join(chunks), self._patches)

    def close(self) -> None:
        for handle in self._handles:
            handle.close()
        self._handles = []


def _overlay(
    start: int, data: bytes, patches: list[tuple[int, bytes]]
) -> bytes:
    if not patches or not data:
        return data
    buf = bytearray(data)
    end = start + len(buf)
    for patch_at, blob in patches:
        patch_end = patch_at + len(blob)
        if patch_end <= start or patch_at >= end:
            continue
        left = max(patch_at, start)
        right = min(patch_end, end)
        buf[left - start : right - start] = blob[
            left - patch_at : right - patch_at
        ]
    return bytes(buf)


def _split_zip_patches(
    stream: SplitZip, part_starts: list[int]
) -> list[tuple[int, bytes]]:
    """Rewrite split-zip disk fields onto the concatenated byte stream."""
    eocd_at, eocd = _find_eocd(stream)
    if eocd is None or eocd_at is None:
        msg = "Split zip is missing an end of central directory record"
        raise ValueError(msg)

    patches: list[tuple[int, bytes]] = []
    cd_disk = eocd[2]
    cd_offset = eocd[6]
    cd_size = eocd[5]
    zip64 = _read_zip64(stream, eocd_at, part_starts)
    if zip64 is not None:
        cd_disk, cd_offset, cd_size, zip64_patches = zip64
        patches.extend(zip64_patches)

    if cd_disk >= len(part_starts):
        msg = f"Split zip central directory names disk {cd_disk}, but only {len(part_starts)} parts were given"
        raise ValueError(msg)
    cd_abs = part_starts[cd_disk] + cd_offset
    stream.seek(cd_abs)
    directory = stream.read(cd_size)
    if len(directory) != cd_size or not directory.startswith(_CD_SIG):
        msg = "Split zip central directory is not on the named disk"
        raise ValueError(msg)
    patches.append(
        (cd_abs, _rewrite_central_directory(directory, part_starts))
    )

    if zip64 is None:
        patched = bytearray(_EOCD.pack(*eocd))
        struct.pack_into("<H", patched, 4, 0)
        struct.pack_into("<H", patched, 6, 0)
        struct.pack_into("<H", patched, 8, eocd[4])
        _pack_u32(patched, 16, cd_abs)
        patches.append((eocd_at, bytes(patched)))
    return patches


def _find_eocd(
    stream: SplitZip,
) -> tuple[int | None, tuple[Any, ...] | None]:
    stream.seek(0, io.SEEK_END)
    total = stream.tell()
    scan = min(total, _EOCD.size + 65535)
    stream.seek(total - scan)
    tail = stream.read(scan)
    for candidate in range(len(tail) - _EOCD.size, -1, -1):
        if tail[candidate : candidate + 4] != _EOCD_SIG:
            continue
        record = _EOCD.unpack_from(tail, candidate)
        comment_len = int(record[7])
        if candidate + _EOCD.size + comment_len != len(tail):
            continue
        return total - scan + candidate, record
    return None, None


def _read_zip64(
    stream: SplitZip, eocd_at: int, part_starts: list[int]
) -> tuple[int, int, int, list[tuple[int, bytes]]] | None:
    """Return CD disk, relative offset, size, and header patches."""
    if eocd_at < _ZIP64_LOC.size:
        return None
    stream.seek(eocd_at - _ZIP64_LOC.size)
    raw = stream.read(_ZIP64_LOC.size)
    if len(raw) != _ZIP64_LOC.size or not raw.startswith(_ZIP64_LOC_SIG):
        return None
    _sig, disk, relative, _disks = _ZIP64_LOC.unpack(raw)
    if disk >= len(part_starts):
        msg = f"Split zip64 locator names disk {disk}"
        raise ValueError(msg)
    z64_at = part_starts[disk] + relative
    stream.seek(z64_at)
    header = stream.read(_ZIP64_EOCD.size)
    if len(header) != _ZIP64_EOCD.size or not header.startswith(
        _ZIP64_EOCD_SIG
    ):
        msg = "Split zip is missing its zip64 end of central directory"
        raise ValueError(msg)
    record = _ZIP64_EOCD.unpack(header)
    cd_disk = int(record[5])
    cd_offset = int(record[9])
    cd_size = int(record[8])
    if cd_disk >= len(part_starts):
        msg = f"Split zip64 directory names disk {cd_disk}"
        raise ValueError(msg)
    patched_header = bytearray(header)
    struct.pack_into("<L", patched_header, 16, 0)
    struct.pack_into("<L", patched_header, 20, 0)
    struct.pack_into(
        "<Q", patched_header, 48, part_starts[cd_disk] + cd_offset
    )
    patched_loc = _ZIP64_LOC.pack(_ZIP64_LOC_SIG, 0, z64_at, 1)
    return (
        cd_disk,
        cd_offset,
        cd_size,
        [
            (z64_at, bytes(patched_header)),
            (eocd_at - _ZIP64_LOC.size, patched_loc),
        ],
    )


def _rewrite_central_directory(
    directory: bytes, part_starts: list[int]
) -> bytes:
    """Make every local-header offset absolute and on disk 0."""
    out = bytearray(directory)
    cursor = 0
    while cursor + _CD.size <= len(out):
        if out[cursor : cursor + 4] != _CD_SIG:
            msg = "Split zip central directory entry is truncated"
            raise ValueError(msg)
        record = _CD.unpack_from(out, cursor)
        name_len = int(record[12])
        extra_len = int(record[13])
        comment_len = int(record[14])
        extra_at = cursor + _CD.size + name_len
        extra = out[extra_at : extra_at + extra_len]
        disk, relative, offset_at = _disk_and_offset(record, extra)
        if disk >= len(part_starts):
            msg = f"Split zip entry names disk {disk}, but only {len(part_starts)} parts were given"
            raise ValueError(msg)
        absolute = part_starts[disk] + relative
        if offset_at is None:
            _pack_u32(out, cursor + 42, absolute)
        else:
            struct.pack_into("<Q", out, extra_at + offset_at, absolute)
        if int(record[15]) != _U16:
            struct.pack_into("<H", out, cursor + 34, 0)
        cursor += _CD.size + name_len + extra_len + comment_len
    return bytes(out)


def _disk_and_offset(
    record: tuple[object, ...], extra: bytes
) -> tuple[int, int, int | None]:
    """Return disk, offset relative to that disk, and the zip64 offset slot.

    The slot is the index in ``extra`` of the 8-byte offset, when the
    4-byte field is the zip64 sentinel. zipfile replaces the 4-byte value
    with that 8-byte field, so the patch has to land there.
    """
    disk = cast("int", record[15])
    offset = cast("int", record[18])
    offset_at: int | None = None
    pos = 0
    while pos + 4 <= len(extra):
        kind, length = struct.unpack_from("<HH", extra, pos)
        payload = pos + 4
        if kind == _ZIP64_EXTRA:
            cursor = payload
            if cast("int", record[11]) in (_U32, 0xFFFFFFFFFFFFFFFF):
                cursor += 8
            if cast("int", record[10]) == _U32:
                cursor += 8
            if offset == _U32:
                offset = struct.unpack_from("<Q", extra, cursor)[0]
                offset_at = cursor
                cursor += 8
            if disk == _U16:
                disk = struct.unpack_from("<L", extra, cursor)[0]
        pos = payload + length
    return disk, offset, offset_at


def _pack_u32(buf: bytearray, at: int, value: int) -> None:
    """Write a 32-bit offset, or say why a split zip can't be read."""
    if value >= _U32:
        msg = (
            f"Split zip offset {value} does not fit in 32 bits; split zips "
            "over 4 GiB need zip64 offsets in every entry"
        )
        raise ValueError(msg)
    struct.pack_into("<L", buf, at, value)
