import io
import re
import shutil
import struct
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Any, cast
from urllib.parse import urlparse

import fsspec
import requests
from tqdm import tqdm

from imgnet.loggers import logger
from imgnet.utils.archive_listing_cache import (
    CachedArchiveListing,
    listing_cache_enabled,
    load_cached_listing,
    resolve_listing_version,
    store_cached_listing,
)
from imgnet.utils.resumable_http import ResumableHTTPReader
from imgnet.utils.tar_headers import (
    RangeNotSupportedError,
    TarMemberSpan,
    TarNeedsStreamError,
    list_tar_members,
)

SUPPORTED_EXTENSIONS = [".zip", ".tar", ".tar.gz", ".tgz"]
TAR_EXTENSIONS = {".tar", ".tar.gz", ".tgz"}

# Info-ZIP names the parts ``name.z01``, ``name.z02``, ..., ``name.zip``.
_SPLIT_VOLUME = re.compile(
    r"^(?P<base>.*)\.z(?P<number>\d{2})$", re.IGNORECASE
)
# Some hosts (e.g. Zenodo) use ``name.zip.001``, ``name.zip.002``, ...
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


class _SplitZip:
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
    stream: _SplitZip, part_starts: list[int]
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
        struct.pack_into("<L", patched, 16, cd_abs)
        patches.append((eocd_at, bytes(patched)))
    return patches


def _find_eocd(
    stream: _SplitZip,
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
    stream: _SplitZip, eocd_at: int, part_starts: list[int]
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
            struct.pack_into("<L", out, cursor + 42, absolute)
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


class _LimitedReader(io.RawIOBase):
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


class ArchiveListingError(RuntimeError):
    """An archive's member list could not be read, so it is not usable."""

    def __init__(self, archive_name: str, cause: BaseException) -> None:
        self.archive_name = archive_name
        self.cause = cause
        message = f"Failed to list members of {archive_name}: {cause}"
        super().__init__(message)


class RemoteArchive:
    def __init__(
        self,
        url: str,
        archive_extension: str,
        name: str | None = None,
        *,
        listing_revision: str | None = None,
        parts: list[str] | None = None,
    ) -> None:
        """Wrap a remote archive.

        ``name`` is the archive filename. Pass it when the URL does not end
        in the filename, such as Zenodo ``.../archive.zip/content`` links.

        ``listing_revision`` pins the on-disk listing cache, for example a
        Hugging Face commit hash.

        ``parts`` is the ordered URL of each piece of a split zip, including
        the ``.zip`` URL last. ``url`` is that last piece. Omit ``parts`` for
        a single file.
        """
        self.url = url
        self.part_urls = parts
        self.name = name or Path(urlparse(url).path).name
        self.listing_revision = listing_revision

        if archive_extension not in SUPPORTED_EXTENSIONS:
            msg = f"Invalid archive extension: {archive_extension}"
            raise ValueError(msg)
        self.archive_extension = archive_extension
        self._tar_member_spans: list[TarMemberSpan] = []
        self._listing_version: str | None = None

    @classmethod
    def archive_extension_from(cls, path_or_url: str) -> str | None:
        """Return the supported archive extension for a path/URL, or None."""
        name = Path(urlparse(path_or_url).path).name.lower()
        for ext in sorted(SUPPORTED_EXTENSIONS, key=len, reverse=True):
            if name.endswith(ext):
                return ext
        return None

    @classmethod
    def require_extension(cls, path_or_url: str) -> str:
        """Return the supported archive extension, or raise if unsupported."""
        ext = cls.archive_extension_from(path_or_url)
        if ext is None:
            msg = f"Unsupported archive: {path_or_url}"
            raise ValueError(msg)
        return ext

    @classmethod
    def archive_stem(cls, path_or_url: str) -> str:
        """Return the archive filename stem, handling compound suffixes like .tar.gz."""
        name = Path(urlparse(path_or_url).path).name
        ext = cls.archive_extension_from(name)
        if ext is None:
            return Path(name).stem
        return name[: -len(ext)]

    @classmethod
    def strip_extension(cls, filename: str) -> str:
        filename = str(filename)
        for ext in sorted(SUPPORTED_EXTENSIONS, key=len, reverse=True):
            if filename.endswith(ext):
                return filename[: -len(ext)]
        return filename

    @property
    def stem(self) -> str:
        return self.archive_stem(self.name)

    @property
    def members(self) -> list[str]:
        try:
            return self._list_members()
        except ArchiveListingError:
            raise
        except Exception as exc:
            label = f"{self.name} ({self.url})"
            raise ArchiveListingError(label, exc) from exc

    def _list_members(self) -> list[str]:
        cached = self._load_listing_cache()
        if cached is not None:
            return cached

        if self.archive_extension == ".zip":
            members = self._members_zip()
        elif self.archive_extension in TAR_EXTENSIONS:
            members = self._members_tar()
        else:
            members = []

        self._store_listing_cache(members)
        return members

    def _listing_cache_version(self) -> str | None:
        if self._listing_version is None:
            self._listing_version = resolve_listing_version(
                self.url, self.listing_revision
            )
        return self._listing_version

    def _load_listing_cache(self) -> list[str] | None:
        if not listing_cache_enabled():
            return None
        version = self._listing_cache_version()
        if version is None:
            return None
        listing = load_cached_listing(self.url, version)
        if listing is None:
            return None
        if listing.tar_spans is not None:
            self._tar_member_spans = listing.tar_spans
        return listing.members

    def _store_listing_cache(self, members: list[str]) -> None:
        if not listing_cache_enabled():
            return
        version = self._listing_cache_version()
        if version is None:
            return
        spans = self._tar_member_spans or None
        store_cached_listing(
            CachedArchiveListing(
                url=self.url,
                version=version,
                members=members,
                tar_spans=spans if spans else None,
            )
        )

    @classmethod
    def is_supported_archive(cls, url_or_filename: str) -> bool:
        return cls.archive_extension_from(url_or_filename) is not None

    @property
    def supported_extensions(self) -> list[str]:
        return SUPPORTED_EXTENSIONS

    @property
    def archive_file(self) -> Path:
        return Path(urlparse(self.url).path)

    @contextmanager
    def _open_archive(self, *, streaming: bool = False) -> Iterator[IO[bytes]]:
        """Open the archive for reading.
        ``streaming`` reads HTTP(S) bodies with one GET instead of a range
        request per block. Only sequential readers (tar) can use it; zip
        needs to seek to its central directory.
        """
        if streaming and self.url.startswith(("http://", "https://")):
            reader = ResumableHTTPReader(self.url)
            try:
                yield cast("IO[bytes]", reader)
            finally:
                reader.close()
            return

        storage_options: dict[str, object] = {}
        if self.url.startswith("s3://"):
            storage_options["anon"] = True
        with fsspec.open(
            self.url, mode="rb", **storage_options
        ).open() as remote_file:
            yield cast("IO[bytes]", remote_file)

    def _open_remote(self, url: str) -> IO[bytes]:
        """Open one remote file for seeking reads (HTTP range requests)."""
        storage_options: dict[str, object] = {}
        if url.startswith("s3://"):
            storage_options["anon"] = True
        opened = fsspec.open(url, mode="rb", **storage_options)
        return cast("IO[bytes]", opened.open())

    @contextmanager
    def _open_split_zip(self) -> Iterator[zipfile.ZipFile]:
        """Open a split zip as one file ZipFile can seek through."""
        handles: list[IO[bytes]] = []
        try:
            for url in self.part_urls or []:
                handles.append(self._open_remote(url))
            stream = _SplitZip(handles)
            zip_ref = zipfile.ZipFile(stream)
        except Exception:
            for handle in handles:
                handle.close()
            raise
        with zip_ref:
            yield zip_ref

    @contextmanager
    def _open_zip(self) -> Iterator[zipfile.ZipFile]:
        """Open the zip in place, or spool it when the server cannot seek.

        A split zip is the parts in order, not the ``.zip`` piece alone.

        Servers with range requests (Zenodo, Hugging Face, S3) only send the
        central directory and the members that are read. Servers without
        them make ``ZipFile`` raise, so the whole body is copied first.
        """
        if self.part_urls:
            with self._open_split_zip() as split_zip:
                yield split_zip
            return
        opened: zipfile.ZipFile | None = None
        with self._open_archive() as remote:
            try:
                opened = zipfile.ZipFile(remote)
            except (ValueError, OSError, zipfile.BadZipFile) as e:
                if not self.url.startswith(("http://", "https://")):
                    raise
                logger.info(
                    f"{self.url} does not support seeking ({e}); "
                    "downloading the whole zip first"
                )
            if opened is not None:
                with opened:
                    yield opened
                return
        with (
            self._open_archive() as remote,
            tempfile.TemporaryFile() as spool,
        ):
            shutil.copyfileobj(remote, spool)
            spool.seek(0)
            with zipfile.ZipFile(spool) as zip_ref:
                yield zip_ref

    def _target_name(self, filename: str, stem: str) -> str:
        """Return the member path, relative to the stem, for an instance id."""
        path = PurePosixPath(filename)
        stem_path = PurePosixPath(stem)
        if stem and path.is_relative_to(stem_path):
            remainder = path.relative_to(stem_path)
            return remainder.as_posix() if remainder.parts else ""
        if stem and stem in path.parts:
            tail = path.parts[path.parts.index(stem) + 1 :]
            return PurePosixPath(*tail).as_posix() if tail else ""
        return filename

    def _relative_member(self, member_name: str) -> str:
        """Return a member path without a leading folder named after the archive.

        Some archives store ``imagesTr/a.nii.gz`` and others store
        ``Task04/imagesTr/a.nii.gz`` inside ``Task04.tar``. Both map to
        ``imagesTr/a.nii.gz``.
        """
        path = PurePosixPath(member_name)
        if len(path.parts) > 1 and path.parts[0] == self.stem:
            return PurePosixPath(*path.parts[1:]).as_posix()
        return path.as_posix()

    def _targets(self, filenames: list[str] | None) -> dict[str, str] | None:
        """Map member paths relative to the stem back to requested ids."""
        if not filenames:
            return None
        targets: dict[str, str] = {}
        for filename in filenames:
            target_name = self._target_name(filename, self.stem)
            if target_name:
                targets[target_name] = filename
        return targets

    def _extract_destination(
        self, output_path: Path | None, *, keep_stem: bool
    ) -> Path:
        base = output_path if output_path is not None else Path()
        return base / self.stem if keep_stem else base

    def _extracted_id(self, relative: str, *, keep_stem: bool) -> str:
        if keep_stem:
            return (PurePosixPath(self.stem) / relative).as_posix()
        return relative

    @staticmethod
    def _write_member(source: IO[bytes], dest: Path, relative: str) -> bool:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            logger.warning(f"Skipping unsafe archive member {relative}")
            return False
        out_file = dest.joinpath(*path.parts)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("wb") as out:
            shutil.copyfileobj(source, out)
        return True

    def _extract_entries(
        self,
        entries: Iterator[tuple[str, Callable[[], IO[bytes]]]],
        filenames: list[str] | None,
        output_path: Path | None,
        *,
        keep_stem: bool,
    ) -> list[str]:
        """Write archive entries and return the ids that were written.

        A requested id is written at ``output_path / id``, so the saved path
        is the query path whether or not the id starts with the archive
        stem. Without ids, every member goes under ``output_path / stem``
        (``keep_stem``) or straight under ``output_path``.
        """
        base = output_path if output_path is not None else Path()
        pending = self._targets(filenames)
        extracted: list[str] = []
        for name, open_member in entries:
            relative = self._relative_member(name)
            if pending is None:
                dest = self._extract_destination(
                    output_path, keep_stem=keep_stem
                )
                with open_member() as source:
                    if self._write_member(source, dest, relative):
                        extracted.append(
                            self._extracted_id(relative, keep_stem=keep_stem)
                        )
                continue
            if relative not in pending:
                continue
            instance_id = pending[relative]
            with open_member() as source:
                if not self._write_member(source, base, instance_id):
                    continue
            del pending[relative]
            extracted.append(instance_id)
            if not pending:
                break
        return extracted

    def _log_extract(self, filenames: list[str] | None) -> None:
        if filenames:
            logger.info(f"Extracting {filenames} from {self.url}")
        else:
            logger.info(f"Extracting all files from {self.url}")

    def _extract_zip(
        self,
        filenames: list[str] | None = None,
        output_path: Path | None = None,
        *,
        keep_stem: bool = True,
    ) -> list[str]:
        self._log_extract(filenames)
        with self._open_zip() as zip_ref:
            entries = (
                (info.filename, partial(zip_ref.open, info))
                for info in zip_ref.infolist()
                if not info.is_dir()
            )
            return self._extract_entries(
                entries, filenames, output_path, keep_stem=keep_stem
            )

    def _tar_check_root(self, filename: str) -> bool:
        """To speed up the extraction, we can check if the filename root is the same as the url filename stem.
        If it is, we can skip the extraction.
        """
        return Path(filename).parts[0] == self.stem

    def check_tar_filenames(self, filenames: list[str]) -> list[str]:
        """Check if the filenames roots are the same as the url filename stem.
        If they are, we can skip the extraction.
        """
        return [
            filename
            for filename in filenames
            if self._tar_check_root(filename)
        ]

    def _extract_tar(
        self,
        filenames: list[str] | None = None,
        output_path: Path | None = None,
        *,
        keep_stem: bool = True,
    ) -> list[str]:
        self._log_extract(filenames)
        if filenames and self.archive_extension == ".tar":
            extracted = self._try_extract_tar_spans(
                filenames, output_path, keep_stem=keep_stem
            )
            if extracted is not None:
                return extracted

        with self._open_archive(streaming=True) as archive_obj:  # noqa: SIM117
            with tarfile.open(fileobj=archive_obj, mode="r|*") as tar_ref:
                entries = (
                    (
                        member.name,
                        cast(
                            "Callable[[], IO[bytes]]",
                            partial(tar_ref.extractfile, member),
                        ),
                    )
                    for member in tar_ref
                    if member.isfile()
                )
                return self._extract_entries(
                    entries, filenames, output_path, keep_stem=keep_stem
                )

    def _try_extract_tar_spans(
        self,
        filenames: list[str],
        output_path: Path | None,
        *,
        keep_stem: bool,
    ) -> list[str] | None:
        try:
            if not self._tar_member_spans:
                self._tar_member_spans = self._header_spans()
        except (RangeNotSupportedError, TarNeedsStreamError) as exc:
            logger.info(
                f"{self.name} cannot be extracted by range ({exc}); "
                "streaming it"
            )
            return None

        pending = self._targets(filenames)
        if not pending:
            return []

        base = output_path if output_path is not None else Path()
        extracted: list[str] = []
        for span in self._tar_member_spans:
            if not span.is_file:
                continue
            relative = self._relative_member(span.name)
            if relative not in pending:
                continue
            instance_id = pending.pop(relative)
            with self._open_member_span(span) as source:
                if self._write_member(source, base, instance_id):
                    extracted.append(instance_id)
            if not pending:
                break
        return extracted

    @contextmanager
    def _open_member_span(self, span: TarMemberSpan) -> Iterator[IO[bytes]]:
        if span.size <= 0:
            yield io.BytesIO(b"")
            return
        if self.url.startswith(("http://", "https://")):
            yield from self._open_http_span(span)
            return
        yield from self._open_seekable_span(span)

    def _open_http_span(self, span: TarMemberSpan) -> Iterator[IO[bytes]]:
        end = span.data_offset + span.size - 1
        session = requests.Session()
        response = session.get(
            self.url,
            headers={"Range": f"bytes={span.data_offset}-{end}"},
            stream=True,
            timeout=(10, 60),
        )
        try:
            if response.status_code != 206:
                message = f"status {response.status_code}"
                raise RangeNotSupportedError(message)
            body = response.raw
            body.decode_content = False
            yield cast(
                "IO[bytes]",
                _LimitedReader(cast("IO[bytes]", body), span.size),
            )
        finally:
            response.close()
            session.close()

    def _open_seekable_span(self, span: TarMemberSpan) -> Iterator[IO[bytes]]:
        storage_options: dict[str, object] = {}
        if self.url.startswith("s3://"):
            storage_options["anon"] = True
        with fsspec.open(
            self.url, mode="rb", **storage_options
        ).open() as handle:
            remote = cast("IO[bytes]", handle)
            remote.seek(span.data_offset)
            yield cast("IO[bytes]", _LimitedReader(remote, span.size))

    def extract(
        self,
        filenames: list[str] | None = None,
        output_path: Path | None = None,
        *,
        keep_stem: bool = True,
    ) -> list[str]:
        if self.archive_extension == ".zip":
            return self._extract_zip(
                filenames, output_path, keep_stem=keep_stem
            )
        if self.archive_extension in TAR_EXTENSIONS:
            return self._extract_tar(
                filenames, output_path, keep_stem=keep_stem
            )
        return []

    def _members_zip(self) -> list[str]:
        with self._open_zip() as zip_ref:
            return [
                info.filename
                for info in zip_ref.infolist()
                if not info.is_dir()
            ]

    def _members_tar(self) -> list[str]:
        if self.archive_extension == ".tar":
            listed = self._try_header_listing()
            if listed is not None:
                return listed
        return self._members_tar_stream()

    def _try_header_listing(self) -> list[str] | None:
        try:
            spans = self._header_spans()
        except (RangeNotSupportedError, TarNeedsStreamError) as exc:
            logger.info(
                f"{self.name} cannot be listed from headers ({exc}); "
                "streaming it"
            )
            return None

        self._tar_member_spans = spans
        return [
            f"{self.stem}/{self._relative_member(span.name)}"
            for span in spans
            if span.is_file
        ]

    def _header_spans(self) -> list[TarMemberSpan]:
        if self.url.startswith(("http://", "https://")):
            return self._http_header_spans()
        if self.url.startswith(("s3://", "file://")):
            return self._seekable_header_spans()
        raise RangeNotSupportedError(self.url)

    def _http_header_spans(self) -> list[TarMemberSpan]:
        session = requests.Session()
        try:
            return list_tar_members(
                lambda start, length: self._http_read_at(
                    session, start, length
                )
            )
        finally:
            session.close()

    def _http_read_at(
        self, session: requests.Session, start: int, length: int
    ) -> bytes:
        if length <= 0:
            return b""
        end = start + length - 1
        response = session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            stream=True,
            timeout=(10, 60),
        )
        try:
            if response.status_code == 416:
                return b""
            if response.status_code != 206:
                message = f"status {response.status_code}"
                raise RangeNotSupportedError(message)
            return response.content
        finally:
            response.close()

    def _seekable_header_spans(self) -> list[TarMemberSpan]:
        storage_options: dict[str, object] = {}
        if self.url.startswith("s3://"):
            storage_options["anon"] = True
        with fsspec.open(
            self.url, mode="rb", **storage_options
        ).open() as handle:
            remote = cast("IO[bytes]", handle)

            def read_at(start: int, length: int) -> bytes:
                try:
                    remote.seek(start)
                    return remote.read(length)
                except (OSError, ValueError) as exc:
                    raise RangeNotSupportedError(str(exc)) from exc

            return list_tar_members(read_at)

    def _members_tar_stream(self) -> list[str]:
        logger.warning(
            f"Listing members from tar file {self.url}, this may take a while..."
        )
        with self._open_archive(streaming=True) as archive_obj:  # noqa: SIM117
            with tarfile.open(fileobj=archive_obj, mode="r|*") as tar_ref:
                out = [
                    f"{self.stem}/{self._relative_member(member.name)}"
                    for member in tqdm(
                        tar_ref,
                        desc=f"Listing {self.name}",
                        unit="member",
                    )
                    if member.isfile()
                ]

                return out
