import io
import shutil
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, cast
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
    ) -> None:
        """Wrap a remote archive.

        ``name`` is the archive filename. Pass it when the URL does not end
        in the filename, such as Zenodo ``.../archive.zip/content`` links.

        ``listing_revision`` pins the on-disk listing cache, for example a
        Hugging Face commit hash.
        """
        self.url = url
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

    @contextmanager
    def _open_zip(self) -> Iterator[zipfile.ZipFile]:
        """Open the zip in place, or spool it when the server cannot seek.

        Servers with range requests (Zenodo, Hugging Face, S3) only send the
        central directory and the members that are read. Servers without
        them make ``ZipFile`` raise, so the whole body is copied first.
        """
        with self._open_archive() as remote:
            try:
                zip_ref = zipfile.ZipFile(remote)
            except (ValueError, OSError, zipfile.BadZipFile) as e:
                if not self.url.startswith(("http://", "https://")):
                    raise
                logger.info(
                    f"{self.url} does not support seeking ({e}); "
                    "downloading the whole zip first"
                )
                zip_ref = None
            if zip_ref is not None:
                with zip_ref:
                    yield zip_ref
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
