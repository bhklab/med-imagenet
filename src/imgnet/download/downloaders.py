import os
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote, urlparse

import requests
import s3fs
from tqdm import tqdm
from tqdm.auto import tqdm as _tqdm

from imgnet.download.archive_listing import (
    ArchiveListJob,
    list_archives_parallel,
)
from imgnet.download.base import BaseDownloader
from imgnet.download.utils import (
    _TIMEOUT,
    _contains_subpath,
    _download_http_file,
    _http_session,
    archive_instance_ids,
    matching_instance_ids,
)
from imgnet.loggers import logger, tqdm_logging_redirect
from imgnet.utils import RemoteArchive, get_idc_client
from imgnet.utils.archive import is_split_zip_volume, split_zip_groups

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, hf_hub_url, snapshot_download


def _split_part_urls(
    file_name: str,
    groups: dict[str, list[str]],
    url_for: Callable[[str], str],
) -> list[str] | None:
    """Return part URLs when ``file_name`` is the ``.zip`` of a split archive."""
    part_names = groups.get(file_name)
    if not part_names:
        return None
    return [url_for(part) for part in part_names]


def _split_archive_list_job(
    logical_name: str,
    groups: dict[str, list[str]],
    url_for: Callable[[str], str],
    *,
    listing_revision: str | None = None,
) -> ArchiveListJob | None:
    part_names = groups.get(logical_name)
    if not part_names:
        return None
    return ArchiveListJob(
        url=url_for(part_names[-1]),
        extension=".zip",
        name=PurePosixPath(logical_name).name,
        parts=[url_for(part) for part in part_names],
        listing_revision=listing_revision,
    )


def _split_archive_member_ids(
    logical_name: str,
    groups: dict[str, list[str]],
    url_for: Callable[[str], str],
) -> list[str]:
    job = _split_archive_list_job(logical_name, groups, url_for)
    if job is None:
        return []
    archive = RemoteArchive(
        job.url,
        job.extension,
        name=job.name,
        parts=job.parts,
    )
    return archive_instance_ids(logical_name, archive.members)


def _extract_logical_split_archives(
    groups: dict[str, list[str]],
    present: set[str],
    url_for: Callable[[str], str],
    remaining: set[str],
    output_path: Path,
) -> set[str]:
    extracted: set[str] = set()
    for logical_name, part_names in groups.items():
        if logical_name in present:
            continue
        if not remaining:
            break
        extracted |= _extract_archive_ids(
            url_for(part_names[-1]),
            logical_name,
            remaining,
            output_path,
            parts=[url_for(part) for part in part_names],
        )
    return extracted


def _url_relative_path(url: str) -> PurePosixPath:
    """Return the URL path without the leading slash."""
    path = PurePosixPath(urlparse(url).path)
    if path.is_absolute():
        return PurePosixPath(*path.parts[1:])
    return path


def _extract_archive_ids(
    url: str,
    archive_path: str,
    instance_ids: set[str],
    output_path: Path,
    parts: list[str] | None = None,
) -> set[str]:
    """Extract instance ids that belong to ``archive_path``."""
    matched = matching_instance_ids(archive_path, instance_ids)
    if not matched:
        return set()
    archive = RemoteArchive(
        url,
        RemoteArchive.require_extension(archive_path),
        name=PurePosixPath(archive_path).name,
        parts=parts,
    )
    extracted = archive.extract(
        filenames=sorted(matched), output_path=output_path
    )
    return set(extracted)


def _parallel_archive_instance_ids(
    jobs: list[tuple[str, ArchiveListJob]],
) -> list[str]:
    if not jobs:
        return []
    inner_lists = list_archives_parallel([job for _, job in jobs])
    expanded: list[str] = []
    for (archive_path, _), inner in zip(jobs, inner_lists, strict=True):
        expanded.extend(archive_instance_ids(archive_path, inner))
    return expanded


def _member_names(file_name: str, inner_members: list[str]) -> list[str]:
    """Return archive members without a repeated archive stem."""
    stem = RemoteArchive.archive_stem(file_name)
    names: list[str] = []
    for member in inner_members:
        member_path = PurePosixPath(member)
        if member_path.parts and member_path.parts[0] == stem:
            remainder = PurePosixPath(*member_path.parts[1:])
            names.append(remainder.as_posix() if remainder.parts else member)
        else:
            names.append(member)
    return names


def _download_single_url(
    url: str,
    output_path: Path,
    instance_ids: list[str] | None,
    source_label: str,
) -> None:
    """Download one URL into ``output_path`` using the file's own name.

    The URL is the whole source, so directory segments in the URL are not
    recreated. A requested archive member is written at
    ``output_path/<instance id>``. The id may be the bare member path
    (``s0001/mri.nii.gz``) or start with the archive stem
    (``CancerVerse_Label/CancerVerse/...``); the index uses both.
    """
    output_path.mkdir(parents=True, exist_ok=True)
    file_name = _url_relative_path(url).name
    destination = output_path / file_name

    if instance_ids is None:
        logger.info(f"Downloading all files from {source_label} {url}")
        _download_http_file(url=url, out_file=destination, desc=file_name)
        return

    remaining = set(instance_ids)
    logger.info(
        f"Downloading {len(remaining)} files from {source_label} {url}"
    )
    if file_name in remaining:
        _download_http_file(url=url, out_file=destination, desc=file_name)
        remaining.remove(file_name)

    if RemoteArchive.is_supported_archive(file_name) and remaining:
        archive = RemoteArchive(
            url, RemoteArchive.require_extension(file_name)
        )
        extracted = archive.extract(
            filenames=sorted(remaining),
            output_path=output_path,
            keep_stem=False,
        )
        remaining -= set(extracted)

    if remaining:
        logger.warning(
            f"Instance IDs {sorted(remaining)} not found in {source_label}"
        )


def _single_url_members(url: str) -> list[str]:
    file_name = _url_relative_path(url).name
    if not file_name:
        return []
    if RemoteArchive.is_supported_archive(file_name):
        archive = RemoteArchive(
            url, RemoteArchive.require_extension(file_name)
        )
        members = archive.members
        return list(
            dict.fromkeys(
                [
                    file_name,
                    *_member_names(file_name, members),
                    *archive_instance_ids(file_name, members),
                ]
            )
        )
    return [file_name]


class HuggingFaceDownloader(BaseDownloader):
    def __init__(self, repo_id: str, revision: str | None = None) -> None:
        """Download a Hugging Face dataset.

        ``revision`` defaults to None, which is today's behaviour and what
        collection data sources rely on. Index downloads pass a resolved
        commit so the file listing, archive URLs, and snapshot all use the
        same revision. Listing the latest files and then downloading
        another revision would mix the two.
        """
        self.repo_id = repo_id
        self.revision = revision

    def download(  # noqa: PLR0912
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download from Hugging Face. Here instance_ids is a list of filenames to download."""

        archives_needed: dict[str, set[str]] = {}
        split_groups: dict[str, list[str]] = {}

        if instance_ids is None:
            logger.info(
                f"Downloading all instances from Hugging Face repository {self.repo_id}"
            )
            files_to_download = self._top_level_members
            remaining: set[str] = set(files_to_download)
        else:
            logger.info(
                f"Downloading {len(instance_ids)} instances from Hugging Face repository {self.repo_id}"
            )
            files_to_download = []
            remaining = set(instance_ids)
            top_level = self._top_level_members
            split_groups = split_zip_groups(top_level)

            for file_name in top_level:
                if file_name in remaining:
                    files_to_download.append(file_name)
                    remaining.discard(file_name)
                    continue

                if is_split_zip_volume(file_name):
                    continue

                if (
                    file_name in split_groups
                    or RemoteArchive.is_supported_archive(file_name)
                ):
                    archive_path = PurePosixPath(
                        RemoteArchive.strip_extension(file_name)
                    )

                    matched: set[str] = set()
                    for instance_id in remaining:
                        if _contains_subpath(instance_id, archive_path):
                            archives_needed.setdefault(file_name, set()).add(
                                instance_id
                            )
                            matched.add(instance_id)

                    remaining -= matched

            for logical_name, _part_names in split_groups.items():
                if logical_name in top_level:
                    continue
                archive_path = PurePosixPath(
                    RemoteArchive.strip_extension(logical_name)
                )
                matched = {
                    instance_id
                    for instance_id in remaining
                    if _contains_subpath(instance_id, archive_path)
                }
                if matched:
                    archives_needed[logical_name] = matched
                    remaining -= matched

            if remaining:
                msg = f"Instance IDs {sorted(remaining)} not found in Hugging Face repository {self.repo_id}"
                logger.warning(msg)

        def hf_file_url(name: str) -> str:
            return hf_hub_url(
                repo_id=self.repo_id,
                filename=name,
                repo_type="dataset",
                revision=self.revision,
            )

        for file_name, instance_paths in archives_needed.items():
            archive = RemoteArchive(
                hf_file_url(file_name),
                RemoteArchive.require_extension(file_name),
                parts=_split_part_urls(file_name, split_groups, hf_file_url),
            )
            extracted = archive.extract(
                filenames=sorted(instance_paths), output_path=output_path
            )

            missing = instance_paths - set(extracted)
            if missing:
                logger.warning(
                    f"Instance IDs {sorted(missing)} not found in {file_name}"
                )

        if len(files_to_download) > 0:
            with tqdm_logging_redirect():
                snapshot_kwargs = dict(kwargs)
                snapshot_kwargs["revision"] = self.revision
                snapshot_download(
                    repo_id=self.repo_id,
                    local_dir=output_path,
                    tqdm_class=_tqdm,
                    allow_patterns=files_to_download,
                    repo_type="dataset",
                    **snapshot_kwargs,
                )

    @property
    def size(self) -> float:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.dataset_info(self.repo_id, revision=self.revision)
        used_storage = info.used_storage
        if used_storage is None:
            return 0.0
        return round(
            float(used_storage) / 1000 / 1000 / 1000, 2
        )  # convert to GB

    @property
    def members(self) -> list[str]:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.dataset_info(self.repo_id, revision=self.revision)
        siblings = info.siblings or []
        top_level = [sibling.rfilename for sibling in siblings]
        groups = split_zip_groups(top_level)

        def hf_file_url(name: str) -> str:
            return hf_hub_url(
                repo_id=self.repo_id,
                filename=name,
                repo_type="dataset",
                revision=self.revision,
            )

        members: list[str] = []
        list_jobs: list[tuple[str, ArchiveListJob]] = []
        listed_splits: set[str] = set()
        for file_name in top_level:
            if is_split_zip_volume(file_name):
                members.append(file_name)
                continue
            members.append(file_name)
            if file_name in groups:
                listed_splits.add(file_name)
                job = _split_archive_list_job(
                    file_name,
                    groups,
                    hf_file_url,
                    listing_revision=self.revision,
                )
                if job is not None:
                    list_jobs.append((file_name, job))
                continue
            if not RemoteArchive.is_supported_archive(file_name):
                continue
            list_jobs.append(
                (
                    file_name,
                    ArchiveListJob(
                        url=hf_file_url(file_name),
                        extension=RemoteArchive.require_extension(file_name),
                        name=file_name,
                        listing_revision=self.revision,
                    ),
                )
            )

        for logical_name in groups:
            if logical_name in listed_splits:
                continue
            job = _split_archive_list_job(
                logical_name,
                groups,
                hf_file_url,
                listing_revision=self.revision,
            )
            if job is not None:
                list_jobs.append((logical_name, job))

        members.extend(_parallel_archive_instance_ids(list_jobs))
        return members

    @property
    def _top_level_members(self) -> list[str]:
        """List top-level filenames in the repo without opening any archives."""

        api = HfApi()
        info = api.dataset_info(self.repo_id, revision=self.revision)
        siblings = info.siblings or []
        return [sibling.rfilename for sibling in siblings]


class ZenodoDownloader(BaseDownloader):
    def __init__(self, record_id: str) -> None:
        self.record_id = record_id
        self.url = "https://zenodo.org/api/records"

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download files from Zenodo. Here instance_ids is a list of filenames to download."""
        output_path.mkdir(parents=True, exist_ok=True)
        files = self.files_info
        groups = split_zip_groups([file_info["key"] for file_info in files])
        file_urls = {
            file_info["key"]: file_info["links"]["self"] for file_info in files
        }

        if instance_ids is None:
            files_to_download = files
            logger.info(
                f"Downloading all files from Zenodo record {self.record_id}"
            )
        else:
            logger.info(
                f"Downloading {len(instance_ids)} files from Zenodo record {self.record_id}"
            )
            remaining = set(instance_ids)
            files_to_download = []

            for file_info in files:
                file_name = file_info["key"]
                if file_name in remaining:
                    files_to_download.append(file_info)
                    remaining.remove(file_name)
                    continue

                if is_split_zip_volume(file_name):
                    continue

                if file_name in groups and remaining:
                    remaining -= _extract_archive_ids(
                        file_urls[groups[file_name][-1]],
                        file_name,
                        remaining,
                        output_path,
                        parts=[file_urls[part] for part in groups[file_name]],
                    )
                elif (
                    RemoteArchive.is_supported_archive(file_name) and remaining
                ):
                    remaining -= _extract_archive_ids(
                        file_info["links"]["self"],
                        file_name,
                        remaining,
                        output_path,
                    )

            file_keys = {file_info["key"] for file_info in files}
            remaining -= _extract_logical_split_archives(
                groups,
                file_keys,
                file_urls.__getitem__,
                remaining,
                output_path,
            )

            if remaining:
                msg = f"Instance IDs {sorted(remaining)} not found in Zenodo record {self.record_id}"
                logger.warning(msg)

        for file_info in files_to_download:
            _download_http_file(
                url=file_info["links"]["self"],
                out_file=output_path / file_info["key"],
                desc=file_info["key"],
                size=file_info["size"],
            )

    @property
    def files_info(self) -> list[dict]:
        session = _http_session()
        resp = session.get(f"{self.url}/{self.record_id}", timeout=_TIMEOUT)
        resp.raise_for_status()
        files = resp.json()["files"]
        if len(files) == 0:
            msg = f"No files found for Zenodo record {self.record_id}"
            raise FileNotFoundError(msg)

        return files

    @property
    def size(self) -> float:
        size = float(sum(f["size"] for f in self.files_info))
        return round(size / 1000 / 1000 / 1000, 2)  # convert to GB

    @property
    def members(self) -> list[str]:
        files = self.files_info
        groups = split_zip_groups([file_info["key"] for file_info in files])
        file_urls = {
            file_info["key"]: file_info["links"]["self"] for file_info in files
        }

        updated_file_names: list[str] = []
        list_jobs: list[tuple[str, ArchiveListJob]] = []
        listed_splits: set[str] = set()
        for file_info in files:
            file_name = file_info["key"]
            updated_file_names.append(file_name)
            if is_split_zip_volume(file_name):
                continue
            if file_name in groups:
                listed_splits.add(file_name)
                job = _split_archive_list_job(
                    file_name,
                    groups,
                    file_urls.__getitem__,
                    listing_revision=file_info.get("checksum"),
                )
                if job is not None:
                    list_jobs.append((file_name, job))
                continue
            if RemoteArchive.is_supported_archive(file_name):
                list_jobs.append(
                    (
                        file_name,
                        ArchiveListJob(
                            url=file_info["links"]["self"],
                            extension=RemoteArchive.require_extension(
                                file_name
                            ),
                            name=file_name,
                            listing_revision=file_info.get("checksum"),
                        ),
                    )
                )

        for logical_name in groups:
            if logical_name in listed_splits:
                continue
            job = _split_archive_list_job(
                logical_name, groups, file_urls.__getitem__
            )
            if job is not None:
                list_jobs.append((logical_name, job))

        updated_file_names.extend(_parallel_archive_instance_ids(list_jobs))
        return list(dict.fromkeys(updated_file_names))


class DropboxDownloader(BaseDownloader):
    def __init__(self, url: str) -> None:
        self.url = url.replace("dl=0", "dl=1").replace(
            "www.dropbox.com", "dl.dropboxusercontent.com"
        )

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download from Dropbox. Supports selecting specific instance_ids from archives."""
        _download_single_url(
            self.url, output_path, instance_ids, "Dropbox source"
        )

    @property
    def size(self) -> float:
        with requests.get(self.url, stream=True) as r:
            r.raise_for_status()
            size = float(r.headers.get("content-length", 0))
            return round(size / 1000 / 1000 / 1000, 2)  # convert to GB

    @property
    def members(self) -> list[str]:
        return _single_url_members(self.url)


class HttpDownloader(BaseDownloader):
    def __init__(self, url: str) -> None:
        self.url = url

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download from a direct HTTP(S) URL. Supports selecting instance_ids from archives."""
        _download_single_url(
            self.url, output_path, instance_ids, "HTTP source"
        )

    @property
    def size(self) -> float:
        with requests.get(self.url, stream=True) as r:
            r.raise_for_status()
            size = float(r.headers.get("content-length", 0))
            return round(size / 1000 / 1000 / 1000, 2)  # convert to GB

    @property
    def members(self) -> list[str]:
        return _single_url_members(self.url)


class S3Downloader(BaseDownloader):
    def __init__(self, bucket_name: str) -> None:
        self.bucket_name = bucket_name
        self.fs = s3fs.S3FileSystem(anon=True)

    def _object_key(self, file_path: str) -> str:
        path = file_path.removeprefix("s3://")
        prefix = f"{self.bucket_name}/"
        if path.startswith(prefix):
            return path[len(prefix) :]
        return path

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        output_path.mkdir(parents=True, exist_ok=True)
        all_bucket_files = self.fs.find(self.bucket_name)
        files_to_download = all_bucket_files
        key_urls = {
            self._object_key(file_path): f"s3://{file_path}"
            for file_path in all_bucket_files
        }
        groups = split_zip_groups(list(key_urls))

        if instance_ids is not None:
            remaining = set(instance_ids)
            files_to_download = []

            for file_path in all_bucket_files:
                key = self._object_key(file_path)
                file_name = Path(key).name
                if (
                    key in remaining
                    or file_path in remaining
                    or file_name in remaining
                ):
                    files_to_download.append(file_path)
                    remaining.discard(key)
                    remaining.discard(file_path)
                    remaining.discard(file_name)
                    continue

                if is_split_zip_volume(key):
                    continue

                if key in groups and remaining:
                    remaining -= _extract_archive_ids(
                        key_urls[groups[key][-1]],
                        key,
                        remaining,
                        output_path,
                        parts=[key_urls[part] for part in groups[key]],
                    )
                elif RemoteArchive.is_supported_archive(key) and remaining:
                    remaining -= _extract_archive_ids(
                        f"s3://{file_path}",
                        key,
                        remaining,
                        output_path,
                    )

            remaining -= _extract_logical_split_archives(
                groups,
                {
                    self._object_key(file_path)
                    for file_path in all_bucket_files
                },
                key_urls.__getitem__,
                remaining,
                output_path,
            )

            if remaining:
                msg = f"Instance IDs {sorted(remaining)} not found in S3 bucket {self.bucket_name}"
                logger.warning(msg)

        for file_path in files_to_download:
            size = self.fs.info(file_path)["size"]
            out_file = output_path / self._object_key(file_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

            with tqdm(  # noqa: SIM117
                total=size, unit="B", unit_scale=True, desc=out_file.name
            ) as pbar:
                with self.fs.open(file_path, "rb") as remote:
                    with out_file.open("wb") as local:
                        while True:
                            chunk = remote.read(2**20)
                            if not chunk:
                                break
                            local.write(chunk)
                            pbar.update(len(chunk))

    @property
    def size(self) -> float:
        size = float(
            sum(
                self.fs.info(file_path)["size"]
                for file_path in self.fs.find(self.bucket_name)
            )
        )
        return round(size / 1000 / 1000 / 1000, 2)  # convert to GB

    @property
    def members(self) -> list[str]:
        paths = self.fs.find(self.bucket_name)
        key_urls = {
            self._object_key(file_path): f"s3://{file_path}"
            for file_path in paths
        }
        groups = split_zip_groups(list(key_urls))

        expanded_members: list[str] = []
        list_jobs: list[tuple[str, ArchiveListJob]] = []
        listed_splits: set[str] = set()
        for file_path in paths:
            key = self._object_key(file_path)
            expanded_members.append(key)
            if is_split_zip_volume(key):
                continue
            if key in groups:
                listed_splits.add(key)
                job = _split_archive_list_job(
                    key, groups, key_urls.__getitem__
                )
                if job is not None:
                    list_jobs.append((key, job))
                continue
            if RemoteArchive.is_supported_archive(key):
                list_jobs.append(
                    (
                        key,
                        ArchiveListJob(
                            url=f"s3://{file_path}",
                            extension=RemoteArchive.require_extension(key),
                            name=key,
                        ),
                    )
                )

        for logical_name in groups:
            if logical_name in listed_splits:
                continue
            job = _split_archive_list_job(
                logical_name, groups, key_urls.__getitem__
            )
            if job is not None:
                list_jobs.append((logical_name, job))

        expanded_members.extend(_parallel_archive_instance_ids(list_jobs))
        return list(dict.fromkeys(expanded_members))


class IDCDownloader(BaseDownloader):
    def __init__(self, collection_id: str) -> None:
        self.collection_id = (
            collection_id.lower().replace(" ", "_").replace("-", "_")
        )
        self.client = get_idc_client()

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download from IDC. Here instance_ids is a list of series UIDs to download."""

        if instance_ids is not None:
            if not all(
                instance_id in self.members for instance_id in instance_ids
            ):
                msg = f"Instance IDs {instance_ids} not found in IDC collection {self.collection_id}"
                raise ValueError(msg)
            series_uids = instance_ids
        else:
            logger.warning(
                f"No instance IDs provided, downloading all series from IDC collection {self.collection_id}"
            )
            series_uids = self.members

        output_path.mkdir(parents=True, exist_ok=True)
        with tqdm_logging_redirect():
            self.client.download_dicom_series(
                series_uids,
                output_path,
                dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
            )

    @property
    def size(self) -> float:
        size = float(
            self.client.collection_summary.loc[
                self.collection_id, "series_size_MB"
            ]
        )
        return round(size / 1000, 2)  # convert to GB

    @property
    def members(self) -> list[str]:
        query = f"""
        SELECT
            collection_id,
            SeriesInstanceUID
        from index
        where collection_id = '{self.collection_id}'
        """
        return cast(
            "list[str]",
            self.client.sql_query(query)["SeriesInstanceUID"].tolist(),
        )


class GitHubDownloader(BaseDownloader):
    def __init__(self, repo_id: str, revision: str | None = None) -> None:
        """
        Initialize GitHub downloader.

        Args:
            repo_id: GitHub repository in format "owner/repo"
            revision: Branch, tag or commit. None keeps the default branch.
        """
        self.repo_id = repo_id
        self.revision = revision
        self._api_base = "https://api.github.com/repos"
        self._raw_base = "https://raw.githubusercontent.com"
        self._cache: dict[str, Any] = {}  # Simple cache for API responses

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Download from GitHub repository."""

        output_path.mkdir(parents=True, exist_ok=True)

        if instance_ids is None:
            logger.info(
                f"Downloading all files from GitHub repository {self.repo_id}"
            )
            files_to_download = self._repository_files()
        else:
            logger.info(
                f"Downloading {len(instance_ids)} instances from GitHub repository {self.repo_id}"
            )
            remaining = set(instance_ids)
            files_to_download = []
            repo_files = self._repository_files()
            groups = split_zip_groups(repo_files)

            for file_path in repo_files:
                if file_path in remaining:
                    files_to_download.append(file_path)
                    remaining.remove(file_path)
                    continue

                if is_split_zip_volume(file_path):
                    continue

                if file_path in groups and remaining:
                    part_names = groups[file_path]
                    remaining -= _extract_archive_ids(
                        self._get_raw_url(part_names[-1]),
                        file_path,
                        remaining,
                        output_path,
                        parts=[self._get_raw_url(part) for part in part_names],
                    )
                elif (
                    RemoteArchive.is_supported_archive(file_path) and remaining
                ):
                    remaining -= _extract_archive_ids(
                        self._get_raw_url(file_path),
                        file_path,
                        remaining,
                        output_path,
                    )

            remaining -= _extract_logical_split_archives(
                groups,
                set(repo_files),
                self._get_raw_url,
                remaining,
                output_path,
            )

            if remaining:
                logger.warning(
                    f"Instance IDs {sorted(remaining)} not found in GitHub repository {self.repo_id}"
                )

        # Download all collected files
        if files_to_download:
            self._download_files(files_to_download, output_path)

    def _download_files(self, files: list[str], output_path: Path) -> None:
        """Download a list of files from GitHub preserving directory structure."""

        for file_path in tqdm(files, desc="Downloading files"):
            local_file_path = output_path / file_path
            local_file_path.parent.mkdir(parents=True, exist_ok=True)

            # Get the raw content URL
            raw_url = self._get_raw_url(file_path)

            try:
                # Stream download for large files
                response = requests.get(raw_url, stream=True)
                response.raise_for_status()

                # Get total size for progress bar
                total_size = int(response.headers.get("content-length", 0))

                # Download with progress
                with (
                    local_file_path.open("wb") as f,
                    tqdm(
                        total=total_size,
                        unit="B",
                        unit_scale=True,
                        desc=f"Downloading {Path(file_path).name}",
                        leave=False,
                    ) as pbar,
                ):
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            except requests.exceptions.RequestException as e:
                logger.error(f"Failed to download {file_path}: {e}")
                # Remove partially downloaded file
                if local_file_path.exists():
                    local_file_path.unlink()
                raise

    def _ref(self) -> str:
        """Branch, tag or commit used for listing and raw file URLs."""
        if self.revision is not None:
            return self.revision
        return self._get_default_branch()

    def _get_raw_url(self, file_path: str) -> str:
        """Get the raw content URL for a file."""
        ref = quote(self._ref(), safe="")
        path = quote(file_path, safe="/")
        return f"{self._raw_base}/{self.repo_id}/{ref}/{path}"

    def _get_default_branch(self) -> str:
        """Get the default branch of the repository."""
        cache_key = "default_branch"
        if cache_key in self._cache:
            return self._cache[cache_key]

        url = f"{self._api_base}/{self.repo_id}"
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

        branch = data.get("default_branch", "main")
        self._cache[cache_key] = branch
        return branch

    @property
    def size(self) -> float:
        """Return the size of the repository in GB."""
        cache_key = "size"
        if cache_key in self._cache:
            return self._cache[cache_key]

        url = f"{self._api_base}/{self.repo_id}"
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            # GitHub API returns size in KB
            size_kb = data.get("size", 0)
            size_gb = size_kb / 1000 / 1000  # Convert KB to GB

            result = round(size_gb, 2)
            self._cache[cache_key] = result
            return result
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to get repository size: {e}")
            return 0.0

    def _repository_files(self) -> list[str]:
        """Return blob paths in the repository, without opening archives."""
        cache_key = "files"
        if cache_key in self._cache:
            return self._cache[cache_key]

        ref = self._ref()
        url = (
            f"{self._api_base}/{self.repo_id}/git/trees/"
            f"{quote(ref, safe='')}?recursive=1"
        )

        # A failed or partial listing must not pass for the repository's
        # contents: it would become an index without these files.
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if data.get("truncated"):
            msg = (
                f"GitHub truncated the tree listing of {self.repo_id}@{ref}, "
                "so the file list would be incomplete"
            )
            raise RuntimeError(msg)
        files = [
            item["path"]
            for item in data.get("tree", [])
            if item.get("type") == "blob"
        ]
        self._cache[cache_key] = files
        return files

    @property
    def members(self) -> list[str]:
        """Return selectable instance ids, including files inside archives."""
        cache_key = "members"
        if cache_key in self._cache:
            return self._cache[cache_key]

        repo_files = self._repository_files()
        groups = split_zip_groups(repo_files)

        expanded: list[str] = []
        list_jobs: list[tuple[str, ArchiveListJob]] = []
        listed_splits: set[str] = set()
        for file_path in repo_files:
            expanded.append(file_path)
            if is_split_zip_volume(file_path):
                continue
            if file_path in groups:
                listed_splits.add(file_path)
                job = _split_archive_list_job(
                    file_path, groups, self._get_raw_url
                )
                if job is not None:
                    list_jobs.append((file_path, job))
                continue
            if not RemoteArchive.is_supported_archive(file_path):
                continue
            list_jobs.append(
                (
                    file_path,
                    ArchiveListJob(
                        url=self._get_raw_url(file_path),
                        extension=RemoteArchive.require_extension(file_path),
                        name=file_path,
                    ),
                )
            )

        for logical_name in groups:
            if logical_name in listed_splits:
                continue
            job = _split_archive_list_job(
                logical_name, groups, self._get_raw_url
            )
            if job is not None:
                list_jobs.append((logical_name, job))

        expanded.extend(_parallel_archive_instance_ids(list_jobs))
        self._cache[cache_key] = expanded
        return expanded

    def _get_file_size(self, file_path: str) -> int:
        """Get the size of a specific file."""
        # First try to get from members list with sizes
        url = f"{self._api_base}/{self.repo_id}/contents/{file_path}"
        params = {"ref": self.revision} if self.revision is not None else None
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            return data.get("size", 0)
        except requests.exceptions.RequestException:
            return 0


class CompositeDownloader(BaseDownloader):
    def __init__(self, downloaders: list[BaseDownloader]) -> None:
        self.downloaders = downloaders
        self._size: float | None = None
        self._members: list[str] | None = None

    @property
    def members(self) -> list[str]:
        if self._members is None:
            result = []
            for downloader in self.downloaders:
                result.extend(downloader.members)
            self._members = result
        return self._members  # Always return, even if empty

    @property
    def size(self) -> float:
        if self._size is None:
            self._size = round(
                sum(downloader.size for downloader in self.downloaders), 2
            )
        return self._size

    def download(
        self,
        output_path: Path,
        instance_ids: list[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """
        Download from all sources.

        If instance_ids is provided, each downloader will only download files
        that match the requested IDs. IDs not found in any source are ignored.
        """
        output_path.mkdir(parents=True, exist_ok=True)
        if instance_ids is None:
            for downloader in self.downloaders:
                downloader.download(output_path, **kwargs)
        else:
            for downloader in self.downloaders:
                members = downloader.members
                ids = [i for i in instance_ids if i in members]
                logger.info(
                    f"members for {type(self.downloaders)}: \n {members}"
                )
                logger.info(f"ids accepted: {ids}")
                if len(ids) > 0:
                    downloader.download(
                        output_path, instance_ids=ids, **kwargs
                    )
