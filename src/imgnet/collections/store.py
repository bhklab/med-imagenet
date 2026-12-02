import functools
import operator
import shutil
from collections.abc import Iterable
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import orjson
import pandas as pd
import pyarrow.dataset as ds
from tqdm import tqdm

from imgnet.collections.counts import (
    COUNT_COLUMNS,
    SampleCounts,
    count_samples,
)
from imgnet.collections.revision import (
    INDEX_REPO_ID,
    REVISION_FILENAME,
    IndexRevision,
    read_index_revision,
    resolve_revision,
    utc_timestamp,
    write_index_revision,
)
from imgnet.collections.source import (
    FileType,
    SourceConfig,
    TCIASource,

    source_adapter,
)
from imgnet.collections.utils import (
    _default_indexed_datasets_path,
    _fetch_collection_description_tcia,
)
from imgnet.download import BaseDownloader, HuggingFaceDownloader

from imgnet.loggers import logger, tqdm_logging_redirect

from imgnet.utils import get_idc_client


def _download_index(path: Path, revision: str | None) -> None:
    """Replace ``path`` with one resolved index commit.

    The revision is resolved before the existing folder is deleted. A typo
    or a network error then leaves the current index in place.
    """
    sha, title = resolve_revision(revision)
    logger.info(
        "Downloading index %s @ %s (%s) to %s",
        INDEX_REPO_ID,
        sha[:12],
        title,
        path,
    )

    if path.exists():
        shutil.rmtree(path)
        logger.warning(
            "Deleted existing indexed datasets directory at %s.",
            path.resolve(),
        )

    download_dir = path.parent
    download_dir.mkdir(parents=True, exist_ok=True)

    # Pass the resolved sha, not the user's branch name. A branch can move
    # between this check and the file listing.
    downloader = HuggingFaceDownloader(INDEX_REPO_ID, revision=sha)
    downloader.download(
        output_path=download_dir,
        ignore_patterns=[".git*"],
        force_download=True,
    )

    record = IndexRevision(
        repo_id=INDEX_REPO_ID,
        requested_revision=revision,
        commit_sha=sha,
        commit_title=title,
        downloaded_at=utc_timestamp(),
    )
    write_index_revision(path, record)


def _require_local_revision(path: Path, revision: str | None) -> None:
    """Raise when ``revision`` is not the commit already stored at ``path``.

    ``revision is None`` keeps the folder as it is. A different commit is
    not downloaded over the folder: it may be the user's only copy of a
    frozen snapshot.
    """
    if revision is None:
        return

    sha, _title = resolve_revision(revision)
    local = read_index_revision(path)
    local_sha = local.commit_sha if local is not None else None
    if local_sha == sha:
        return

    shown = local_sha if local_sha is not None else "an unknown revision"
    message = (
        f"Local index at {path} is at {shown}, not {sha}. "
        f"Run: imgnet update-index --revision {revision}"
    )
    raise ValueError(message)


def _log_loaded_index(path: Path, record: IndexRevision | None) -> None:
    """Log the commit once, whether it was just downloaded or reused."""
    if record is None:
        logger.info(
            "Index at %s: revision unknown (no %s). "
            "Run 'imgnet update-index' to record it.",
            path,
            REVISION_FILENAME,
        )
        return

    logger.info(
        "Index %s @ %s (%s) at %s",
        record.repo_id,
        record.commit_sha[:12],
        record.commit_title,
        path,
    )


def _unknown_collection_message(known: list[str], name: str) -> str:
    """Build an error message with optional fuzzy name suggestions."""
    folded = name.casefold()
    case_match = next(
        (candidate for candidate in known if candidate.casefold() == folded),
        None,
    )

    # Case-only differences lose to difflib, so an exact casefold hit wins.
    if case_match is not None:
        suggestions = [case_match]
    else:
        suggestions = get_close_matches(name, known, n=5, cutoff=0.42)

    parts = [f"Unknown collection {name!r}."]
    if suggestions:
        parts.append("Did you mean: " + ", ".join(suggestions) + "?")
    else:
        parts.append("Inspect IndexedDatasets.collections for valid names.")
    return " ".join(parts)


class IndexedDatasets:
    """Read-only accessor for the indexed_datasets directory.

    Parameters
    ----------
    path : Path | str | None
        Path to the ``indexed_datasets`` directory.
        If not provided, the default index location is used, and the index
        is downloaded when that folder is missing.
    force_download : bool
        If true, the indexed datasets will be downloaded even if they already exist.
    revision : str | None
        Commit hash, tag, or branch to download. ``None`` means the latest
        commit. When the folder already exists and ``force_download`` is
        false, a revision other than the stored commit raises ``ValueError``
        instead of downloading again.
    """

    # ---- core data access ----

    def __init__(
        self,
        path: Path | str | None = None,
        force_download: bool = False,
        revision: str | None = None,
    ) -> None:
        if path is None:
            path = _default_indexed_datasets_path()

        path = Path(path)
        logger.info(f"Indexed datasets path: {path.resolve()}")

        if not path.exists() or force_download:
            _download_index(path, revision)
        else:
            _require_local_revision(path, revision)

        self.path = path
        self._collection_cache: dict[str, "Collection"] = {}
        self.revision: IndexRevision | None = read_index_revision(path)
        _log_loaded_index(path, self.revision)

    @property
    def summary_path(self) -> Path:
        return self.path / "collections_summary.json"

    @property
    def collections(self) -> list[str]:
        """Collection names derived from subdirectories of ``indexed_datasets/``."""
        return sorted(
            folder.name
            for folder in self.path.iterdir()
            if folder.is_dir() and (folder / "parquet").is_dir()
        )

    def get_collection(self, name: str) -> "Collection":
        """Return a cached Collection for the given name. Validates that the collection exists."""
        if name not in self.collections:
            error_message = _unknown_collection_message(self.collections, name)
            logger.error(error_message)
            raise ValueError(error_message)
        if name not in self._collection_cache:
            self._collection_cache[name] = Collection(
                name=name, path=self.path / name
            )
        return self._collection_cache[name]

    @property
    def modalities(self) -> list[str]:
        """Sorted union of hive partition modalities across collections."""
        names: set[str] = set()
        for collection in self.collections:
            names.update(self.get_collection(collection).modalities)
        return sorted(names)

    def index(self, collection: str) -> pd.DataFrame:
        """Return the full Parquet index for *collection* as a DataFrame (all partitions)."""
        return self.get_collection(collection).index

    def source_config(self, collection: str) -> SourceConfig:
        """Return the validated ``source.json`` for *collection*.

        Falls back to ``TCIASource()`` (DICOM/TCIA defaults) when no
        ``source.json`` exists, keeping backwards compatibility with
        collections that predate this file.
        """
        return self.get_collection(collection).source_config

    def file_type(self, collection: str) -> FileType:
        """Return the ``FileType`` for *collection*."""
        return self.get_collection(collection).file_type

    def collection_size(self, collection: str) -> float:
        """Return the size of *collection* in GB."""
        return self.get_collection(collection).collection_size

    def description(self, collection: str) -> str:
        """Return the description of *collection*."""
        return self.get_collection(collection).description

    def supported_query_tags(self, collection: str) -> dict[str, list[str]]:
        """Return supported query tags per modality for *collection*."""
        return self.get_collection(collection).supported_query_tags

    def downloader(self, collection: str) -> BaseDownloader:
        """Return the downloader for *collection*."""
        return self.get_collection(collection).downloader

    # ---- summary ----

    def summary(self, update: bool = False) -> dict:
        """Return ``collections_summary.json``, building it if needed.

        With ``update``, or when the file doesn't exist, every entry is
        rebuilt, which also looks up each collection's size online. A file
        built by an older client has no sample counts; those are computed
        from the local Parquet files and saved back to the file.
        """
        if not self.summary_path.exists() or update:
            logger.info(
                "Collections summary not found or update is True. Building new summary."
            )
            collection_db = self._build_collection_db()
            self._write_summary(collection_db)
            return collection_db
        logger.info("Loading collections summary from %s.", self.summary_path)
        collection_db = orjson.loads(self.summary_path.read_bytes())
        if self._add_missing_sample_counts(collection_db):
            self._write_summary(collection_db)
        return collection_db

    def _write_summary(self, collection_db: dict) -> None:
        try:
            self.summary_path.write_bytes(orjson.dumps(collection_db))
        except OSError as e:
            logger.warning(
                "Could not save the collections summary to %s: %s",
                self.summary_path,
                e,
            )

    def _add_missing_sample_counts(self, collection_db: dict) -> bool:
        """Add sample counts to entries that lack them. Returns whether any changed."""
        local = set(self.collections)
        missing = [
            name
            for name, entry in collection_db.items()
            if name in local
            and not SampleCounts.__required_keys__ <= entry.keys()
        ]
        if not missing:
            return False
        logger.info(
            "Counting samples for %d collection(s) from the local index.",
            len(missing),
        )
        with tqdm_logging_redirect():
            for name in tqdm(missing, desc="Counting samples"):
                collection_db[name].update(
                    self.get_collection(name).sample_counts
                )
        return True

    def _build_collection_db(self) -> dict:
        collection_db = {}
        with tqdm_logging_redirect():
            for collection in tqdm(
                self.collections,
                desc="Building collections summary",
                total=len(self.collections),
            ):
                logger.info("Building collection summary for %s.", collection)
                collection_db[collection] = self.get_collection(
                    collection
                ).build_summary_entry()
        return collection_db


class Collection:
    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = path
        # Parent of ``.../<collection>/`` is the indexed-datasets root (``collections_summary.json``).
        self.indexed_datasets_path = path.parent

    @property
    def parquet_root(self) -> Path:
        """Root directory of the Hive-partitioned Parquet dataset (``.../<collection>/parquet``)."""
        return self.path / "parquet"

    @property
    def modalities(self) -> list[str]:
        """Sorted hive partition names (``parquet/Modality=<M>`` → ``<M>``).

        Reads directory names only.
        """
        root = self.parquet_root
        if not root.is_dir():
            return []
        names = [
            path.name.split("=", 1)[1]
            for path in root.iterdir()
            if path.is_dir() and path.name.startswith("Modality=")
        ]
        return sorted(names)

    @property
    def _dataset(self) -> ds.Dataset:
        root = self.parquet_root
        if not root.is_dir():
            msg = f"Collection {self.name!r} has no Parquet index directory at {root}"
            raise FileNotFoundError(msg)
        return ds.dataset(str(root), format="parquet", partitioning="hive")

    def read_index_rows(
        self,
        modalities: list[str] | None = None,
        *,
        sample_ids: Iterable[Any] | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load index rows from Parquet, optionally restricting Hive partitions via *modalities*.

        When *modalities* is not ``None``, applies a dataset filter on ``Modality`` so
        PyArrow can prune partition directories (e.g. ``Modality=CT``). Rows should
        include a ``Modality`` column (not only a Hive partition path) so filters bind
        to the file schema across engines.

        When *sample_ids* is set, adds a ``SampleID`` membership filter (combined with
        modality filters using logical AND). Row groups may still be skipped via Parquet
        statistics when available.

        Parameters
        ----------
        modalities
            If set, only rows (and partitions) for these DICOM modalities are read.
            An empty list reads nothing and returns an empty DataFrame.
        sample_ids
            If set, only rows whose ``SampleID`` is in this set are read.
            An empty iterable yields an empty DataFrame.
        columns
            Optional column projection passed to the dataset scanner.
        """
        if modalities is not None and len(modalities) == 0:
            return pd.DataFrame()

        sid_list: list[Any] | None = None
        if sample_ids is not None:
            sid_list = list(sample_ids)
            if len(sid_list) == 0:
                return pd.DataFrame()

        parts: list = []
        if modalities is not None:
            parts.append(ds.field("Modality").isin(modalities))
        if sid_list is not None:
            parts.append(ds.field("SampleID").isin(sid_list))

        filt = functools.reduce(operator.and_, parts) if parts else None

        scanner = self._dataset.scanner(filter=filt, columns=columns)
        table = scanner.to_table()
        return table.to_pandas()

    @property
    def index(self) -> pd.DataFrame:
        """Full index for this collection (all modalities / partitions). Expensive for large corpora."""
        return self.read_index_rows(modalities=None)

    @functools.cached_property
    def source_config(self) -> SourceConfig:
        """Return the validated source config. Falls back to TCIASource() when source.json is missing."""
        config_path = self.path / "source.json"
        if not config_path.exists():
            return TCIASource(name=self.name)
        return source_adapter.validate_python(
            orjson.loads(config_path.read_bytes())
        )

    @property
    def file_type(self) -> FileType:
        return self.source_config.file_type

    @property
    def downloader(self) -> BaseDownloader:
        return self.source_config.get_downloader()

    @functools.cached_property
    def summary(self) -> dict:
        return orjson.loads(
            (
                self.indexed_datasets_path / "collections_summary.json"
            ).read_bytes()
        )[self.name]

    @functools.cached_property
    def collection_size(self) -> float:
        try:
            return self.downloader.size
        except Exception as e:
            logger.error(
                f"Error getting size for collection {self.name}: {e}"
            )
            return 0.0

    @functools.cached_property
    def description(self) -> str:
        """Return the description of *collection*."""
        try:
            if self.source_config.source == "tcia":
                return _fetch_collection_description_tcia(self.name)
            else:
                return self.source_config.description
        except Exception as e:
            logger.error(
                f"Error getting description for collection {self.name}: {e}"
            )
            return ""

    @functools.cached_property
    def supported_query_tags(self) -> dict[str, list[str]]:
        modalities = self.summary["Modalities"]

        supported_tags: dict[str, set[str]] = {}
        for modality in modalities:
            supported_tags[modality] = set()

        for modality in modalities:
            subset = (
                self.read_index_rows([modality])
                .dropna(axis=1, how="all")
                .dropna()
            )
            supported_tags[modality].update(subset.columns.tolist())

        return {modality: list(tags) for modality, tags in supported_tags.items()}

    @functools.cached_property
    def sample_counts(self) -> SampleCounts:
        """Patients, samples and annotated samples, counted from the index.

        See :mod:`imgnet.collections.counts` for the definitions.
        """
        names = self._dataset.schema.names
        rows = self.read_index_rows(
            columns=[c for c in COUNT_COLUMNS if c in names]
        )
        return count_samples(rows, nifti=self.file_type is FileType.NIFTI)

    def build_summary_entry(self) -> dict:
        """Build this collection's entry in ``collections_summary.json``.

        ``Images`` is the number of index rows, kept so that older clients
        can still read the file. The counts the CLI shows are the
        :class:`~imgnet.collections.counts.SampleCounts` keys.
        """
        summary = {
            "Modalities": set(),
            "BodyPartsExamined": set(),
            "Images": self._dataset.count_rows(),
            **self.sample_counts,
            "Size": self.collection_size,
            "File Type": self.file_type.value.upper(),
            "Source": self.source_config.source.upper(),
        }

        names = self._dataset.schema.names
        cols = [c for c in ("Modality", "BodyPartExamined") if c in names]
        if not cols:
            summary["Modalities"] = []
            summary["BodyPartsExamined"] = []
            return summary

        narrow = self.read_index_rows(modalities=None, columns=cols)
        if "Modality" in narrow.columns:
            summary["Modalities"] = narrow["Modality"].dropna().unique().tolist()
        else:
            summary["Modalities"] = []
        if "BodyPartExamined" in narrow.columns:
            summary["BodyPartsExamined"] = (
                narrow["BodyPartExamined"].dropna().unique().tolist()
            )
        else:
            summary["BodyPartsExamined"] = []

        return summary
