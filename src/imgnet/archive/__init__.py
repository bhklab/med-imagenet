"""Read remote zip and tar archives without downloading them whole."""

from .remote import (
    SUPPORTED_EXTENSIONS,
    TAR_EXTENSIONS,
    ArchiveListingError,
    ArchiveListJob,
    RemoteArchive,
    list_archives,
)
from .split_zip import is_split_zip_volume, split_zip_groups

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "TAR_EXTENSIONS",
    "ArchiveListJob",
    "ArchiveListingError",
    "RemoteArchive",
    "is_split_zip_volume",
    "list_archives",
    "split_zip_groups",
]
