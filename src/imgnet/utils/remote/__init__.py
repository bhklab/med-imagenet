"""Read remote files without downloading them whole.

Zip, split-zip and tar archives, their listing cache, and the HTTP
helpers they share with the downloaders.
"""

from .archive import (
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
