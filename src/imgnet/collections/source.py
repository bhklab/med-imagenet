import re
from abc import abstractmethod
from enum import Enum
from typing import Annotated, List, Literal

from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from imgnet.download.base import BaseDownloader
from imgnet.download.downloaders import (
    CompositeDownloader,
    DropboxDownloader,
    GitHubDownloader,
    HttpDownloader,
    HuggingFaceDownloader,
    IDCDownloader,
    S3Downloader,
    ZenodoDownloader,
)


class FileType(Enum):
    DICOM = "dicom"
    NIFTI = "nifti"


class BaseSource(BaseModel):
    file_type: FileType
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    source: str

    @abstractmethod
    def get_downloader(self) -> BaseDownloader:
        """Get the downloader for this source."""
        raise NotImplementedError


class TCIASource(BaseSource):
    name: str
    file_type: FileType = FileType.DICOM
    source: Literal["tcia"] = "tcia"
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])

    def get_downloader(self) -> BaseDownloader:
        return IDCDownloader(self.name)


class DropboxSource(BaseSource):
    file_type: FileType
    source: Literal["dropbox"] = "dropbox"
    url: str
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    def get_downloader(self) -> BaseDownloader:
        return DropboxDownloader(self.url)


class HttpSource(BaseSource):
    file_type: FileType
    source: Literal["http"] = "http"
    url: str
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    def get_downloader(self) -> BaseDownloader:
        return HttpDownloader(self.url)


# A 40-character hex string is a commit. Anything else is a branch or tag.
_GITHUB_COMMIT_SHA = re.compile(r"^[0-9a-fA-F]{40}$")


class GitHubSource(BaseSource):
    file_type: FileType
    source: Literal["github"] = "github"
    repo_id: str
    revision: str | None = Field(
        default=None,
        description="GitHub commit SHA, tag or branch. None means the default branch.",
    )
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    @field_validator("revision")
    @classmethod
    def _commit_sha_is_40_hex(cls, revision: str | None) -> str | None:
        """Reject a 40-character token that is not a hex commit SHA.

        Branch and tag names are free-form. A value this long is only
        accepted when it is a commit SHA, which GitHub raw and git-tree
        URLs otherwise resolve as a missing ref.
        """
        if revision is None:
            return None
        if revision == "":
            msg = "GitHub revision must not be empty"
            raise ValueError(msg)
        looks_like_sha = len(revision) == 40
        if looks_like_sha and _GITHUB_COMMIT_SHA.fullmatch(revision) is None:
            msg = "GitHub commit revision must be 40 hexadecimal characters"
            raise ValueError(msg)
        return revision

    def get_downloader(self) -> BaseDownloader:
        return GitHubDownloader(self.repo_id, revision=self.revision)


class S3Source(BaseSource):
    file_type: FileType
    source: Literal["s3"] = "s3"
    bucket_name: str
    filenames: list[str] | None = None
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    def get_downloader(self) -> BaseDownloader:
        return S3Downloader(self.bucket_name)


class ZenodoSource(BaseSource):
    file_type: FileType
    source: Literal["zenodo"] = "zenodo"
    record_id: str
    filenames: list[str] | None = None
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    def get_downloader(self) -> BaseDownloader:
        return ZenodoDownloader(self.record_id)


class HuggingFaceSource(BaseSource):
    file_type: FileType
    source: Literal["huggingface"] = "huggingface"
    repo_id: str
    revision: str | None = Field(
        default=None,
        description="Hugging Face commit SHA, tag or branch. None means the default branch.",
    )
    post_download: list[str] = Field(default_factory=lambda: ["unzip"])
    description: str = Field(default="")

    def get_downloader(self) -> BaseDownloader:
        return HuggingFaceDownloader(self.repo_id, revision=self.revision)


# The sources a CompositeSource may contain. Composites don't nest.
_LeafSourceConfig = Annotated[
    TCIASource
    | DropboxSource
    | HttpSource
    | S3Source
    | ZenodoSource
    | HuggingFaceSource
    | GitHubSource,  # No CompositeSource yet!
    Field(discriminator="source"),
]


class CompositeSource(BaseSource):
    """A source that combines one or more other sources."""

    source: Literal["composite"] = "composite"
    sources: List[_LeafSourceConfig]
    description: str = Field(default="")
    # Inherits file_type and post_download from BaseSource

    def get_downloader(self) -> BaseDownloader:
        """Return a special CompositeDownloader."""
        return CompositeDownloader(
            [source.get_downloader() for source in self.sources]
        )

    @model_validator(mode="after")
    def validate_composite(self) -> "CompositeSource":
        """Validate that all sources have the same file_type."""
        if not self.sources:
            raise ValueError("CompositeSource must have at least one source")

        # Check all sources have the same file_type
        first_file_type = self.sources[0].file_type
        for source in self.sources[1:]:
            if source.file_type != first_file_type:
                msg = f"All sources in composite must have the same file_type.\nFound '{first_file_type}' and '{source.file_type}' in source '{source.source}'"
                raise ValueError(msg)

        # Ensure composite's file_type matches the sources
        if self.file_type != first_file_type:
            msg = f"Composite file_type '{self.file_type}' does not match source file_type '{first_file_type}'"
            raise ValueError(msg)

        return self


SourceConfig = Annotated[
    TCIASource
    | DropboxSource
    | HttpSource
    | S3Source
    | ZenodoSource
    | HuggingFaceSource
    | GitHubSource
    | CompositeSource,  # Now include CompositeSource
    Field(discriminator="source"),
]

# Update forward references in CompositeSource
CompositeSource.model_rebuild()  # This rebuilds the model with the new SourceConfig

# mypy can't type an Annotated union passed as a value; pydantic accepts it.
source_adapter: TypeAdapter[SourceConfig] = TypeAdapter(SourceConfig)  # type: ignore[arg-type]
