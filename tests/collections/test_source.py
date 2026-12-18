"""source.json parsing."""

import pydantic
import pytest

from imgnet.collections.source import (
    CompositeSource,
    GitHubSource,
    HuggingFaceSource,
    source_adapter,
)

LEAF = {"source": "zenodo", "record_id": "1", "file_type": "nifti"}


def test_composite_without_description_is_empty():
    """CancerVerse, PANORAMA and PanTSMini have no description key."""
    config = source_adapter.validate_python(
        {"source": "composite", "file_type": "nifti", "sources": [LEAF]}
    )
    assert isinstance(config, CompositeSource)
    assert config.description == ""


def test_composite_keeps_its_description():
    config = source_adapter.validate_python(
        {
            "source": "composite",
            "file_type": "nifti",
            "sources": [LEAF, LEAF],
            "description": "Two records.",
        }
    )
    assert config.description == "Two records."


HF = {"source": "huggingface", "repo_id": "org/ds", "file_type": "nifti"}


def test_huggingface_revision_defaults_and_round_trips() -> None:
    missing = source_adapter.validate_python(HF)
    assert isinstance(missing, HuggingFaceSource)
    assert missing.revision is None
    assert (
        source_adapter.validate_python(
            missing.model_dump(mode="json")
        ).revision
        is None
    )

    pinned = source_adapter.validate_python({**HF, "revision": "abc123"})
    assert isinstance(pinned, HuggingFaceSource)
    assert pinned.revision == "abc123"
    dumped = pinned.model_dump(mode="json")
    assert dumped["revision"] == "abc123"
    assert source_adapter.validate_python(dumped).revision == "abc123"


def test_huggingface_get_downloader_passes_revision() -> None:
    source = HuggingFaceSource(
        file_type="nifti", repo_id="org/ds", revision="abc123"
    )
    assert source.get_downloader().revision == "abc123"


def test_composite_keeps_huggingface_revision() -> None:
    config = source_adapter.validate_python(
        {
            "source": "composite",
            "file_type": "nifti",
            "sources": [{**HF, "revision": "abc123"}],
        }
    )
    assert isinstance(config, CompositeSource)
    assert config.sources[0].revision == "abc123"


GH = {"source": "github", "repo_id": "org/ds", "file_type": "nifti"}
SHA = "a" * 40


def test_github_revision_defaults_and_round_trips() -> None:
    missing = source_adapter.validate_python(GH)
    assert isinstance(missing, GitHubSource)
    assert missing.revision is None
    assert (
        source_adapter.validate_python(missing.model_dump(mode="json")).revision
        is None
    )

    pinned = source_adapter.validate_python({**GH, "revision": "main"})
    assert isinstance(pinned, GitHubSource)
    assert pinned.revision == "main"
    dumped = pinned.model_dump(mode="json")
    assert dumped["revision"] == "main"
    assert source_adapter.validate_python(dumped).revision == "main"

    commit = source_adapter.validate_python({**GH, "revision": SHA})
    assert isinstance(commit, GitHubSource)
    assert commit.revision == SHA


def test_github_revision_rejects_a_sha_that_is_not_hex() -> None:
    with pytest.raises(pydantic.ValidationError):
        source_adapter.validate_python({**GH, "revision": "g" * 40})


def test_github_get_downloader_passes_revision() -> None:
    source = GitHubSource(file_type="nifti", repo_id="org/ds", revision=SHA)
    downloader = source.get_downloader()
    assert downloader.revision == SHA


def test_composite_keeps_github_revision() -> None:
    config = source_adapter.validate_python(
        {
            "source": "composite",
            "file_type": "nifti",
            "sources": [{**GH, "revision": "v1.2.3"}],
        }
    )
    assert isinstance(config, CompositeSource)
    assert config.sources[0].revision == "v1.2.3"


def test_composites_do_not_nest():
    inner = {"source": "composite", "file_type": "nifti", "sources": [LEAF]}
    with pytest.raises(pydantic.ValidationError):
        source_adapter.validate_python(
            {"source": "composite", "file_type": "nifti", "sources": [inner]}
        )
