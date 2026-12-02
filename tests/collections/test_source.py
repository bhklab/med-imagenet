"""source.json parsing."""

import pydantic
import pytest

from imgnet.collections.source import CompositeSource, source_adapter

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


def test_composites_do_not_nest():
    inner = {"source": "composite", "file_type": "nifti", "sources": [LEAF]}
    with pytest.raises(pydantic.ValidationError):
        source_adapter.validate_python(
            {"source": "composite", "file_type": "nifti", "sources": [inner]}
        )
