"""Provenance written when ``imgnet download --process`` runs.

These tests never download series and never construct the real
Autopipeline. ``idc_data_version`` is patched so the environment block
does not open an IDC client.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import re
from enum import Enum
from pathlib import Path

import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli

DICOM_COLLECTION = "4D-Lung"
NIFTI_COLLECTION = "Prostate158"
SKIPPED = "skipped (NIfTI collections are not processed)"
PIPELINE_ERROR = "pipeline failed"
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _manifest(directory: Path) -> Path:
    """One DICOM collection and one NIfTI collection."""
    path = directory / "manifest.csv"
    path.write_text(
        "Collection,SeriesInstanceUID\n"
        f"{DICOM_COLLECTION},1.2.3\n"
        f"{NIFTI_COLLECTION},1.2.4\n",
        encoding="utf-8",
    )
    return path


class _RecordingPipeline:
    """Stand-in for Autopipeline.

    ``__init__`` accepts any call and stores the arguments it actually
    received. ``__signature__`` is the signature provenance should read,
    including the defaults the processed-output file has to mention.
    """

    calls: list[dict[str, object]] = []
    fail_message: str | None = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        _RecordingPipeline.calls.append(
            {"args": args, "kwargs": dict(kwargs)}
        )
        values = dict(kwargs)
        if len(args) >= 1:
            values.setdefault("input_directory", args[0])
        if len(args) >= 2:
            values.setdefault("output_directory", args[1])
        self.input_directory = Path(str(values["input_directory"]))
        self.output_directory = Path(str(values["output_directory"]))

    def run(self) -> None:
        if _RecordingPipeline.fail_message is not None:
            message = _RecordingPipeline.fail_message
            raise RuntimeError(message)


def _pipeline_signature() -> inspect.Signature:
    kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
    return inspect.Signature(
        parameters=[
            inspect.Parameter("self", kind),
            inspect.Parameter("input_directory", kind),
            inspect.Parameter("output_directory", kind),
            inspect.Parameter("spacing", kind, default=(0.0, 0.0, 0.0)),
            inspect.Parameter("window", kind, default=None),
            inspect.Parameter("level", kind, default=None),
            inspect.Parameter(
                "roi_handling_strategy",
                kind,
                default="separate",
            ),
        ]
    )


_RecordingPipeline.__init__.__signature__ = _pipeline_signature()  # type: ignore[attr-defined]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def offline_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep this module off the network and off the real downloader."""
    monkeypatch.setattr("imgnet.imgnet.get_idc_client", lambda: object())
    monkeypatch.setattr(
        "imgnet.imgnet.ImgNet.download",
        lambda self, results: None,  # noqa: ARG005
    )
    monkeypatch.setattr(
        "imgnet.utils.environment.idc_data_version",
        lambda: "v99",
    )


@pytest.fixture
def pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> type[_RecordingPipeline]:
    _RecordingPipeline.calls = []
    _RecordingPipeline.fail_message = None
    monkeypatch.setattr(
        "imgtools.autopipeline.Autopipeline",
        _RecordingPipeline,
    )
    return _RecordingPipeline


def _invoke(
    runner: CliRunner,
    manifest: Path,
    output: Path,
    *,
    process: bool,
):
    args = ["download", str(manifest), "--output-dir", str(output)]
    if process:
        args.append("--process")
    return runner.invoke(cli, args)


def _read_provenance(output: Path) -> dict[str, object]:
    path = output / "procdata" / "provenance.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_process_writes_provenance(
    runner: CliRunner,
    tmp_path: Path,
    fixture_index: Path,
    pipeline: type[_RecordingPipeline],
) -> None:
    """``-p`` records the run, including skipped NIfTI collections."""
    assert fixture_index.is_dir()
    manifest = _manifest(tmp_path)
    output = tmp_path / "out"

    result = _invoke(runner, manifest, output, process=True)

    assert result.exit_code == 0, result.exception
    document = _read_provenance(output)
    assert document["manifest"] == str(manifest.resolve())
    assert _STAMP.match(str(document["created_at"]))
    assert _STAMP.match(str(document["updated_at"]))
    assert document["collections"] == {
        DICOM_COLLECTION: {
            "file_type": "dicom",
            "status": "completed",
            "error": None,
        },
        NIFTI_COLLECTION: {
            "file_type": "nifti",
            "status": SKIPPED,
        },
    }

    environment = document["environment"]
    assert isinstance(environment, dict)
    assert environment["med-imagetools"] == importlib.metadata.version(
        "med-imagetools"
    )
    assert environment["idc_data_version"] == "v99"

    autopipeline = document["autopipeline"]
    assert isinstance(autopipeline, dict)
    assert autopipeline["class"] == "imgtools.autopipeline.Autopipeline"
    assert autopipeline["explicit_arguments"] == [
        "input_directory",
        "output_directory",
    ]
    defaults = autopipeline["effective_defaults"]
    assert isinstance(defaults, dict)
    for name in ("spacing", "window", "level", "roi_handling_strategy"):
        assert name in defaults

    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["args"] == ()
    kwargs = call["kwargs"]
    assert isinstance(kwargs, dict)
    assert set(kwargs) == {"input_directory", "output_directory"}
    assert Path(str(kwargs["input_directory"])).resolve() == (
        output / "srcdata" / DICOM_COLLECTION
    ).resolve()
    assert Path(str(kwargs["output_directory"])).resolve() == (
        output / "procdata" / DICOM_COLLECTION
    ).resolve()


def test_process_records_failure_and_still_raises(
    runner: CliRunner,
    tmp_path: Path,
    fixture_index: Path,
    pipeline: type[_RecordingPipeline],
) -> None:
    """A failing ``run()`` still exits 1, and the file says failed.

    On ``origin/dev``, ``pipeline.run()`` is not caught, so Click leaves
    the ``RuntimeError`` for CliRunner and the exit code is 1.
    """
    assert fixture_index.is_dir()
    pipeline.fail_message = PIPELINE_ERROR
    manifest = _manifest(tmp_path)
    output = tmp_path / "out"

    result = _invoke(runner, manifest, output, process=True)

    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == PIPELINE_ERROR

    document = _read_provenance(output)
    collections = document["collections"]
    assert isinstance(collections, dict)
    assert collections[DICOM_COLLECTION] == {
        "file_type": "dicom",
        "status": "failed",
        "error": f"RuntimeError: {PIPELINE_ERROR}",
    }
    assert collections[NIFTI_COLLECTION] == {
        "file_type": "nifti",
        "status": SKIPPED,
    }


def test_without_process_writes_no_provenance(
    runner: CliRunner,
    tmp_path: Path,
    fixture_index: Path,
) -> None:
    """Without ``-p`` there is no processed-output provenance file."""
    assert fixture_index.is_dir()
    manifest = _manifest(tmp_path)
    output = tmp_path / "out"

    result = _invoke(runner, manifest, output, process=False)

    assert result.exit_code == 0, result.exception
    assert not (output / "procdata" / "provenance.json").exists()


def test_autopipeline_defaults_reads_a_fake_class() -> None:
    """Defaults come from the signature, and enums use ``.value``."""
    from imgnet.utils.provenance import autopipeline_defaults

    class _Mode(Enum):
        KEEP = "keep"

    class _FakePipeline:
        def __init__(
            self,
            input_directory: str,
            output_directory: str,
            spacing: tuple[int, int, int] = (1, 1, 1),
            window: object = None,
            roi_handling_strategy: _Mode = _Mode.KEEP,
        ) -> None:
            """Signature only. The body is never called."""

    assert autopipeline_defaults(_FakePipeline) == {
        "spacing": "(1, 1, 1)",
        "window": "None",
        "roi_handling_strategy": "keep",
    }
