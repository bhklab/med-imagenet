"""Keep the documentation's commands and example files in step with the code.

1. Every ``imgnet`` command in a ``console`` block of the user docs is
   valid shell and parses with the real click commands.
2. Documented ``imgnet query`` commands run against the fixture index.
   Only exit status and "has rows" are checked: the counts in the docs
   come from the live index at ``a2ef215e``, and the fixture is trimmed.
3. Each example JSON file in ``docs/usage/examples`` has the same keys as
   the file the code writes today, so adding or removing a field fails
   here until the docs are updated.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import click
import pandas as pd
import pytest
from click.testing import CliRunner

from imgnet.cli.__main__ import cli
from imgnet.collections.revision import IndexRevision
from imgnet.collections.source import FileType
from imgnet.utils.environment import environment_info
from imgnet.utils.provenance import new_provenance

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_FILES = sorted(
    [
        *(REPO_ROOT / "docs" / "usage").glob("*.md"),
        REPO_ROOT / "docs" / "home" / "methodology.md",
        REPO_ROOT / "README.md",
    ]
)
EXAMPLES = REPO_ROOT / "docs" / "usage" / "examples"

CONSOLE_BLOCK = re.compile(r"^```console\n(.*?)^```", re.MULTILINE | re.DOTALL)
# Placeholders such as <COMMIT_SHA>, explained under "Replace the following".
PLACEHOLDER = re.compile(r"<[A-Z][A-Z0-9_]*>")

# Documented on purpose to show an error.
EXPECTED_TO_FAIL = {("query", "-c", "4D-Lung", "-m", "CTT")}


def _documented_commands() -> list[tuple[str, str]]:
    """(file name, command) for each imgnet command, split at pipes."""
    found: list[tuple[str, str]] = []
    for path in DOC_FILES:
        for block in CONSOLE_BLOCK.findall(path.read_text(encoding="utf-8")):
            for line in block.splitlines():
                line = line.strip()
                for part in _split_pipeline(line):
                    if part.startswith("imgnet "):
                        found.append((path.name, part))
    return found


def _split_pipeline(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True, punctuation_chars="|")
    lexer.whitespace_split = True
    parts: list[list[str]] = [[]]
    for token in lexer:
        if token == "|":
            parts.append([])
        else:
            parts[-1].append(token)
    return [shlex.join(tokens) for tokens in parts if tokens]


COMMANDS = _documented_commands()
COMMAND_IDS = [f"{name}: {command}" for name, command in COMMANDS]


def test_docs_have_commands() -> None:
    assert len(COMMANDS) > 20


def test_documented_lines_are_valid_shell() -> None:
    if shutil.which("bash") is None:
        pytest.skip("needs bash")
    for path in DOC_FILES:
        for block in CONSOLE_BLOCK.findall(path.read_text(encoding="utf-8")):
            for line in block.splitlines():
                if not line.strip():
                    continue
                check = subprocess.run(
                    ["bash", "-n", "-c", PLACEHOLDER.sub("value", line)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert check.returncode == 0, (
                    f"{path.name}: {line}\n{check.stderr}"
                )


@pytest.mark.parametrize(("doc", "command"), COMMANDS, ids=COMMAND_IDS)
def test_documented_command_parses(doc: str, command: str) -> None:
    """Options and arguments exist and have values. No command is run."""
    rest = shlex.split(command)[1:]
    command_obj: click.Command = cli
    ctx = click.Context(cli, info_name="imgnet")
    while (
        isinstance(command_obj, click.Group)
        and rest
        and not rest[0].startswith("-")
    ):
        name, sub, rest = command_obj.resolve_command(ctx, rest)
        assert sub is not None, f"{doc}: unknown command in {command}"
        command_obj = sub
        ctx = click.Context(command_obj, info_name=name, parent=ctx)
    parser = command_obj.make_parser(ctx)
    try:
        parser.parse_args(list(rest))
    except click.UsageError as exc:
        pytest.fail(f"{doc}: {command}\n{exc}")


def _fixture_collections(fixture: Path) -> set[str]:
    return {p.name for p in (fixture / "indexed_datasets").iterdir() if p.is_dir()}


QUERY_COMMANDS = sorted(
    {
        command
        for _doc, command in COMMANDS
        if command.startswith("imgnet query ") and " -i " not in command
    }
)


@pytest.mark.parametrize("command", QUERY_COMMANDS)
def test_documented_query_runs_on_fixture(
    command: str, fixture_index: Path, tmp_path: Path
) -> None:
    args = shlex.split(command)[1:]
    collections = {
        args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "-c"
    }
    missing = collections - _fixture_collections(fixture_index)
    if missing:
        pytest.skip(f"fixture has no {sorted(missing)}")

    args = [a for i, a in enumerate(args) if a != "-o" and args[i - 1] != "-o"]
    result = CliRunner().invoke(cli, [args[0], "-o", str(tmp_path), *args[1:]])

    if tuple(args) in EXPECTED_TO_FAIL:
        assert result.exit_code == 1, result.output
        assert "Error:" in result.output
        return

    assert result.exit_code == 0, result.output
    assert len(pd.read_csv(tmp_path / "query_results.csv")) > 0


# ---- example files ----


def _shape(value: Any) -> Any:
    """Keys of nested dicts, recursively. Lists and scalars collapse."""
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    return None


def _load(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def test_imgnet_info_example_matches(fixture_index: Path) -> None:
    actual = environment_info(fixture_index / "indexed_datasets")
    assert _shape(_load("imgnet_info.json")) == _shape(actual)


def test_query_examples_match(fixture_index: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "query", "-o", str(tmp_path), "-c", "4D-Lung", "-m", "CT",
            "-m", "RTSTRUCT", "-r", 'RTSTRUCT(ROINames=="Tumor")',
        ],
    )
    assert result.exit_code == 0, result.output
    for name in ("query_results.meta.json", "valid_query.json"):
        actual = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        assert _shape(_load(name)) == _shape(actual), name


def test_provenance_example_matches(tmp_path: Path) -> None:
    from imgtools.autopipeline import Autopipeline

    actual = new_provenance(
        index_path=tmp_path,
        manifest_path=tmp_path / "query_results.csv",
        collections=[("4D-Lung", FileType.DICOM)],
        pipeline_cls=Autopipeline,
    )
    example = _load("provenance.json")
    # The defaults follow the installed med-imagetools, which is not pinned.
    for record in (example, actual):
        record["autopipeline"]["effective_defaults"] = {}
    assert _shape(example) == _shape(actual)
    assert example["collections"]["4D-Lung"]["status"] in {
        "completed", "failed", "running"
    }


def test_index_revision_example_matches() -> None:
    assert set(_load("imgnet_index_revision.json")) == set(
        IndexRevision.model_fields
    )
