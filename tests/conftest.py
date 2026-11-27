import shutil
from pathlib import Path

import pytest

from idc_index import IDCClient
from imgnet.collections.store import IndexedDatasets

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_INDEX = REPO_ROOT / "tests" / "fixtures" / "index"

@pytest.fixture(scope="session")
def client():
    return IDCClient()

@pytest.fixture(scope="session")
def store():
    return IndexedDatasets()

@pytest.fixture(autouse=True)
def disable_rich_live(monkeypatch):
    class DummyLive:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            return False
        def update(self, *args, **kwargs):
            pass

    monkeypatch.setattr("rich.live.Live", DummyLive)


@pytest.fixture
def fixture_index(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point IndexedDatasets() at the checked-in query fixture.

    Function scoped on purpose: the session ``store`` fixture reads the
    live index and must not pick this path up.
    """
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(FIXTURE_INDEX))
    return FIXTURE_INDEX


@pytest.fixture
def broken_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fixture index plus one collection whose Parquet file is junk.

    Built at runtime. A checked-in broken collection would fail every
    ``-c all`` test that walks the fixture.
    """
    dest = tmp_path / "index"
    shutil.copytree(FIXTURE_INDEX, dest)
    junk = (
        dest
        / "indexed_datasets"
        / "Broken-Collection"
        / "parquet"
        / "Modality=CT"
    )
    junk.mkdir(parents=True)
    (junk / "part-0.parquet").write_bytes(b"not a parquet file")
    monkeypatch.setenv("IMGNET_INDEX_DIR", str(dest))
    return dest