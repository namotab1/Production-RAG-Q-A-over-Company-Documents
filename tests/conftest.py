import json
from pathlib import Path

import pytest

import fs_tools

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_fs_tools_root():
    """Ingestion changes the fs_tools root; make sure no test leaks that into the next one."""
    yield
    fs_tools.set_root(None)


@pytest.fixture()
def docs_dir(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture()
def write_manifest(tmp_path):
    def _write(documents):
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps({"documents": documents}), encoding="utf-8")
        return path

    return _write
