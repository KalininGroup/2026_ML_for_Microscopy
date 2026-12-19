import importlib.util
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "scripts" / "build_notebook.py")
build_notebook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_notebook)


@pytest.mark.parametrize("file_name, builder", build_notebook.NOTEBOOKS.items())
def test_notebook_contains_the_current_source_files(file_name, builder):
    """Fails when src/ changed but the notebooks were not rebuilt: python scripts/build_notebook.py"""
    saved = nbformat.read(ROOT / "notebooks" / file_name, as_version=4)
    assert [c.source for c in saved.cells] == [c.source for c in getattr(build_notebook, builder)().cells]
