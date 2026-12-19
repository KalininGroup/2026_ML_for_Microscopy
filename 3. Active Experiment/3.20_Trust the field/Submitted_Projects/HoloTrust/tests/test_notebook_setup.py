"""Check public-notebook setup without network access or a live Colab account."""

import json
from pathlib import Path
import re
import subprocess
import sys
import types
from unittest.mock import Mock

import pytest


def checkout(path):
    (path / "src/holo_challenge").mkdir(parents=True)
    (path / "pyproject.toml").write_text("[project]\nname='holography-test'\n")
    (path / "src/holo_challenge/core.py").write_text("# starter\n")
    (path / "notebooks").mkdir()
    return path


def setup_code(tmp_path, monkeypatch, *, colab):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/01_getting_started.ipynb"
    setup = "".join(json.loads(notebook.read_text())["cells"][1]["source"])
    setup = re.sub(r"^IN_COLAB = .*?$", f"IN_COLAB = {colab}", setup, flags=re.MULTILINE)
    setup = setup.replace('"/content"', repr(str(tmp_path / "content")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in list(sys.modules):
        if name == "holo_challenge" or name.startswith("holo_challenge."):
            monkeypatch.delitem(sys.modules, name)
    install = Mock(return_value=0)
    monkeypatch.setattr(subprocess, "check_call", install)
    return setup, install


def test_public_clone_and_rerun_preserve_edits(tmp_path, monkeypatch):
    setup, install = setup_code(tmp_path, monkeypatch, colab=True)
    clone_calls = []

    def clone(args, **kwargs):
        clone_calls.append(args)
        assert args[:6] == ["git", "clone", "--depth", "1", "--branch", "main"]
        assert args[6] == "https://github.com/DL4EM/michack3-trustworthy-holography.git"
        assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
        checkout(Path(args[7]))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", clone)
    state = {}
    exec(setup, state)
    root = state["ROOT"]
    edited = root / "src/holo_challenge/core.py"
    edited.write_text("# participant edit\n")
    imported = types.ModuleType("holo_challenge")
    imported.__file__ = str(root / "src/holo_challenge/__init__.py")
    monkeypatch.setitem(sys.modules, "holo_challenge", imported)
    monkeypatch.chdir(tmp_path)
    exec(setup, state)
    assert len(clone_calls) == 1
    assert state["ROOT"] == root
    assert edited.read_text() == "# participant edit\n"
    assert install.call_count == 2


def test_unrelated_checkout_directory_is_preserved(tmp_path, monkeypatch):
    setup, install = setup_code(tmp_path, monkeypatch, colab=True)
    target = tmp_path / "content/michack3-trustworthy-holography"
    target.mkdir(parents=True)
    sentinel = target / "my-work.txt"
    sentinel.write_text("keep this")
    clone = Mock()
    monkeypatch.setattr(subprocess, "run", clone)
    with pytest.raises(RuntimeError, match="files were preserved"):
        exec(setup, {})
    assert sentinel.read_text() == "keep this"
    clone.assert_not_called()
    install.assert_not_called()


@pytest.mark.parametrize("directory", ["", "notebooks"])
def test_local_root_detection(tmp_path, monkeypatch, directory):
    setup, install = setup_code(tmp_path, monkeypatch, colab=False)
    root = checkout(tmp_path / "project")
    monkeypatch.chdir(root / directory)
    clone = Mock()
    monkeypatch.setattr(subprocess, "run", clone)
    state = {}
    exec(setup, state)
    assert state["ROOT"] == root
    clone.assert_not_called()
    install.assert_called_once()


def test_imported_source_switch_requires_restart(tmp_path, monkeypatch):
    setup, install = setup_code(tmp_path, monkeypatch, colab=False)
    root = checkout(tmp_path / "selected-project")
    imported = types.ModuleType("holo_challenge")
    imported.__file__ = str(tmp_path / "other-project/src/holo_challenge/__init__.py")
    monkeypatch.setitem(sys.modules, "holo_challenge", imported)
    monkeypatch.chdir(root)
    with pytest.raises(RuntimeError, match="Restart the runtime/kernel"):
        exec(setup, {})
    install.assert_not_called()


def test_clone_failure_does_not_install(tmp_path, monkeypatch):
    setup, install = setup_code(tmp_path, monkeypatch, colab=True)
    monkeypatch.setattr(subprocess, "run", Mock(return_value=types.SimpleNamespace(returncode=1)))
    with pytest.raises(RuntimeError, match="internet connection"):
        exec(setup, {})
    install.assert_not_called()
