"""Which operator key a process uses (instrument.client.key_name / client)."""
import sys
import types

import pytest

from microscopy.instrument import client as c


@pytest.fixture
def fake_semtwin(monkeypatch):
    made = {}
    mod = types.ModuleType("semtwin")
    mod.Client = lambda url, key: made.update(url=url, key=key) or made
    monkeypatch.setitem(sys.modules, "semtwin", mod)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    for name in ("SEMTWIN_KEY", "SEMTWIN_KEY2", "SEMTWIN_KEY_NAME"):
        monkeypatch.delenv(name, raising=False)
    return made


def test_default_key(fake_semtwin, monkeypatch):
    monkeypatch.setenv("SEMTWIN_KEY", "first")
    monkeypatch.setenv("SEMTWIN_KEY2", "second")
    assert c.client()["key"] == "first"


def test_named_key(fake_semtwin, monkeypatch):
    monkeypatch.setenv("SEMTWIN_KEY", "first")
    monkeypatch.setenv("SEMTWIN_KEY2", "second")
    monkeypatch.setenv("SEMTWIN_KEY_NAME", "SEMTWIN_KEY2")
    assert c.client()["key"] == "second"


def test_named_key_missing_does_not_fall_back(fake_semtwin, monkeypatch):
    monkeypatch.setenv("SEMTWIN_KEY", "first")
    monkeypatch.setenv("SEMTWIN_KEY_NAME", "SEMTWIN_KEY2")
    with pytest.raises(SystemExit):
        c.client()


def test_only_key_variables(fake_semtwin, monkeypatch):
    monkeypatch.setenv("SEMTWIN_KEY_NAME", "ANTHROPIC_API_KEY")
    with pytest.raises(SystemExit):
        c.client()
