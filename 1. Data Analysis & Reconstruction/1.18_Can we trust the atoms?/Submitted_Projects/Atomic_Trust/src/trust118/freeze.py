"""Freeze record: written at the end of development, checked before any evaluation data are used.

The record holds the static configuration, the tuned thresholds, the main-track choice, the
SHA-256 of every trained model and confidence model, a UTC timestamp and a global fingerprint.
`check()` recomputes everything and refuses to proceed if anything changed since the freeze,
which makes "nothing was tuned on evaluation data" verifiable rather than declared.
"""

import datetime as dt
import hashlib
import json

from . import config, tuning


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_path():
    return config.OUT / "freeze.json"


def _state(choice):
    models = sorted(p for p in config.MODELS.glob("*") if p.suffix in (".pt", ".pkl"))
    tuned = {k: v for k, v in tuning.current().items() if k != "log"}
    return {"static": config.static_config(), "tuned": tuned, "choice": choice,
            "models": {p.name: _sha256(p) for p in models}}


def write(choice):
    state = _state(choice)
    rec = {**state, "fingerprint": config.fingerprint(state),
           "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    record_path().parent.mkdir(parents=True, exist_ok=True)
    record_path().write_text(json.dumps(rec, indent=1, default=str))
    return rec


def load():
    return json.loads(record_path().read_text())


def check():
    """Raise if no freeze exists or if any frozen element changed; return the record."""
    if not record_path().exists():
        raise RuntimeError("No freeze record: run the development stage before evaluation")
    rec = load()
    now = config.fingerprint(_state(rec["choice"]))
    if now != rec["fingerprint"]:
        raise RuntimeError(f"Frozen state changed since {rec['frozen_at_utc']} "
                           f"(fingerprint {rec['fingerprint']} -> {now}); evaluation refused")
    return rec
