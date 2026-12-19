"""Repeat the false-alarm test of `copilot.control.false_alarms` with another detector model, with one command.

    conda run -n microhack python -m copilot.control.false_alarms_repeat --model MODEL.npz --out DIR --detach

Same scans (seeds), arms and table as the first run; only the model file and its alarm level change, so the two
tables can be compared scan by scan. The stored model and the detector code are not touched.

--model    a model fitted by `copilot.detect.train` for the detector code in this working copy (other features are
           refused). --tau: another alarm level than the one the model brings.
--out      folder outside the repo, a new one per model. The same command continues a stopped run.
--detach   start as a process of its own and return: it survives the terminal and the Claude session. Progress in
           DIR/run.log, result in DIR/table.txt, errors in DIR/stderr.txt.
Needs the Auburn emulator (env AUBURN_ROOT). 1000 scans (half of them clean): under 2 h with 8 workers.
Self-check: `conda run -n microhack python -m copilot.control.false_alarms_repeat --selfcheck`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

# Worker processes import this module again, so the choice travels in the environment and is applied here, before
# the modules that copy the alarm level on import.
_MODEL, _TAU = (f"COPILOT_FALSE_ALARMS_{k}" for k in ("MODEL", "TAU"))

from copilot.detect import tip_event  # noqa: E402

if os.environ.get(_MODEL):
    tip_event.MODEL = Path(os.environ[_MODEL])
    tip_event.TAU = float(os.environ[_TAU])

from copilot.control import false_alarms as fa  # noqa: E402

if os.environ.get(_MODEL):
    _base_signature = fa.signature

    def _signature(shape=fa.FULL) -> str:
        """The bench's signature plus the bytes of the model that is really used."""
        return hashlib.sha256((_base_signature(shape)).encode() + tip_event.MODEL.read_bytes()).hexdigest()[:16]

    fa.signature = _signature


def _self_check() -> int:
    """A copy of the stored model gives the stored detector's rows; a changed model and level arrive in the workers."""
    import json
    import tempfile

    import numpy as np

    def child(tmp: Path, model: Path, tau: float) -> list[dict]:
        out = tmp / f"rows_{model.stem}_{tau}.json"
        env = dict(os.environ, **{_MODEL: str(model), _TAU: str(tau)})
        subprocess.run([sys.executable, "-m", "copilot.control.false_alarms_repeat", "--rows", str(out)], env=env,
                       cwd=fa.ROOT, check=True)
        return json.loads(out.read_text())

    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("wall_s", "sig")} for r in rows]
    final = lambda rows: [a["p_final"] for r in rows for a in r["arms"].values()]
    alarms = lambda rows: [a["alarm"] if a["alarm"] >= 0 else 10 ** 6 for r in rows for a in r["arms"].values()]  # none: after all lines
    with tempfile.TemporaryDirectory() as tmp_:
        tmp = Path(tmp_)
        stored = json.loads(json.dumps(fa.run([0, 2], (140, 256), workers=2, log=lambda t: None)))
        with np.load(tip_event.MODEL) as a:
            arrays = dict(a)
        np.savez(tmp / "copy.npz", **arrays)
        arrays["det_base"] = arrays["det_base"] + 2.0
        np.savez(tmp / "shifted.npz", **arrays)
        same = child(tmp, tmp / "copy.npz", tip_event.TAU)
        moved = child(tmp, tmp / "shifted.npz", tip_event.TAU)
        low = child(tmp, tmp / "copy.npz", 1e-6)
    ok = {"a copy of the stored model gives the same rows": strip(same) == strip(stored),
          "a model with a raised score gives higher probabilities": all(x > y for x, y in zip(final(moved), final(stored))),
          "the alarm level is used": max(alarms(low)) < 140 and all(x <= y for x, y in zip(alarms(low), alarms(stored)))
          and alarms(low) != alarms(stored),
          "each model has its own signature": len({stored[0]["sig"], same[0]["sig"], moved[0]["sig"]}) == 3}
    for text, good in ok.items():
        print("ok  " if good else "FAIL", text)
    print("all checks passed" if all(ok.values()) else "FAILED")
    return 0 if all(ok.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scans", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget-hours", type=float, default=4.0)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--rows", type=Path, help=argparse.SUPPRESS)       # used by the self-check
    a = ap.parse_args()
    if a.selfcheck:
        return _self_check()
    if a.rows:
        import json
        a.rows.write_text(json.dumps(fa.run([0, 2], (140, 256), workers=2, log=lambda t: None)))
        return 0
    bench = ["--scans", str(a.scans), "--workers", str(a.workers), "--budget-hours", str(a.budget_hours)]
    if os.environ.get(_MODEL) and a.model is None:                     # the process started below
        tip_event.load_model()
        return fa.main(["--out", str(a.out)] + bench)
    if None in (a.model, a.out):
        ap.error("give --model and --out (or --selfcheck)")
    model, out = a.model.resolve(), a.out.resolve()
    if out.is_relative_to(fa.ROOT):
        ap.error("--out must lie outside the repo")
    tip_event.MODEL = model
    own = tip_event.load_model()["tau"]                                # wrong file or other features: stop here
    a.tau = own if a.tau is None else a.tau
    if a.tau is None or not 0 < a.tau < 1:
        ap.error("the model file has no alarm level of its own: give --tau between 0 and 1")
    fa.datasets._sim()                                                 # emulator missing: stop here
    out.mkdir(parents=True, exist_ok=True)
    print(f"model {model.name}, sha256 {hashlib.sha256(model.read_bytes()).hexdigest()[:16]}, alarm level {a.tau}, "
          f"{a.scans} scans, {a.workers} workers, at most {a.budget_hours:g} h, results in {out}", flush=True)
    env = dict(os.environ, **{_MODEL: str(model), _TAU: repr(a.tau)})
    cmd = [sys.executable, "-m", "copilot.control.false_alarms_repeat", "--out", str(out)] + bench
    if not a.detach:
        return subprocess.run(cmd, env=env, cwd=fa.ROOT).returncode
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
             | subprocess.CREATE_BREAKAWAY_FROM_JOB} if os.name == "nt" else {"start_new_session": True}
    with open(out / "stdout.txt", "a") as so, open(out / "stderr.txt", "a") as se:
        p = subprocess.Popen(cmd, env=env, cwd=fa.ROOT, stdin=subprocess.DEVNULL, stdout=so, stderr=se, **flags)
    time.sleep(20)
    if p.poll() is not None:
        print(f"FAILED to start, exit code {p.returncode}; see {out / 'stderr.txt'}")
        return 1
    print(f"running, process id {p.pid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
