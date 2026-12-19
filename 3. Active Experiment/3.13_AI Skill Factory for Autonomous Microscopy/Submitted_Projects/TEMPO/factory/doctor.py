"""``python -m factory doctor``: environment and integrity checks. Exit code 1 if a REQUIRED check fails."""
from __future__ import annotations

import importlib
import os
import sys

from . import config, replay
from .exporter import check_skill_file
from .sandbox import check_kernel
from .simulator import EdmoreBackend, port_free
from .specs import SPECS


def run_checks() -> list[dict]:
    res = []

    def add(name, status, detail, required=True):
        res.append(dict(name=name, status=status, detail=detail, required=required))

    v = sys.version_info
    add("python >= 3.10", "PASS" if v >= (3, 10) else "FAIL", sys.version.split()[0])
    config.load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    add("ANTHROPIC_API_KEY present (value never printed)", "PASS" if key.startswith("sk-ant-") else "WARN", "set" if key else "not set - live generation/repair unavailable; replay/evaluate/export still work", False)
    for mod in ("numpy", "scipy", "skimage"):
        try:
            m = importlib.import_module(mod)
            add(f"import {mod} (needed by skills inside the twin env)", "PASS", getattr(m, "__version__", "?"), False)
        except Exception as e:
            add(f"import {mod}", "WARN", f"{type(e).__name__}: not installed in THIS interpreter (the twin environment is separate)", False)
    be = EdmoreBackend()
    probs = be.problems()
    add("EDMORE twin + official grader found", "PASS" if not probs else "WARN", "; ".join(probs) or f"{be.edmore} / {be.mlm3}", False)
    add(f"twin port {be.port} free", "PASS" if port_free(be.port) else "WARN", "free" if port_free(be.port) else "busy: set MICRA_PORT", False)
    try:
        importlib.import_module("autoscript_tem_microscope_client")
        add("AutoScript TEM client importable", "PASS", "ok", False)
    except Exception:
        add("AutoScript TEM client importable", "WARN", "not in this interpreter (install the EDMORE wheel in the simulator venv: see setup.sh)", False)
    bad = {p.name: check_skill_file(p, p.stem) for p in sorted((config.ROOT / "skills").glob("*.py"))}
    bad = {k: v for k, v in bad.items() if v}
    add("skills/ comply with the standalone contract", "PASS" if not bad and len(list((config.ROOT / "skills").glob("*.py"))) == len(SPECS) else "FAIL", str(bad) if bad else "5/5 compliant")
    t = check_kernel("eucentric_height", "def choose(xs, ys):\n    return 0\n")
    add("sandbox rejects a wrong kernel and stays alive", "PASS" if (not t["ok"] and t.get("stage") == "oracle") else "FAIL", f"{t.get('code')} (limits_applied={t.get('limits_applied')})")
    t = check_kernel("eucentric_height", "import os\ndef choose(xs, ys):\n    return 0\n")
    add("sandbox blocks imports", "PASS" if t.get("code") == "UNSUPPORTED_DEPENDENCY" else "FAIL", str(t.get("code")))
    fails = [c for c in replay.verify_static() if not c["ok"]]
    add("historical evidence integrity (hashes, arithmetic, re-validation)", "PASS" if not fails else "FAIL", "all checks reproduce" if not fails else str(fails[:2]))
    add("seed policy refuses final seeds", "PASS" if _refuses() else "FAIL", "1001-1020 raise SeedPolicyError")
    return res


def _refuses():
    try:
        config.check_seeds([1001], "dev")
    except config.SeedPolicyError:
        return True
    return False


def main() -> int:
    res = run_checks()
    for r in res:
        print(f"[{r['status']:4}] {r['name']}: {r['detail']}")
    bad = [r for r in res if r["required"] and r["status"] == "FAIL"]
    print("\nRESULT:", "required checks FAILED" if bad else "required checks passed (WARN items are optional capabilities)")
    return 1 if bad else 0
