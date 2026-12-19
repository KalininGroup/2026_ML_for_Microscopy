"""Helpers for notebooks/02_reproduce_results.ipynb.

Session.run()   runs one project command (python -m <module> ...) in a child process from
                the repository root; its output goes to a log file in the temporary folder,
                and only a short line is printed (or the end of the log if it fails).
compare_csv()   compares a freshly written CSV with the committed one, cell by cell:
                text must be equal, numbers equal within a tight tolerance (also numbers
                inside text, such as "sdc=0.992233").
report()        prints one PASS / FAIL line per experiment, and the first differing rows.
Session.tidy()  replaces local folders by <repo>, <tmp> and ~ in anything printed.
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RTOL, ATOL = 1e-9, 1e-10  # |fresh - committed| <= ATOL + RTOL * |committed|
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
KEY_COLUMNS = ("seed", "policy", "level", "fold", "state", "roi", "view", "view_set", "zone", "class", "step")


class Session:
    """Where things are, and how to run a project module without touching the repository."""

    def __init__(self, root, tmp):
        self.root, self.tmp = Path(root).resolve(), Path(tmp).resolve()
        self.logs = self.tmp / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        src = str(self.root / "src")
        self.env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
                    "PYTHONDONTWRITEBYTECODE": "1",  # no __pycache__ written into the repository
                    "PYTHONPATH": os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH", "")) if p)}
        self.times = {}

    def rel(self, path) -> str:
        """A path as a command argument: relative to the repository root if inside it."""
        p = Path(path).resolve()
        try:
            return p.relative_to(self.root).as_posix()
        except ValueError:
            return str(p)

    def tidy(self, text) -> str:
        text = str(text)
        pairs = [(self.tmp, "<tmp>"), (self.root, "<repo>"), (Path.home(), "~")]
        for folder, name in pairs:
            for form in {str(folder), folder.as_posix(), str(folder).replace("\\", "\\\\")}:
                text = re.sub(re.escape(form), lambda _m, n=name: n, text, flags=re.IGNORECASE)
        return text

    def run(self, label: str, module: str, args, env=None) -> float:
        args = [str(a) for a in args]
        shown = (self.tidy(self.rel(a)).replace("\\", "/") if os.path.isabs(a) else a for a in args)
        print("$ python -m " + module + " " + " ".join(shown))
        log = self.logs / f"{label}.log"
        t0 = time.perf_counter()
        with log.open("wb") as f:
            proc = subprocess.run([sys.executable, "-u", "-m", module, *args], cwd=self.root,
                                  env={**self.env, **(env or {})}, stdout=f, stderr=subprocess.STDOUT)
        seconds = time.perf_counter() - t0
        self.times[label] = seconds
        if proc.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            print(self.tidy("\n".join(tail)))
            raise RuntimeError(f"{label} failed with exit code {proc.returncode}; full log: <tmp>/logs/{label}.log")
        print(f"  {label}: finished in {seconds:.0f} s")
        return seconds

    def log_lines(self, label: str, pattern: str) -> list[str]:
        text = (self.logs / f"{label}.log").read_text(encoding="utf-8", errors="replace")
        return [self.tidy(line) for line in text.splitlines() if re.search(pattern, line)]


# ------------------------------------------------------------------ comparing


def read_csv(path) -> tuple[list, list]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def read_dicts(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cells_equal(a: str, b: str) -> tuple[bool, float]:
    """(equal, largest numeric difference seen); text must match exactly."""
    if a == b:
        return True, 0.0
    try:
        x, y = float(a), float(b)
    except ValueError:
        pass
    else:
        if math.isnan(x) and math.isnan(y):
            return True, 0.0
        d = abs(x - y)
        return d <= ATOL + RTOL * abs(y), d
    if NUMBER.sub("#", a) != NUMBER.sub("#", b):  # numbers inside text, e.g. "sdc=0.992233"
        return False, math.inf
    worst = 0.0
    for p, q in zip(NUMBER.findall(a), NUMBER.findall(b)):
        x, y = float(p), float(q)
        worst = max(worst, abs(x - y))
        if abs(x - y) > ATOL + RTOL * abs(y):
            return False, worst
    return True, worst


def compare_csv(fresh, committed) -> dict:
    fresh, committed = Path(fresh), Path(committed)
    res = {"file": f"{committed.parent.name}/{committed.name}", "ok": True, "rows": 0, "max_abs_diff": 0.0,
           "problem": None, "diffs": []}
    if not committed.is_file() or not fresh.is_file():
        missing = committed if not committed.is_file() else fresh
        res.update(ok=False, problem=f"file missing: {missing.name}")
        return res
    hf, rf = read_csv(fresh)
    hc, rc = read_csv(committed)
    res["rows"] = len(rc)
    if hf != hc:
        res.update(ok=False, problem=f"columns differ: fresh {hf} vs committed {hc}")
        return res
    if len(rf) != len(rc):
        res.update(ok=False, problem=f"{len(rf)} rows fresh, {len(rc)} committed")
    for i, (a, b) in enumerate(zip(rf, rc)):
        bad = []
        for col, x, y in zip(hf, a, b):
            eq, d = cells_equal(x, y)
            if math.isfinite(d):
                res["max_abs_diff"] = max(res["max_abs_diff"], d)
            if not eq:
                bad.append((col, x, y))
        if bad:
            res["ok"] = False
            key = " ".join(f"{c}={v}" for c, v in zip(hf, a) if c in KEY_COLUMNS)
            res["diffs"].append((i + 2, key, bad))  # +2: header line, 1-based
    return res


def report(name: str, results: list[dict], show: int = 5) -> bool:
    ok = all(r["ok"] for r in results)
    files = ", ".join(f"{r['file']} ({r['rows']} rows)" for r in results)
    worst = max((r["max_abs_diff"] for r in results), default=0.0)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {files}; largest numeric difference {worst:.1e}")
    for r in results:
        if r["ok"]:
            continue
        if r["problem"]:
            print(f"      {r['file']}: {r['problem']}")
        if r["diffs"]:
            print(f"      {r['file']}: {len(r['diffs'])} differing rows; first {min(show, len(r['diffs']))}:")
        for line, key, bad in r["diffs"][:show]:
            cells = "; ".join(f"{c}: fresh {x!r} vs committed {y!r}" for c, x, y in bad[:6])
            more = f" (+{len(bad) - 6} more columns)" if len(bad) > 6 else ""
            print(f"        line {line} [{key}] {cells}{more}")
    return ok


# ------------------------------------------------------------------ display


def markdown_tables(text: str) -> list[str]:
    """The markdown tables of a results .md file, in order (runs of lines starting with '|')."""
    tables, cur = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            tables.append("\n".join(cur))
            cur = []
    return tables


def png(path, max_width: int = 1200):
    """A PNG for inline display: on white, at most max_width pixels wide, 256 colours, so the
    saved notebook stays small. The file itself is not changed."""
    from IPython.display import Image
    from PIL import Image as PILImage

    im = PILImage.open(path).convert("RGBA")
    flat = PILImage.new("RGB", im.size, "white")
    flat.paste(im, mask=im.getchannel("A"))
    if flat.width > max_width:
        flat = flat.resize((max_width, round(flat.height * max_width / flat.width)), PILImage.LANCZOS)
    buf = io.BytesIO()
    flat.quantize(colors=256).save(buf, format="PNG", optimize=True)
    return Image(data=buf.getvalue())
