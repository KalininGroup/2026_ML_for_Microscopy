"""First alarm (model_v1) against the one in use (`tip_event.MODEL`) on sparse samples, on the same recordings.

    conda run -n microhack python -m copilot.control.false_alarms_sparse --out DIR --detach     # or without --detach
    conda run -n microhack python -m copilot.control.false_alarms_sparse --selfcheck

Why: the 1000-scan test of `copilot.control.false_alarms` has only dense surface kinds, and track A found that model_v2
misses more on sparse ones (a few objects on an empty background, `copilot.official.sparse`).

Recordings per scan: `official` (the organisers' simulator), `const` (our loop at constant speed) and `const+` (the same
plus the organisers' disturbances), made by the functions of `false_alarms`. Both alarms score the same recordings with
track A's streaming detector, each at the level of its model file. Rows made with other models are ignored.
Seeds: 7,050,000 + i, inside track B's reserved range and not used before; 64 consecutive entries are balanced over
clean / damage class, pixel size and kind. The same command continues a stopped run. DIR: run.log, scans.jsonl, table.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from copilot.control import false_alarms as fa
from copilot.control.speed import ConstantSpeed
from copilot.detect import tip_event as te
from copilot.official import datasets
from copilot.official.sparse import SPARSE_KINDS

LIST = "control_false_alarms_sparse"
datasets.LISTS.setdefault(LIST, {"base": fa.SEED0 + 50_000, "n": 10_000, "classes": (0, 1, 0, 2, 0, 3, 0, 4),
                                 "kinds": SPARSE_KINDS})
ARMS = ("official", "const", "const+")
OLD, NEW = "v1", te.MODEL.stem.removeprefix("model_")
ALARMS = {name: te.load_model(f"model_{name}.npz")["tau"] for name in (OLD, NEW)}       # name: alarm level


def models() -> str:
    """Signature of the two model files and levels."""
    h = hashlib.sha256(json.dumps(ALARMS).encode())
    for name in ALARMS:
        h.update(Path(te.__file__).with_name(f"model_{name}.npz").read_bytes())
    return h.hexdigest()[:16]


def score(h, px: float) -> dict:
    """{alarm name: first alarm line (-1 none), final p} of one recording (trace, retrace)."""
    out = {}
    for name, level in ALARMS.items():
        det = te.TipEventDetector({"pixel_size_nm": px, "n_columns": h.shape[2]}, f"model_{name}.npz")
        p = np.array([det.step(y, h[0, y], h[1, y])[0] for y in range(h.shape[1])])
        out[name] = {"alarm": int(np.argmax(p >= level)) if p[-1] >= level else -1, "p_final": float(p[-1])}
    return out


def run_scan(i: int, name: str = LIST) -> dict:
    t0 = time.perf_counter()
    lab = datasets.label(name, i)
    scan = datasets.generate(lab)
    px, seed, rate = float(lab["pixel_size_nm"]), int(lab["seed"]), float(lab["line_rate_hz"])
    const, _ = fa.record(scan["ideal"], px, seed, ConstantSpeed(rate))
    rec = {"official": np.stack([scan["height_trace"], scan["height_retrace"]]), "const": const,
           "const+": (const + fa.confounders_of(lab, scan)).astype(np.float32)}
    return {"i": i, "models": models(), "seed": seed, "class": lab["degradation_class"], "onset": int(lab["onset_line"]), "px": px,
            "kind": lab["sample_category"], "n_lines": datasets.N,
            "arms": {a: score(h, px) for a, h in rec.items()}, "wall_s": time.perf_counter() - t0}


def outcome(row: dict, arm: str, name: str) -> str:
    """As the organisers count: an alarm before the onset line is early, none at all is missed."""
    a = row["arms"][arm][name]["alarm"]
    if row["class"] == 0:
        return "false" if a >= 0 else "quiet"
    return "missed" if a < 0 else "early" if a < row["onset"] else "valid"


def table(rows: list[dict]) -> str:
    rng = np.random.default_rng(0)

    def rate(k, n):
        lo, hi = fa.wilson(k, n)
        return f"{k}/{n} = {100 * k / max(n, 1):.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]"

    def med(x):
        if not x:
            return "-"
        b = np.median(rng.choice(np.asarray(x), (4000, len(x))), axis=1)
        return f"{np.median(x):.0f} [{np.percentile(b, 2.5):.0f}, {np.percentile(b, 97.5):.0f}]"

    def pair(a, b):
        new, old = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
        d, lo, hi = fa.paired_diff(new, old, len(a))
        return f"+{new} / -{old}, {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}], p {fa.sign_p(new, old):.2g}"

    rows = sorted(rows, key=lambda r: r["i"])
    clean, dam = [r for r in rows if r["class"] == 0], [r for r in rows if r["class"]]
    out = [f"sparse samples, {len(clean)} clean and {len(dam)} damaged scans; "
           + "; ".join(f"{n}: model_{n}.npz at {t}" for n, t in ALARMS.items()) + "; [95 % intervals]"]
    for arm in ARMS:
        out.append(f"\n{arm}")
        o = {n: ([outcome(r, arm, n) for r in clean], [outcome(r, arm, n) for r in dam]) for n in ALARMS}
        late = {n: {r["i"]: r["arms"][arm][n]["alarm"] - r["onset"] for r, x in zip(dam, o[n][1]) if x == "valid"} for n in o}
        for n, (c, d) in o.items():
            out.append(f"  {n}: false {rate(c.count('false'), len(c))} | missed {rate(d.count('missed'), len(d))} | early "
                       f"{rate(d.count('early'), len(d))} | missed or early {rate(len(d) - d.count('valid'), len(d))} | "
                       f"delay {med(list(late[n].values()))} lines")
        (c1, d1), (c2, d2) = o[OLD], o[NEW]
        out.append(f"  {NEW} against {OLD}, scan by scan:")
        out.append(f"    false            {pair([x == 'false' for x in c1], [x == 'false' for x in c2])}")
        for text, bad in (("missed", ("missed",)), ("early", ("early",)), ("missed or early", ("missed", "early"))):
            out.append(f"    {text:<16} {pair([x in bad for x in d1], [x in bad for x in d2])}")
        dd = [late[NEW][i] - late[OLD][i] for i in late[OLD] if i in late[NEW]]
        out.append(f"    delay where both in time (n {len(dd)}): median change {med(dd)}")
        masked = sum(x == "early" and y == "missed" for x, y in zip(d1, d2))
        out.append(f"    missed by {NEW} only, with {OLD} alarming before the damage: {masked}")
        for key, values in (("kind", SPARSE_KINDS), ("class", tuple(fa.CLASS_NAMES)), ("px", (1.0, 5.0))):
            for v in values:
                c = [k for k, r in enumerate(clean) if r[key] == v]
                d = [k for k, r in enumerate(dam) if r[key] == v]
                cell = " | ".join(f"{n}: " + (f"false {sum(o[n][0][k] == 'false' for k in c)}/{len(c)}, " if c else "")
                                  + f"missed {sum(o[n][1][k] == 'missed' for k in d)}, early {sum(o[n][1][k] == 'early' for k in d)} of {len(d)}"
                                  for n in ALARMS)
                out.append(f"    {fa.CLASS_NAMES.get(v, v) if key == 'class' else f'{v:g} nm/px' if key == 'px' else v:<15} {cell}")
    return "\n".join(out)


def run(n: int, workers: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scans.jsonl"
    done = {}
    if path.exists():
        for text in path.read_text("utf-8").splitlines():
            try:
                r = json.loads(text)
                if r.get("models") == models():
                    done[r["i"]] = r
            except json.JSONDecodeError:                  # cut off by a stop
                pass
        path.write_text("".join(json.dumps(r) + "\n" for r in done.values()), "utf-8")
    todo = [b + 37 * j % 64 for b in range(0, n, 64) for j in range(64) if b + 37 * j % 64 < n]
    todo = [i for i in todo if i not in done]
    t0 = time.perf_counter()
    with open(out / "run.log", "a", encoding="utf-8") as logf, open(path, "a", encoding="utf-8") as sink:
        def log(text):
            print(text, flush=True)
            logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
            logf.flush()

        log(f"{n} scans, {len(done)} already done, {workers} workers")
        with ProcessPoolExecutor(workers, initializer=fa._one_thread) as pool:
            for f in as_completed({pool.submit(run_scan, i): i for i in todo}):
                r = f.result()
                sink.write(json.dumps(r) + "\n")
                sink.flush()
                done[r["i"]] = r
                log(f"{len(done)}/{n} scan {r['i']} class {r['class']} onset {r['onset']} {r['px']:g} nm/px {r['kind']}: "
                    f"{r['wall_s']:.1f} s; " + " ".join(f"{a} {v[OLD]['alarm']}/{v[NEW]['alarm']}" for a, v in r["arms"].items()))
        log(f"finished in {time.perf_counter() - t0:.0f} s")
    text = table([r for r in done.values() if r["i"] < n])
    (out / "table.txt").write_text(text + "\n", "utf-8")
    print(text)
    return 0


def _self_check() -> int:
    """The scores are those of the main bench; labels are balanced, fresh and sparse."""
    labs = [datasets.label(LIST, i) for i in range(64)]
    combos = {(l["degradation_class"], l["pixel_size_nm"], l["sample_category"]) for l in labs}
    assert len(combos) == 40 and all(l["sample_source"] == "sparse" for l in labs)
    assert sum(l["degradation_class"] == 0 for l in labs) == 32
    lo = datasets.LISTS[LIST]["base"]
    assert fa.SEED0 + 1000 < lo and lo + 10_000 <= fa.SEED0 + fa.N_MAX
    print("ok   64 entries: half clean, balanced over class, pixel size and sparse kind; seeds in the reserved range")
    lab = datasets.label(LIST, 1)
    scan = datasets.generate(lab)
    px = float(lab["pixel_size_nm"])
    const, _ = fa.record(scan["ideal"], px, int(lab["seed"]), ConstantSpeed(float(lab["line_rate_hz"])))
    for tag, h in (("official", np.stack([scan["height_trace"], scan["height_retrace"]])), ("const", const)):
        s = score(h, px)
        d = fa.detect(h[0], h[1], px, int(lab["onset_line"]))
        assert (s[NEW]["alarm"], s[NEW]["p_final"]) == (d["alarm"], d["p_final"]), (tag, s, d)
        assert s[OLD]["p_final"] != s[NEW]["p_final"]
    print("ok   the alarm in use: same alarm line and final score as `false_alarms.detect` on two recordings; the two models differ")
    print("all checks passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scans", type=int, default=640, help="half of them clean; a multiple of 64 is balanced")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return _self_check()
    if a.out is None or a.out.resolve().is_relative_to(fa.ROOT):
        ap.error("give --out, a folder outside the repo")
    if not a.detach:
        return run(a.scans, a.workers, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
             | subprocess.CREATE_BREAKAWAY_FROM_JOB} if os.name == "nt" else {"start_new_session": True}
    cmd = [sys.executable, "-m", "copilot.control.false_alarms_sparse", "--out", str(a.out.resolve()), "--scans",
           str(a.scans), "--workers", str(a.workers)]
    with open(a.out / "stdout.txt", "a") as so, open(a.out / "stderr.txt", "a") as se:
        p = subprocess.Popen(cmd, cwd=fa.ROOT, stdin=subprocess.DEVNULL, stdout=so, stderr=se, **flags)
    time.sleep(15)
    print(f"FAILED to start, see {a.out / 'stderr.txt'}" if p.poll() is not None else f"running, process id {p.pid}")
    return 0 if p.poll() is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
