"""Build the server calibration table of the cone-angle solver from the practice runs under runs/.

    python scripts/cone_calibrate.py            # report only
    python scripts/cone_calibrate.py --write    # also write src/semhunt/solvers/data/cone_server_cal.json

What it uses: the bracketing probes (scripts/probe.py; rows in runs/probe.jsonl, early ones in
runs/cone_bounds_legacy.json). Each probe run measures a practice specimen with the normal solver and then sends
answers chosen so that the server's accept / refuse says on which side of a threshold the true angle lies. A
practice specimen is a function of the task and the try number, so the same specimen comes back (to another key at
the same try number); visits are grouped by (pitch, fill, fitted angle) and their bounds intersected. A specimen
whose bounds leave ONE value of the generator's 0.1 degree grid has a known truth; those give the pairs
(fit, truth) of the table.

The report is a cross-validation over specimens of what the solver would send: the kernel calibration in the
fitted angle (cone.cal_ratio) followed by the grid snap, against the truth. It uses practice (zero-point) sessions
only; no scoring id is involved.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from semhunt import physics as ph                       # noqa: E402
from semhunt.solvers import _metalens as ml             # noqa: E402
from semhunt.solvers import cone as cn                  # noqa: E402
from semhunt.solvers import _conesrv                    # noqa: E402

RUNS = ROOT / "runs"
CACHE = RUNS / "cache" / "cone_cal"
GRID = cn.GRID_DEG


# ---------------------------------------------------------------- bounds of the true angle, per run folder
def _start(folder: str) -> dt.datetime:
    m = re.search(r"(\d{8})-(\d{6})", folder)
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def _first_answers() -> dict[str, float]:
    """First submitted value [rad] of every cone practice run (cached: a finished run does not change)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / "first_answers.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    now = time.time()
    for d in sorted(glob.glob(str(RUNS / "*-practice-cone-angle"))):
        name = os.path.basename(d)
        if name in cache:
            continue
        val = None
        try:
            for line in open(d + "/trace.jsonl"):
                e = json.loads(line)
                if e.get("type") == "call" and e.get("kind") == "submit":
                    val = (e["detail"].get("answer") or {}).get("value")
                    break
        except (OSError, ValueError):
            continue
        if val is not None or now - os.path.getmtime(d) > 600:
            cache[name] = val
    cp.write_text(json.dumps(cache))
    return cache


def probe_rows() -> list[dict]:
    """Cone rows of runs/probe.jsonl, each tied to the run that sent its first answer. Older rows stored the newest
    run folder, which was the wrong one when two probes ran at once: the value and the start time must both agree."""
    p = RUNS / "probe.jsonl"
    if not p.exists():
        return []
    first = _first_answers()
    rows = []
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("task") == "cone-angle" and "G" in r:
            rows.append(r)
    # the try number of a row: stored by newer rows; for older ones the ledger line written at the same moment
    led = []
    lp = RUNS / "ledger.jsonl"
    if lp.exists():
        for line in open(lp):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("task") == "cone-angle" and e.get("tries") is not None:
                led.append((dt.datetime.strptime(e["time"], "%Y-%m-%d %H:%M:%S"), e["tries"]))
    for r in rows:
        if r.get("tries") is None:
            te = dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S")
            m = [n for t, n in led if abs((te - t).total_seconds()) <= 2]
            r["tries"] = m[0] if len(m) == 1 else None
    used: set[str] = set()
    out = []
    for r in rows:
        cur = os.path.basename(r["folder"]) if r.get("folder") else None
        if r.get("thresholds"):
            a0 = r["thresholds"][0] * 0.9
            te = dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S")
            m = [d for d, v in first.items() if v is not None and abs(v / a0 - 1) < 1e-9
                 and -2 <= (te - _start(d)).total_seconds() <= 150 and d not in used]
            if cur in m:
                pass
            elif m:
                cur = max(m, key=_start)
            else:
                continue
        if cur is None or cur in used:
            continue
        used.add(cur)
        out.append(dict(r, folder=cur))
    return out


def bounds() -> dict[str, tuple[float, float, int | None]]:
    """{run folder: (lo, hi, try number or None)} with lo < truth <= hi in degrees."""
    out: dict[str, tuple[float, float, int | None]] = {}
    legacy = RUNS / "cone_bounds_legacy.json"
    if legacy.exists():
        for k, v in json.loads(legacy.read_text()).items():
            out[k] = (v["lo"], v["hi"], None)
    for r in probe_rows():
        G = math.degrees(r["G"])
        th = r.get("thresholds")
        if th is not None:
            t = [math.degrees(x) for x in th]
            i = r["index"]
            lo, hi = (t[i - 1] if i > 0 else 0.0), (t[i] if i < len(t) else 99.0)
        else:
            lo, hi = {"<= G-2g": (0.0, G - 1.5 * GRID), "G-g": (G - 1.5 * GRID, G - 0.5 * GRID),
                      "G": (G - 0.5 * GRID, G + 0.5 * GRID), ">= G+g": (G + 0.5 * GRID, 99.0)}.get(r.get("class"), (None, None))
        if lo is not None:
            out[r["folder"]] = (lo, hi, r.get("tries"))
    return out


def grid_values(lo: float, hi: float) -> list[float]:
    """Grid values inside (lo, hi]."""
    k0, k1 = math.floor(lo / GRID + 1e-6) + 1, math.floor(hi / GRID + 1e-6)
    return [round(k * GRID, 4) for k in range(k0, k1 + 1)]


def mixed_folders() -> set[str]:
    """Run folders that hold two runs (two processes started in the same second, before run folders were made
    exclusively): their frames overwrote each other. Cached, as a finished folder does not change."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / "mixed.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    now = time.time()
    young = set()
    for d in glob.glob(str(RUNS / "*-practice-cone-angle")):
        name = os.path.basename(d)
        if name in cache:
            continue
        try:
            bad = sum(1 for line in open(d + "/trace.jsonl") if line.startswith('{"seq": 0,')) != 1
        except OSError:
            bad = True
        if now - os.path.getmtime(d) > 300:
            cache[name] = bad
        elif bad:
            young.add(name)
    cp.write_text(json.dumps(cache))
    return {k for k, v in cache.items() if v} | young


# ---------------------------------------------------------------- the solver's fit of a stored run
def profile(folder: Path) -> dict | None:
    """Combined pillar profile of a run, from its saved measurement frames (as the solver builds it)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / (hashlib.md5(str(folder).encode()).hexdigest()[:16] + ".npz")
    if c.exists():
        z = np.load(c)
        return {k: z[k] for k in z.files}
    parts = []
    for j in sorted(glob.glob(str(folder / "frames" / "*.json"))):
        m = json.load(open(j))
        if m.get("why") != "pillars":
            continue
        cc = m["controls"]
        pix = m["readouts"]["pixel"] * 1e6 * ph.field_scale(cc["wd"], cc["focus"])
        parts.append(ml.frame_profile(np.asarray(Image.open(j[:-5] + ".png")), pix,
                                      p_hint_um=parts[0]["pitch_um"] if parts else None))
    if not parts:
        return None
    pr = ml.combine_profiles(parts)
    out = {"r": pr["r"], "p": pr["p"], "n": pr["n"], "pitch_um": np.float64(pr["pitch_um"])}
    np.savez(c, **out)
    return out


def specimens(verbose: bool = False) -> list[dict]:
    """One entry per practice specimen met by a bracketing run: its fits and the bounds of its true angle."""
    fp = CACHE / f"fits_{cn.bank().interp}_{cn.BLUR_FIT_MAX:g}.json"
    CACHE.mkdir(parents=True, exist_ok=True)
    fits = json.loads(fp.read_text()) if fp.exists() else {}
    n0 = len(fits)
    visits = []
    mixed = mixed_folders()
    for k, (lo, hi, tries) in sorted(bounds().items()):
        d = RUNS / k
        if k in mixed or not (d / "trace.jsonl").exists():
            continue
        pr = profile(d)
        if pr is None:
            continue
        if k not in fits:
            f = cn.fit_profile(pr)
            fits[k] = {x: float(f[x]) for x in ("cone", "rad", "blur", "gain", "cost")}
        f = fits[k]
        pitch = float(pr["pitch_um"])
        visits.append(dict(folder=k, lo=lo, hi=hi, tries=tries, fit=f["cone"], rad=f["rad"], blur=f["blur"], gain=f["gain"],
                           pitch=round(pitch, 2), fill=2 * f["rad"] / pitch))
    if len(fits) != n0:
        fp.write_text(json.dumps(fits))
    # Visits of one specimen: the same try number (any key), or, where the number is not known, the same pitch
    # and fill with fits that agree (repeat visits agree to 0.0 % in the median, 0.2 % at the 90th percentile).
    # A try number is not to be trusted when two processes ran the same practice task on one key at the same time
    # (Dec 16, 03:58 to 04:20: each start ended the other's run, and the run that went on carried a number one off).
    # Visits that share a number but not the lattice are therefore split: the largest set (the earliest on a tie)
    # keeps the number, the others are matched by what they measured.
    by_try: dict = {}
    for v in visits:
        if v["tries"] is not None:
            by_try.setdefault(v["tries"], []).append(v)
    for vs in by_try.values():
        sets: list[list[dict]] = []
        for v in sorted(vs, key=lambda q: q["folder"]):
            for g in sets:
                if g[0]["pitch"] == v["pitch"] and abs(v["fit"] / g[0]["fit"] - 1) <= 0.02:
                    g.append(v)
                    break
            else:
                sets.append([v])
        if len(sets) > 1:
            keep = max(sets, key=len)                    # max returns the first of equals: the earliest
            for g in sets:
                if g is not keep:
                    for v in g:
                        v["tries"] = None
    visits.sort(key=lambda s: (s["pitch"], s["fit"]))

    def same(a: dict, b: dict) -> bool:
        if a["tries"] is not None and b["tries"] is not None:
            return a["tries"] == b["tries"]
        return a["pitch"] == b["pitch"] and abs(a["fill"] - b["fill"]) <= 0.008 and abs(a["fit"] / b["fit"] - 1) < 0.008

    groups: list[list[dict]] = []
    for s in visits:
        for g in groups:
            if any(same(s, r) for r in g):
                g.append(s)
                break
        else:
            groups.append([s])
    out = []
    for g in groups:
        lo, hi = max(s["lo"] for s in g), min(s["hi"] for s in g)
        if max(s["pitch"] for s in g) != min(s["pitch"] for s in g) or max(s["fit"] for s in g) / min(s["fit"] for s in g) > 1.02:
            print("  NOTE: visits grouped by try number disagree:", [(s["folder"][:15], s["tries"], s["pitch"], round(s["fit"], 3)) for s in g])
            continue
        cand = grid_values(lo, hi) if hi < 90 and lo > 0.5 else None
        out.append(dict(pitch=g[0]["pitch"], fill=float(np.mean([s["fill"] for s in g])),
                        fit=float(np.mean([s["fit"] for s in g])), fits=[s["fit"] for s in g],
                        blur=float(np.mean([s["blur"] for s in g])), gain=float(np.mean([s["gain"] for s in g])),
                        rad=float(np.mean([s["rad"] for s in g])),
                        lo=lo, hi=hi, cand=cand, truth=cand[0] if cand and len(cand) == 1 else None,
                        bad=lo >= hi, first=min(s["folder"] for s in g), visits=len(g),
                        tries=sorted({s["tries"] for s in g if s["tries"] is not None})))
    return sorted(out, key=lambda s: s["fit"])


# ---------------------------------------------------------------- cross-validation of what the solver would send
def table(pin: list[dict]) -> dict:
    """The calibration table in the form cone.cal_ratio takes."""
    f = np.array([s["fit"] for s in pin])
    t = np.array([s["truth"] for s in pin])
    return {"fit": f, "q": f / t, "x": {k: np.array([s[k] for s in pin]) for k in cn.CAL_UNIT}}


def items_for(pin: list[dict]) -> list[dict]:
    """The pinned specimens with the profile of their first visit, as _conesrv.train takes them."""
    out = []
    for s in pin:
        pr = profile(RUNS / s["first"])
        f = cn.fit_profile(pr) if s["visits"] > 1 else None       # the first visit's own fit, not the mean over visits
        out.append(dict(s, pr=pr, rad=(f or s)["rad"], blur=(f or s)["blur"], fit1=(f or {"cone": s["fit"]})["cone"]))
    return out


def cross_validate(pin: list[dict], bw: float, folds: int = 0, covars: tuple = (), ridge: float | None = None,
                   templates: float | None = None, extra: list[dict] | None = None, rad_ridge: float | None = None) -> np.ndarray:
    """Rows (truth, estimate, sent) with each specimen calibrated without itself (folds=0: leave one out).
    ``templates``: also train the server templates (kernel width in degrees) on the other folds and answer as the
    solver does; ``pin`` must then come from ``items_for``. ``extra``: more training specimens (never tested)."""
    T = table(pin)
    t = np.array([s["truth"] for s in pin])
    idx = np.random.default_rng(1).permutation(len(pin))
    fold = np.arange(len(pin)) if not folds else np.argsort(idx) % folds
    out = np.zeros((len(pin), 3))
    for f in sorted(set(fold)) if templates else [None]:
        tm = None
        if templates:
            tm = _conesrv.train(cn.bank(), [s for s, k in zip(pin, fold) if k != f] + list(extra or []), bw=templates, rad_ridge=rad_ridge)
        for i, s in enumerate(pin):
            if templates and fold[i] != f:
                continue
            m = fold != fold[i]
            sub = {"fit": T["fit"][m], "q": T["q"][m], "x": {k: v[m] for k, v in T["x"].items()}}
            feats = {k: s[k] for k in cn.CAL_UNIT}
            if tm is None:
                q = cn.cal_ratio(s["fit"], feats=feats, cal=sub, bw=bw, covars=covars, ridge=ridge)
                est = s["fit"] / q
            else:
                fit = {"cone": s["fit1"], "rad": s["rad"], "blur": s["blur"]}
                _, how = cn.answer_deg(s["fit1"], True, feats=feats, pr=s["pr"], fit=fit, cal=sub, templates=tm)
                est = how["estimate"]
            out[i] = (t[i], est, round(est / GRID) * GRID)
    return out


ONEPASS_CACHE = RUNS / "cache" / "cone_onepass.pkl"
ONEPASS_SINCE = "20261216-034600"            # the first one-pass practice runs


def one_pass_items(two: bool = False) -> tuple[list[dict], int]:
    """Specimens of known truth as ONE-PASS runs saw them (a practice cone run whose trace has exactly one
    "stigmation pass" decision), in the order met, one item per specimen (its first one-pass visit). The truth is that
    of the specimen with the run's try number (pinned by any bracketing run, one- or two-pass); when the measurement
    does not fit that specimen (two processes on one key shift the number by one) the specimen is found by
    measurement, if exactly one truth fits. Returns the items (as ``_conesrv.train`` and ``table`` take them) and
    the number identified by measurement. ``two``: instead, the specimens whose truth is one of two neighboring
    grid values (by try number only), with the mean of the two as truth and weight 0.5."""
    import pickle
    c = pickle.loads(ONEPASS_CACHE.read_bytes()) if ONEPASS_CACHE.exists() else {}
    for f in sorted(RUNS.glob("20261216-*-practice-cone-angle")) + sorted(RUNS.glob("20261217-*-practice-cone-angle")):
        b = f.name
        if b in c or b[:15] < ONEPASS_SINCE or not (f / "run.json").exists():
            continue
        if time.time() - (f / "run.json").stat().st_mtime < 30:
            continue                                         # may still be written
        r = json.loads((f / "run.json").read_text())
        passes, how = 0, None
        for line in open(f / "trace.jsonl"):
            if '"stigmation pass' in line and '"decision"' in line:
                passes += 1
            if '"calibration and grid"' in line:
                how = json.loads(line)["data"]
        if not r.get("fit"):
            c[b] = None
            continue
        pr = profile(f) if passes == 1 else None
        fit = cn.fit_profile(pr) if pr is not None else None
        c[b] = dict(folder=b, tries=r.get("tries"), passes=passes, pr=pr, fit1=fit and fit["cone"], rad=fit and fit["rad"],
                    blur=fit and fit["blur"], gain=fit and fit["gain"], est_then=how and how.get("estimate"))
    ONEPASS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ONEPASS_CACHE.write_bytes(pickle.dumps(c))
    sp = specimens()
    by_try = {t: q for q in sp for t in (q["tries"] or [])}
    items, seen, off = [], set(), 0
    for v in (v for _, v in sorted(c.items()) if v and v["passes"] == 1 and v["pr"] is not None):
        pitch = float(v["pr"]["pitch_um"])
        p2, fill = round(pitch, 2), 2 * v["rad"] / pitch
        def ok(q):
            return q["pitch"] == p2 and abs(q["fill"] - fill) <= 0.008 and abs(q["fit"] / v["fit1"] - 1) <= 0.025
        q = by_try.get(v["tries"])
        if two:
            if q is None or not ok(q) or not (q["cand"] and len(q["cand"]) == 2) or q["first"] in seen:
                continue
            seen.add(q["first"])
            items.append(dict(v, truth=float(np.mean(q["cand"])), w=0.5, fit=v["fit1"], pitch=p2, fill=fill, first=v["folder"], visits=1, spec=q["first"]))
            continue
        if q is None or not ok(q):
            m = [x for x in sp if ok(x) and x["truth"] is not None]
            if len({x["truth"] for x in m}) != 1:
                continue
            q = min(m, key=lambda x: abs(x["fit"] / v["fit1"] - 1))
            off += 1
        if q["truth"] is None or q["first"] in seen:
            continue
        seen.add(q["first"])
        items.append(dict(v, truth=q["truth"], fit=v["fit1"], pitch=p2, fill=fill, first=v["folder"], visits=1, spec=q["first"]))
    return items, off


def one_pass_main(a) -> None:
    """Forward test of tables learned from one-pass runs, and (--write) the tables the solver loads for a run that
    made one stigmation pass (``cone.CAL_FILE_1P`` and ``_conesrv.FILE_1P``)."""
    items, off = one_pass_items()
    two_items = [] if a.no_two else one_pass_items(two=True)[0]
    two_first = {x["first"]: i for i, x in enumerate(two_items)}
    rr = None if a.rad_ridge.lower() == "none" else float(a.rad_ridge)
    tbw = float(a.template_bw)
    print(f"one-pass specimens of known truth: {len(items)} ({off} identified by measurement, not by try number); "
          f"with two candidates left: {len(two_items)}")
    n = int(0.67 * len(items))
    trn, test = items[:n], items[n:]
    if len(trn) >= 30 and len(test) >= 8:
        truth = np.array([x["truth"] for x in test])
        def report(lab, est):
            est = np.array(est)
            g = np.round(est / GRID) * GRID
            print(f"   {lab:<40} mean {100 * (est / truth - 1).mean():+.3f} % sd {100 * (est / truth - 1).std():.3f} % | "
                  f"exact {100 * np.mean(np.abs(g - truth) < 0.05):.0f} % | points lost {np.mean(500 * np.abs(g - truth) / truth / 0.10):.1f}")
        print(f"forward test: trained on the first {len(trn)}, tested on the last {len(test)}")
        report("what the run sent then (other tables)", [x["est_then"] for x in test])
        cal = table(trn)
        # two-candidate specimens met before the first test specimen (run folders sort by time)
        trn2 = [x for x in two_items if x["first"] < test[0]["first"]]
        for lab, extra in (("", []), (f" + {len(trn2)} two-candidate", trn2)) if trn2 else (("", []),):
            tm = _conesrv.train(cn.bank(), trn + extra, bw=tbw, rad_ridge=rr)
            ker, tem = [], []
            for x in test:
                _, how = cn.answer_deg(x["fit1"], True, pr=x["pr"], fit={"cone": x["fit1"], "rad": x["rad"], "blur": x["blur"]}, cal=cal, templates=tm)
                ker.append(how["kernel_estimate"])
                tem.append(how["estimate"])
            if not lab:
                report("one-pass kernel calibration", ker)
            report(f"one-pass templates (kernel {tbw:.2f} deg){lab}", tem)
    if a.write:
        doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "interp": cn.bank().interp, "blur_max_nm": cn.BLUR_FIT_MAX, "passes": 1,
               "note": "practice specimens of known true cone angle as ONE-PASS runs measured them "
                       "(scripts/cone_calibrate.py --passes 1); pairs are [fit, truth] in degrees",
               "pairs": [[round(x["fit"], 4), x["truth"]] for x in items],
               "detail": [{"pitch": x["pitch"], "fill": round(x["fill"], 4), "blur": round(x["blur"], 3), "gain": round(x["gain"], 4),
                           "rad": round(x["rad"], 5), "visits": 1, "tries": x["tries"], "first": x["first"]} for x in items]}
        cn.CAL_FILE_1P.write_text(json.dumps(doc, indent=1))
        print(f"wrote {cn.CAL_FILE_1P} ({len(items)} pairs)")
        tm = _conesrv.train(cn.bank(), items + two_items, bw=tbw, rad_ridge=rr)
        tm.meta.update(made=time.strftime("%Y-%m-%d %H:%M"), interp=cn.bank().interp, passes=1, two_candidate=len(two_items))
        tm.save(_conesrv.FILE_1P)
        print(f"wrote {_conesrv.FILE_1P} ({tm.meta['specimens']} specimens)")


def forward_test(items: list[dict], two_items: list[dict], T: int, tbw: float, rad_ridge: float | None) -> None:
    """Train on specimens first met before try ``T``, test on those met from ``T`` on (two-candidate specimens count
    with the mean of the two, which adds up to 0.05 degrees of error). Prints the kernel calibration and the templates."""
    def t0(x):
        return min(x["tries"]) if x["tries"] else None
    trn = [x for x in items if t0(x) is not None and t0(x) < T]
    trn2 = [x for x in two_items if t0(x) is not None and t0(x) < T]
    test = [dict(x, one=True) for x in items if t0(x) is not None and t0(x) >= T] + [dict(x, one=False) for x in two_items if t0(x) is not None and t0(x) >= T]
    if len(trn) < 20 or len(test) < 8:
        return
    cal = table(trn)
    truth = np.array([x["truth"] for x in test])
    one = np.array([x["one"] for x in test])
    tm = _conesrv.train(cn.bank(), trn + trn2, bw=tbw, rad_ridge=rad_ridge)
    ker, tem = [], []
    for x in test:
        _, how = cn.answer_deg(x["fit1"], True, pr=x["pr"], fit={"cone": x["fit1"], "rad": x["rad"], "blur": x["blur"]}, cal=cal, templates=tm)
        ker.append(how["kernel_estimate"])
        tem.append(how["estimate"])
    print(f"  forward test: trained on {len(trn)} pinned and {len(trn2)} two-candidate specimens met before try {T}, tested on {len(test)} later ones ({int(one.sum())} pinned)")
    for lab, est in (("kernel calibration", np.array(ker)), ("server templates", np.array(tem))):
        e = 100 * np.abs(est / truth - 1)
        es = 100 * np.abs(np.round(est / GRID) * GRID / truth - 1)
        hi = truth >= 9
        print(f"      {lab:>18}: mean |err| {e.mean():.2f} % unsnapped (below 9: {e[~hi].mean():.2f}, 9 and above: {e[hi].mean():.2f}); "
              f"pinned ones as sent {es[one].mean():.2f} %, exact {100 * (es[one] < 0.05).mean():.0f} %, points lost {50 * es[one].mean():.0f} of 1000")


def summary(o: np.ndarray) -> str:
    e = 100 * np.abs(o[:, 1] / o[:, 0] - 1)
    s = 100 * np.abs(o[:, 2] / o[:, 0] - 1)
    return (f"mean |err| {e.mean():.2f} % unsnapped, {s.mean():.2f} % as sent; exact {100 * (s < 0.05).mean():.0f} %; "
            f"worst {s.max():.1f} %; points lost on average {50 * s.mean():.0f} of 1000")


def export_known(path: str) -> int:
    """The table for ``probe.py --known``: per specimen the try numbers it was met at and what is still open."""
    rows = [dict(tries=s["tries"], lo=s["lo"], hi=s["hi"], pitch=s["pitch"], fill=round(s["fill"], 4), lin=round(s["fit"], 4))
            for s in specimens() if not s["bad"]]
    tmp = path + ".tmp"
    Path(tmp).write_text(json.dumps(rows))
    os.replace(tmp, path)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="write the table the solver loads")
    ap.add_argument("--list", action="store_true", help="print every specimen")
    ap.add_argument("--covars", action="store_true", help="compare calibrations with extra fit quantities")
    ap.add_argument("--no-templates", action="store_true", help="skip the server templates (training and cross-validation)")
    ap.add_argument("--template-bw", default="0.4", help="kernel width of the server templates in degrees")
    ap.add_argument("--rad-ridge", default="0.3", help="ridge of the templates' slope in the pillar radius ('none': no slope)")
    ap.add_argument("--no-two", action="store_true", help="train the templates on pinned specimens only (default: those with two "
                                                          "candidates left as well, at half weight and the mean of the two)")
    ap.add_argument("--cv", action="store_true", help="five-fold cross-validation of the templates as well (optimistic, see the note it prints)")
    ap.add_argument("--forward", default="150,200", help="forward tests: train on specimens met before these try numbers, test on later ones")
    ap.add_argument("--passes", type=int, default=2, help="1: the tables for runs with one stigmation pass, from one-pass practice runs "
                                                          "(forward test, and with --write the files); 2: the two-pass tables")
    ap.add_argument("--known", default=None, help="write the table of specimens met so far for probe.py --known")
    ap.add_argument("--loop", type=float, default=0.0, help="with --known: refresh it every 90 s for this many hours")
    a = ap.parse_args()
    if a.passes == 1 and not a.known:
        one_pass_main(a)
        return
    if a.known:
        end = time.time() + 3600 * a.loop
        while True:
            try:
                print(time.strftime("%H:%M:%S"), export_known(a.known), "specimens in", a.known, flush=True)
            except Exception as e:                     # a run being written: try again at the next round
                print(time.strftime("%H:%M:%S"), "export failed:", type(e).__name__, str(e)[:120], flush=True)
            if time.time() >= end:
                return
            time.sleep(90)
    sp = specimens()
    bad = [s for s in sp if s["bad"]]
    pin = [s for s in sp if s["truth"] is not None and not s["bad"]]
    two = [s for s in sp if s["cand"] and len(s["cand"]) == 2]
    print(f"{len(sp)} specimens, {len(pin)} with the truth pinned to one grid value, {len(two)} to two, "
          f"{len(bad)} with contradictory bounds (left out)")
    if a.list:
        for s in sp:
            c = s["cand"]
            print("  fit %7.3f | pitch %.2f fill %.2f | blur %4.1f gain %.3f | truth %s%s | visits %d" % (
                s["fit"], s["pitch"], s["fill"], s["blur"], s["gain"],
                c if c and len(c) <= 3 else "(%.2f, %.2f]" % (s["lo"], min(s["hi"], 99)),
                "  ratio %.4f" % (s["fit"] / s["truth"]) if s["truth"] else "", s["visits"]))
    if len(pin) < 8:
        print("too few pinned specimens for a table")
        return
    t = np.array([s["truth"] for s in pin])
    for lab, m in (("below 6", t < 6), ("6 to 9", (t >= 6) & (t < 9)), ("9 to 11", (t >= 9) & (t < 11)), ("11 and above", t >= 11)):
        q = np.array([s["fit"] / s["truth"] for s, k in zip(pin, m) if k])
        if len(q):
            print(f"  fit / truth {lab:>12}: n {len(q):3d}  mean {q.mean():.4f}  sd {q.std():.4f}  range {q.min():.3f} to {q.max():.3f}")
    for bw in (0.3, 0.5, 0.8, 1.2):
        print(f"  kernel {bw:.1f} deg, leave one out: {summary(cross_validate(pin, bw))}")
    if a.covars:
        for cv in ((), ("blur",), ("blur", "fill"), ("blur", "pitch"), ("blur", "gain"), ("blur", "fill", "pitch"), ("pitch",), ("fill",)):
            for bw in (0.5, 0.8, 1.2):
                for ridge in (0.03, 0.3, 3.0):
                    o = cross_validate(pin, bw, covars=cv, ridge=ridge)
                    hi = o[:, 0] >= 9
                    e = 100 * np.abs(o[:, 2] / o[:, 0] - 1)
                    print(f"  {'+'.join(cv) or 'angle only':>16} kernel {bw:.1f} ridge {ridge:<4g}: as sent {e.mean():.2f} % | "
                          f"below 9: {e[~hi].mean():.2f} | 9 and above: {e[hi].mean():.2f} | exact {100 * (e < 0.05).mean():.0f} %")
                    if not cv:
                        break
    o = cross_validate(pin, cn.CAL_BW, folds=5, covars=cn.CAL_COVARS)
    print(f"  the solver's setting (kernel {cn.CAL_BW:.1f} deg, covariates {list(cn.CAL_COVARS) or 'none'}), five folds: {summary(o)}")
    for lab, m in (("below 9", o[:, 0] < 9), ("9 and above", o[:, 0] >= 9)):
        if m.any():
            print(f"      {lab:>12}: {summary(o[m])}")
    def bands(o):
        for lab, m in (("below 6", o[:, 0] < 6), ("6 to 9", (o[:, 0] >= 6) & (o[:, 0] < 9)), ("9 to 11", (o[:, 0] >= 9) & (o[:, 0] < 11)), ("11 and above", o[:, 0] >= 11)):
            if m.any():
                print(f"      {lab:>12}: n {m.sum():3d}  {summary(o[m])}")
    items = None
    rr = None if a.rad_ridge.lower() == "none" else float(a.rad_ridge)
    tbw = float(a.template_bw)
    two_items = []
    if not a.no_templates:
        items = items_for(pin)
        two_items = [] if a.no_two else [dict(x, truth=float(np.mean(x["cand"])), w=0.5) for x in items_for(two)]
        what = f"kernel {tbw:.2f} deg, radius ridge {rr}, {'with' if two_items else 'without'} two-candidate specimens"
        if a.cv:
            o = cross_validate(items, cn.CAL_BW, folds=5, templates=tbw, extra=two_items, rad_ridge=rr)
            print(f"  server templates ({what}), five folds: {summary(o)}")
            bands(o)
            print("      (folds over pinned specimens flatter every estimator: a specimen is pinned sooner when the estimate "
                  "of the day was right; the forward test below does not have that bias)")
        for T in [int(x) for x in a.forward.split(",") if x]:
            forward_test(items, two_items, T, tbw, rr)
    old = np.array([s["fit"] * cn.server_scale(s["fit"]) for s in pin])
    print(f"  for comparison, the two-step factor on the same fits: mean |err| {100 * np.abs(old / t - 1).mean():.2f} %")
    if a.write:
        doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "interp": cn.bank().interp, "blur_max_nm": cn.BLUR_FIT_MAX,
               "note": "practice specimens whose true cone angle was pinned to one 0.1 degree grid value by bracketing "
                       "(scripts/cone_calibrate.py); pairs are [fit, truth] in degrees",
               "pairs": [[round(s["fit"], 4), s["truth"]] for s in pin],
               "detail": [{"pitch": s["pitch"], "fill": round(s["fill"], 4), "blur": round(s["blur"], 3),
                           "gain": round(s["gain"], 4), "rad": round(s["rad"], 5), "visits": s["visits"],
                           "tries": s["tries"], "first": s["first"]} for s in pin]}
        cn.CAL_FILE.write_text(json.dumps(doc, indent=1))
        print(f"wrote {cn.CAL_FILE} ({len(pin)} pairs)")
        if items is not None:
            tm = _conesrv.train(cn.bank(), items + two_items, bw=tbw, rad_ridge=rr)
            tm.meta.update(made=time.strftime("%Y-%m-%d %H:%M"), interp=cn.bank().interp)
            tm.save(_conesrv.DEFAULT_FILE)
            print(f"wrote {_conesrv.DEFAULT_FILE} ({tm.meta['specimens']} specimens)")


if __name__ == "__main__":
    main()
