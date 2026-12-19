"""Interactive results presentation for the pitch video -> demo/interactive.html (one self-contained file).

  python scripts/build_interactive.py [--out demo/interactive.html] [--no-open]

Offline, no API calls, no simulations: reads only files already in the repo (results/final, results/eval,
results/v1.1, references, docs, the cost ledger, cached sims; crops of the meteorite targets and PTCDA from the
data/raw symlink, burned-in label masked by hrafm.io). Every number shown is read from a file; the script prints
which file each number came from and every section lists its sources. Images are embedded as base64, no CDN.
Keys: ←/→ section, ↑/↓ inside a section, 1-9 jump, f full screen.
"""
from __future__ import annotations

import argparse, base64, csv, glob, html, io, json, re, sqlite3, statistics, subprocess, sys
import datetime as dt
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hrafm import evaluate as E  # noqa: E402

FINAL, RUN, V11 = ROOT / "results/final", ROOT / "results/eval/night_A2_test", ROOT / "results/v1.1"
MET_RUN = ROOT / "results/eval/night_B1_meteorite_np"
CASES_CSV = ROOT / "results/eval/night_A2_cases.csv"
MANIFEST = ROOT / "references/benchmark_cases.csv"
TARGETS = ROOT / "references/meteorite_targets.csv"
MET_MD, TARGETS_MD = ROOT / "docs/meteorite_results.md", ROOT / "docs/METEORITE_TARGETS.md"
CHALLENGE_MD = ROOT / "docs/CHALLENGE_1.4.md"
LEDGER, USAGE = ROOT / "results/ledger.db", ROOT / "results/usage.csv"
# Ledger snapshot: the totals reported on 17 Dec (all calls up to this instant; later calls = running jobs)
LEDGER_CUTOFF_UTC = "2026-12-17T13:00:03+00:00"
PTCDA_SIM = V11 / "sims/CLYVDMAATCIVBF_es.npz"   # PTCDA, v1.0 default electrostatics, cached ppafm stack
H2PC_SIM = V11 / "sims/IEQIEDJGQAUEQZ_es.npz"    # H2Pc, same settings
REAL_CASE = "H2Pc-79"
MOLNAME = {"H2Pc": "H2Pc", "TOAT_exp": "TOAT", "TOAT-Cl-2Br": "TOAT-Cl-2Br", "PTCDA": "PTCDA"}
FIGS = {"H2Pc-95": FINAL / "demo/fig_H2Pc-95.png"}   # + the two named in results.md (parsed below)

SOURCES: list[tuple[str, str, str, str]] = []   # (section, label, value, file)
SEC = ""


def src(label: str, value, path: Path | str):
    p = path.relative_to(ROOT) if isinstance(path, Path) else path
    SOURCES.append((SEC, label, str(value), str(p)))
    return value


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def grab(pattern: str, path: Path, group: int = 1) -> str:
    m = re.search(pattern, path.read_text())
    if not m:
        raise SystemExit(f"pattern not found in {rel(path)}: {pattern}")
    return m.group(group)


# ---------------------------------------------------------------- images
def b64_png(img, max_w: int | None = None) -> str:
    from PIL import Image
    im = Image.open(img) if isinstance(img, (str, Path)) else img
    if max_w and im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def arr_png(a: np.ndarray, size: int = 520, flip: bool = True) -> str:
    from PIL import Image
    lo, hi = np.nanpercentile(a, [1, 99])
    g = (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(g[::-1] if flip else g)        # ppafm y axis up
    s = size / max(im.size)
    return b64_png(im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS))


def raw_crop(path: Path, size: int = 420, mask: bool = True) -> str:
    """Expert crop as the pipeline reads it (hrafm.io.load_image, burned-in label masked unless mask=False)."""
    from hrafm.io import load_image
    return arr_png(load_image(path, mask_text=mask), size, flip=False)


# ---------------------------------------------------------------- 1 problem
def problem():
    with np.load(PTCDA_SIM) as z:
        hs = sorted(z.files, key=float)
        frames = [{"h": float(h), "img": arr_png(z[h])} for h in hs]
    src("PTCDA tip heights (Å)", ", ".join(hs), PTCDA_SIM)
    with np.load(H2PC_SIM) as z:
        for f in frames:
            f["h2"] = arr_png(z[str(f["h"])] if str(f["h"]) in z.files else z[min(z.files, key=lambda k: abs(float(k) - f["h"]))], 300)
    src("H2Pc simulation, same heights", "3 frames", H2PC_SIM)
    crop = RUN / "runs" / Path(next(r["image"] for r in csv.DictReader(open(CASES_CSV)) if r["case_id"] == REAL_CASE)).stem / "mol_0" / "crop_log.png"
    src(f"real scan {REAL_CASE}", "crop as given to Claude", crop)
    asks = re.findall(r"^\d\. .*?\*\*(.+?)\*\*", CHALLENGE_MD.read_text(), re.M)[:4]
    src("challenge asks", " | ".join(asks), CHALLENGE_MD)
    return {"frames": frames, "real": b64_png(crop), "real_case": REAL_CASE, "asks": asks}


# ---------------------------------------------------------------- 2 data
def data_section():
    m = list(csv.DictReader(open(MANIFEST)))
    by = Counter((r["ref_kind"], r["split"]) for r in m)
    met = [r for r in m if r["folder"].startswith("Meteorite")]
    none = [r for r in m if r["ref_kind"] == "none"]
    exact = [r for r in m if r["ref_kind"] == "exact"]
    mols = defaultdict(lambda: {"dev": 0, "test": 0})
    for r in exact:
        mols[MOLNAME[r["folder"]]][r["split"]] += 1
    n = {"total": len(m), "exact": len(exact), "expert": sum(r["ref_kind"] == "expert" for r in m),
         "none": len(none), "met": len(met), "met_folders": len({r["folder"] for r in met}),
         "pitch_none": sum(not r["folder"].startswith("Meteorite") for r in none),
         "dev": sum(r["split"] == "dev" for r in m), "test": sum(r["split"] == "test" for r in m),
         "with_current": sum(bool(r["current"]) for r in m)}
    for k, v in n.items():
        src(f"cases: {k}", v, MANIFEST)
    for (kind, sp), v in sorted(by.items()):
        src(f"{kind} / {sp}", v, MANIFEST)
    # one image per exact molecule: test crop as given to the agent (run folder), PTCDA (dev only) from data/raw
    meta = {r["case_id"]: r for r in csv.DictReader(open(CASES_CSV))}
    imgs = {}
    for r in exact:
        mol = MOLNAME[r["folder"]]
        if mol in imgs:
            continue
        crop = RUN / "runs" / Path(r["image"]).stem / "mol_0" / "crop_log.png"
        if r["case_id"] in meta and crop.exists():
            imgs[mol] = {"img": b64_png(crop), "case": r["case_id"], "src": rel(crop)}
    for r in exact:
        mol = MOLNAME[r["folder"]]
        if mol not in imgs and (ROOT / r["image"]).exists():
            imgs[mol] = {"img": raw_crop(ROOT / r["image"], 300), "case": r["case_id"], "src": r["image"]}
    molecules = [{"mol": k, **v, **imgs.get(k, {})} for k, v in sorted(mols.items(), key=lambda kv: -sum(kv[1].values()))]
    for x in molecules:
        src(f"{x['mol']} dev/test", f"{x['dev']}/{x['test']}", MANIFEST)
    test_frac = grab(r"def split_of\(case_id: str, test_frac: float = ([\d.]+)\)", ROOT / "scripts/build_benchmark.py")
    hashfn = grab(r"hashlib\.(\w+)\(case_id", ROOT / "scripts/build_benchmark.py")
    src("split: hash, test fraction", f"{hashfn}, {test_frac}", ROOT / "scripts/build_benchmark.py")
    zen = grab(r"Zenodo (\d+)", TARGETS_MD); doi = grab(r"doi:(10\.\S+?)\)", CHALLENGE_MD)
    box = grab(r'BNL Box "([^"]+)"', CHALLENGE_MD)
    src("Zenodo record", zen, TARGETS_MD); src("paper DOI", doi, CHALLENGE_MD); src("BNL Box folder", box, CHALLENGE_MD)
    run_desc = grab(r"Run `night_A2_test` \(([^)]+)\)", FINAL / "results.md")
    src("test run", run_desc, FINAL / "results.md")
    n_noise = int(grab(r"(\d+) crops in 03 \(7 of them\)", TARGETS_MD))
    src("noise frames found by quality index", n_noise, TARGETS_MD)
    # burned-in label: one meteorite crop before / after masking
    t = next(r for r in csv.DictReader(open(TARGETS)) if r["png"].startswith("Cu111-Ar5x-704"))
    label = {"before": raw_crop(ROOT / t["png_path"], 300, mask=False), "after": raw_crop(ROOT / t["png_path"], 300),
             "file": t["png"]}
    n_lab = 0
    from skimage import io as skio
    from hrafm.io import label_box
    for r in csv.DictReader(open(TARGETS)):
        a = skio.imread(ROOT / r["png_path"])
        n_lab += a.ndim == 3 and label_box(a) is not None
    src("meteorite targets with a burned-in label", f"{n_lab}/15", TARGETS)
    split = [
        {"id": "dev", "title": f"Dev · {by[('exact', 'dev')] + by[('expert', 'dev')]} labelled",
         "lines": [f"exact: {by[('exact', 'dev')]} (" + ", ".join(f"{x['mol']} {x['dev']}" for x in molecules if x['dev']) + ")",
                   f"expert drawings: {by[('expert', 'dev')]}",
                   "Used for all tuning: prompt, generator, calibration (Platt), LJ-only choice"]},
        {"id": "test", "title": f"Test · {by[('exact', 'test')] + by[('expert', 'test')]} labelled",
         "lines": [f"exact: {by[('exact', 'test')]} (" + ", ".join(f"{x['mol']} {x['test']}" for x in molecules if x['test']) + ")",
                   f"expert drawings: {by[('expert', 'test')]}",
                   f"Locked; never used for tuning. Run once: night_A2_test ({run_desc}); code tagged v1.0"]},
        {"id": "unknown", "title": f"Unknown · {n['none']} no answer",
         "lines": [f"{n['met']} meteorite scans in {n['met_folders']} folders + {n['pitch_none']} pitch scans without a drawing",
                   f"hash split assigns them too ({by[('none', 'dev')]} dev / {by[('none', 'test')]} test) but there is nothing to score",
                   "Only the open-set agent applies (section 7)"]},
    ]
    return {"n": n, "molecules": molecules, "split": split, "test_frac": test_frac, "hash": hashfn, "zenodo": zen,
            "doi": doi, "box": box, "n_noise": n_noise, "label": label, "n_lab": n_lab}


# ---------------------------------------------------------------- 3 flow
def flow():
    agent = (ROOT / "src/hrafm/agent.py").read_text()
    guard = (ROOT / "src/hrafm/cost_guard.py").read_text()
    from hrafm.rank import DEFAULT_HEIGHTS
    rounds = int(re.search(r"max_rounds: int = (\d+)", agent).group(1))
    cap_mol = re.search(r'HRAFM_MOLECULE_CAP_USD", "([\d.]+)"', guard).group(1)
    cap_day = re.search(r'HRAFM_DAILY_CAP_USD", "([\d.]+)"', guard).group(1)
    n_err = re.search(r"(\d+) consecutive API errors", guard).group(1)
    tools = re.findall(r'"name": "(\w+)"', agent)
    model = grab(r"Claude (Sonnet \d+(?:\.\d+)?)", FINAL / "results.md")
    heights = "/".join(f"{h:g}" for h in DEFAULT_HEIGHTS)
    src("agent max rounds", rounds, ROOT / "src/hrafm/agent.py")
    src("tool names", ", ".join(tools), ROOT / "src/hrafm/agent.py")
    src("per-molecule cap USD", cap_mol, ROOT / "src/hrafm/cost_guard.py")
    src("default daily cap USD", cap_day, ROOT / "src/hrafm/cost_guard.py")
    src("consecutive API errors before stop", n_err, ROOT / "src/hrafm/cost_guard.py")
    src("model", model, FINAL / "results.md")
    src("simulation tip heights (Å)", heights, ROOT / "src/hrafm/rank.py")
    return [
        {"id": "in", "title": "Inputs", "col": 0,
         "what": "Frequency-shift (df) crop of one molecule (Zahl's LoG-filtered expert crop, burned-in label masked), "
                 "the tunnelling-current (I) map located in the same crop, and the pixel size in Å.",
         "guard": ["Current map is qualitative evidence only: never simulated",
                   "Library hides the scan's own molecule (leave-scan-out)"]},
        {"id": "claude", "title": f"Claude ({model})", "col": 1,
         "what": f"Describes the image, proposes 1–3 core SMILES and side-group options, calls tools, refines. "
                 f"At most {rounds} tool rounds, then a forced final answer.",
         "guard": ["Evidence labels required: identified / probable / unresolved per part",
                   "May abstain instead of inventing detail",
                   "Must propose 2–6 alternatives and report ranking probabilities"]},
        {"id": "gen", "title": tools[0], "col": 2,
         "what": "Candidate generator: enumerates side-group and aza variants of Claude's cores, adds library "
                 "structures of similar size, keeps 8, ranks them by ppafm simulation against the image.",
         "guard": ["Claude's own cores and their best variant always kept",
                   "Non-planar rings dropped", "Chemistry check: RDKit + allowed elements"]},
        {"id": "phys", "title": " / ".join(tools[1:3]), "col": 2,
         "what": f"ppafm simulation of each candidate at {heights} Å tip heights; normalised cross-correlation "
                 "with the experiment over rotation and mirror, matched Å scale.",
         "guard": ["Same physics score for every candidate", "Probabilities from the ranking, not from Claude"]},
        {"id": "guard", "title": "Cost guard", "col": 1,
         "what": "Every API call goes through one budget ledger: free token count first, worst-case cost "
                 "reserved before the call, settled with the real usage after.",
         "guard": [f"Per-molecule cap ${cap_mol}", f"Daily cap (default ${cap_day})",
                   "Dry-run mode: stops before any paid call",
                   f"Stops after {n_err} consecutive API errors"]},
        {"id": "out", "title": "Output", "col": 3,
         "what": "Ranked candidates with probabilities, evidence labels, Claude's stated confidence "
                 "(core / side groups / whole), abstention flag, cost and runtime.",
         "guard": ["Stated confidence is overconfident: calibrated on dev (Platt), reported on test",
                   "Scored against exact references (InChIKey) with Clopper-Pearson 95 % CIs"]},
    ]


# ---------------------------------------------------------------- 4 cases
def cases(cal):
    pc = {r["case_id"]: r for r in csv.DictReader(open(RUN / "per_case.csv"))}
    pr = {json.loads(l)["case_id"]: json.loads(l) for l in open(RUN / "predictions.jsonl") if l.strip()}
    meta = {r["case_id"]: r for r in csv.DictReader(open(CASES_CSV))}
    lj = {r["case_id"]: r for r in csv.DictReader(open(V11 / "closed_set_test_lj.csv"))}
    for name, cid in re.findall(r"`(fig_\w+\.png)`: (\S+),", (FINAL / "results.md").read_text()):
        FIGS[cid] = FINAL / name
    out = []
    for cid, r in pc.items():
        if r["kind"] != "exact":
            continue
        m = meta[cid]
        crop = RUN / "runs" / Path(m["image"]).stem / "mol_0" / "crop_log.png"
        conf = float(r["conf"]) if r["conf"] else None
        out.append({
            "id": cid, "mol": MOLNAME[m["folder"]], "truth": r["ref"], "pred": r["pred"],
            "correct": r["correct"] == "True", "top3": r["top3"] == "True",
            "conf": conf, "platt": round(E.platt_apply([conf], cal["a"], cal["b"])[0], 3) if conf is not None else None,
            "conf_parts": pr[cid].get("confidence"), "core_tanimoto": r["core_tanimoto"],
            "cost": float(r["cost_usd"]), "seconds": pr[cid]["seconds"], "pool": r["pool_size"],
            "phys_v10": lj[cid]["v10_published_correct"] == "True" if cid in lj else None,
            "phys_v11": lj[cid]["lj_correct"] == "True" if cid in lj else None,
            "crop": b64_png(crop) if crop.exists() else None,
            "fig": b64_png(FIGS[cid], 1800) if cid in FIGS else None,
            "fig_src": rel(FIGS[cid]) if cid in FIGS else None,
        })
    order = {"H2Pc": 0, "TOAT": 1, "TOAT-Cl-2Br": 2}
    out.sort(key=lambda c: (order[c["mol"]], int(re.sub(r"\D", "", c["id"].split("-")[-1]))))
    src("test cases (exact)", len(out), RUN / "per_case.csv")
    src("truth, predicted, correct, top-3, stated confidence, cost, core Tanimoto", "per case", RUN / "per_case.csv")
    src("runtime, confidence parts", "per case", RUN / "predictions.jsonl")
    src("Platt-calibrated confidence (a, b)", f"{cal['a']:.3f}, {cal['b']:.3f}", FINAL / "calibration.json")
    src("physics-only v1.0 / v1.1 per case", "per case", V11 / "closed_set_test_lj.csv")
    src("figures", ", ".join(FIGS), FINAL / "results.md")
    src("crops", "crop_log.png per case", RUN / "runs")
    return out


# ---------------------------------------------------------------- 5 results
def frac(s: str) -> tuple[int, int]:
    k, n = re.match(r"(\d+)/(\d+)", s).groups()
    return int(k), int(n)


def results(case_list):
    base = {r["method"]: r for r in csv.DictReader(open(FINAL / "baselines.csv"))}
    res = {r["group"]: r for r in csv.DictReader(open(FINAL / "results.csv"))}
    lj = list(csv.DictReader(open(V11 / "closed_set_test_lj.csv")))
    lo_s, hi_s = re.search(r"shuffle runs: 20 seeds \(overall mean \d+%, range (\d+)%–(\d+)%\)",
                           (FINAL / "results.md").read_text()).groups()
    groups = {"all": "all exact", "H2Pc": "H2Pc", "TOAT": "TOAT", "TOAT-Cl-2Br": "TOAT-Cl-2Br"}
    key = lambda pfx: next(k for k in base if k.startswith(pfx))
    out = {}
    for g, rg in groups.items():
        bars = []
        def kn(label, kind, k, n, file, note=""):
            lo, hi = E.clopper_pearson(k, n)
            bars.append({"label": label, "kind": kind, "k": k, "n": n, "p": k / n, "lo": lo, "hi": hi, "note": note,
                         "src": rel(file)})
            src(f"{label} [{g}]", f"{k}/{n} (CI {lo:.0%}–{hi:.0%})", file)
        kn("Size-only", "open", *frac(base[key("size-only")][rg]), FINAL / "baselines.csv")
        kn("Agent (Claude + generator + physics)", "open", *frac(base[key("agent")][rg]), FINAL / "baselines.csv")
        ch = float(res[rg]["chance_top1_expected"])
        bars.append({"label": "Closed-set chance (expected)", "kind": "chance", "p": ch, "k": None, "n": None,
                     "note": f"expected value, no CI; 20 shuffle runs ranged {lo_s}%–{hi_s}% overall",
                     "src": rel(FINAL / "results.csv")})
        src(f"closed-set chance [{g}]", f"{ch:.1%}", FINAL / "results.csv")
        k10, n10 = frac(base[key("physics-only")][rg])
        rows = lj if g == "all" else [r for r in lj if r["molecule"] == g]
        kn("Physics-only v1.0 (electrostatics)", "closed", k10, n10, FINAL / "baselines.csv")
        kn("Physics-only v1.1 (LJ-only, post-hoc)", "closed", sum(r["lj_correct"] == "True" for r in rows), len(rows),
           V11 / "closed_set_test_lj.csv",
           "LJ-only chosen on dev after the v1.0 test results were known; one evaluation on test, nothing tuned on test")
        out[g] = bars
    src("shuffle range", f"{lo_s}%–{hi_s}%", FINAL / "results.md")
    assert sum(c["correct"] for c in case_list) == out["all"][1]["k"], "per_case.csv and baselines.csv disagree"
    return out


# ---------------------------------------------------------------- 6 confidence
def confidence(case_list):
    cal = json.loads((FINAL / "calibration.json").read_text())
    conf = [c["conf"] for c in case_list]; hit = [c["correct"] for c in case_list]
    after = E.platt_apply(conf, cal["a"], cal["b"])
    e0, rows0 = E.ece(conf, hit); e1, rows1 = E.ece(after, hit)
    for mine, pub in ((e0, cal["test_exact"]["before"]["ece"]), (e1, cal["test_exact"]["after"]["ece"])):
        assert abs(mine - pub) < 2e-3, (mine, pub)
    sig = json.loads((FINAL / "confidence_signal.json").read_text())
    t = cal["test_exact"]
    src("ECE test before → after", f"{t['before']['ece']} → {t['after']['ece']}", FINAL / "calibration.json")
    src("mean confidence test before → after", f"{t['before']['mean_conf']} → {t['after']['mean_conf']}",
        FINAL / "calibration.json")
    src("accuracy test", t["before"]["accuracy"], FINAL / "calibration.json")
    src("Platt fit points / cases", f"{cal['n_fit_points']} / {cal['n_distinct_cases']}", FINAL / "calibration.json")
    src("reliability bins (5 equal-width; per-case conf, Platt a, b)", f"{len(rows0)} / {len(rows1)} non-empty",
        RUN / "per_case.csv")
    src("AUROC agent confidence / physics margin (test)",
        f"{sig['auroc']['agent confidence']['test']} / {sig['auroc']['physics margin (best - second)']['test']}",
        FINAL / "confidence_signal.json")
    return {"before": rows0, "after": rows1, "cal": cal, "auroc": sig["auroc"]}


# ---------------------------------------------------------------- 7 meteorites
def md_table(path: Path) -> list[dict]:
    lines = [l for l in path.read_text().splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, [c.strip().strip("`") for c in l.strip("|").split("|")])) for l in lines[2:]]


def meteorites(data):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    P = [json.loads(l) for l in open(MET_RUN / "predictions.jsonl") if l.strip()]
    T = {Path(r["png"]).stem: r for r in csv.DictReader(open(TARGETS))}
    V = {r["scan"]: r for r in md_table(MET_MD)}
    out = []
    for p in P:
        t = T[p["case_id"]]
        scan = re.search(r"Ar5x-(\d+)-", p["case_id"]).group(1)
        c0 = (p.get("candidates") or [None])[0]
        status = "failed" if not c0 else ("abstained" if p.get("abstain") else "answered")
        mol = Chem.MolFromSmiles(c0["smiles"]) if c0 else None
        v = V.get(scan, {})
        out.append({"id": f"{t['folder']} / {scan}", "scan": scan, "folder": t["folder"], "status": status,
                    "smiles": c0["smiles"] if c0 else None, "formula": CalcMolFormula(mol) if mol else None,
                    "p": c0.get("p") if c0 else None, "conf": (p.get("confidence") or {}).get("whole"),
                    "conf_parts": p.get("confidence"), "abstain_reason": p.get("abstain_reason") or "",
                    "evidence": v.get("evidence"), "verdict": v.get("verdict_muhammed") or None,
                    "fig10": v.get("closest_fig10"), "reason": v.get("reason"),
                    "cost": p["cost_usd"], "seconds": p["seconds"], "score": t["score"], "contrast": t["contrast"],
                    "crop": raw_crop(ROOT / t["png_path"], 420)})
    st = Counter(m["status"] for m in out)
    failed = [m for m in out if m["status"] == "failed"]
    # were the failed ones rerun? look for the same case ids in every other run in results/eval
    reran = []
    for f in glob.glob(str(ROOT / "results/eval/*/predictions.jsonl")):
        if Path(f).parent == MET_RUN:
            continue
        ids = {json.loads(l)["case_id"] for l in open(f) if l.strip()}
        reran += [rel(Path(f)) for m in failed if any(m["scan"] in i and "Ar5x" in i for i in ids)]
    confs = [m["conf"] for m in out if m["conf"] is not None]
    verd = Counter(m["verdict"] for m in out if m["smiles"])
    for k in ("plausible", "implausible", "can't tell"):
        verd.setdefault(k, 0)
    dup = [(s, [m["scan"] for m in out if m["smiles"] == s]) for s, c in Counter(m["smiles"] for m in out if m["smiles"]).items() if c > 1]
    dup = [{"formula": next(m["formula"] for m in out if m["smiles"] == s), "scans": sc,
            "folders": sorted({m["folder"] for m in out if m["smiles"] == s})} for s, sc in dup]
    cost_mean = float(np.mean([m["cost"] for m in out])); secs_mean = float(np.mean([m["seconds"] for m in out]))
    closed = list(csv.DictReader(open(V11 / "closed_set_test_lj.csv")))
    k_closed = sum(r["lj_correct"] == "True" for r in closed)
    n_folders = len({m["folder"] for m in out})
    src("targets", len(out), TARGETS); src("target folders", n_folders, TARGETS)
    src("answered / abstained / failed", f"{st['answered']} / {st['abstained']} / {st['failed']}", MET_RUN / "predictions.jsonl")
    src("failed rerun?", "no" if not reran else ", ".join(reran), "results/eval/*/predictions.jsonl")
    src("median / max confidence (whole)", f"{statistics.median(confs):.2f} / {max(confs):.2f} ({len(confs)} with a value)",
        MET_RUN / "predictions.jsonl")
    src("Muhammed's verdicts (plausible / implausible / can't tell)",
        f"{verd['plausible']} / {verd['implausible']} / {verd[chr(99) + 'an' + chr(39) + 't tell']}", MET_MD)
    src("identical structures", "; ".join(f"{d['formula']} in scans {', '.join(d['scans'])}" for d in dup),
        MET_RUN / "predictions.jsonl")
    src("formula", "RDKit CalcMolFormula of the top SMILES", MET_RUN / "predictions.jsonl")
    src("mean cost / runtime per scan (15, incl. failed)", f"${cost_mean:.4f} / {secs_mean:.0f} s", MET_RUN / "predictions.jsonl")
    src("closed-set physics v1.1 (not applicable here)", f"{k_closed}/{len(closed)}", V11 / "closed_set_test_lj.csv")
    src("quality score, contrast per target", "per target", TARGETS)
    src("crops", "data/raw expert PNGs, label masked (hrafm.io.load_image)", TARGETS)
    return {"targets": out, "status": dict(st), "rerun": reran, "median_conf": statistics.median(confs),
            "max_conf": max(confs), "n_conf": len(confs), "verdicts": dict(verd), "dup": dup, "cost": cost_mean,
            "secs": secs_mean, "k_closed": k_closed, "n_closed": len(closed), "n_folders": n_folders,
            "n_none": data["n"]["none"], "n_met": data["n"]["met"], "met_folders": data["n"]["met_folders"],
            "n_noise": data["n_noise"], "n_with_smiles": sum(1 for m in out if m["smiles"])}


# ---------------------------------------------------------------- 8 cost
def cost(case_list):
    pc = list(csv.DictReader(open(RUN / "per_case.csv")))
    per = float(np.mean([float(r["cost_usd"]) for r in pc]))
    secs = float(np.mean([c["seconds"] for c in case_list]))
    cut = dt.datetime.fromisoformat(LEDGER_CUTOFF_UTC)
    con = sqlite3.connect(f"file:{LEDGER}?mode=ro", uri=True)
    rows = [(dt.datetime.fromisoformat(t), a or 0.0) for t, a in con.execute("select ts, actual from spend")]
    rows = [r for r in rows if r[0] <= cut]
    tin = tout = 0
    for u in csv.DictReader(open(USAGE)):
        t = dt.datetime.strptime(u["time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=ZoneInfo("Europe/Vienna"))
        if t <= cut:
            tin += int(u["input_tokens"]); tout += int(u["output_tokens"])
    led = {"calls": len(rows), "usd": sum(a for _, a in rows), "in": tin, "out": tout,
           "cutoff": cut.astimezone(ZoneInfo("Europe/Vienna")).strftime("%d %b %H:%M")}
    src("cost per molecule USD, mean of 34 test runs", f"{per:.4f} (shown {per:.3f})", RUN / "per_case.csv")
    src("mean runtime per molecule (s, 30 exact)", f"{secs:.0f}", RUN / "predictions.jsonl")
    src("ledger API calls", led["calls"], LEDGER); src("ledger USD", f"{led['usd']:.4f}", LEDGER)
    src("input / output tokens", f"{tin} / {tout}", USAGE)
    return {"per": per, "secs": secs, "ledger": led, "n_runs": len(pc)}


# ---------------------------------------------------------------- 9 next
def md_to_html(text: str) -> str:
    out, table = [], []
    def flush():
        if table:
            rows = [r for r in table if not re.match(r"^\|[\s\-|:]+\|$", r)]
            cells = [[html.escape(c.strip()) for c in r.strip("|").split("|")] for r in rows]
            out.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells[0]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[1:])
                       + "</tbody></table>")
            table.clear()
    for line in text.splitlines():
        if line.startswith("|"):
            table.append(line); continue
        flush()
        if line.startswith("#"):
            lvl = min(len(line) - len(line.lstrip("#")) + 2, 5)
            out.append(f"<h{lvl}>{html.escape(line.lstrip('# '))}</h{lvl}>")
        elif line.strip():
            s = html.escape(line)
            s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s); s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
            out.append(f"<p>{s}</p>")
    flush()
    return "\n".join(out)


def next_steps():
    items = [("Stage B: dev calibration (agent, 13 extra dev cases)", ROOT / "results/eval/dev_calib_v10/summary.md"),
             ("Stage C: v1.1 agent on TOAT test (LJ-only, bridged generator)", ROOT / "results/eval/v11_toat_test/summary.md")]
    items += [(f"DFT electrostatics: {p.stem}", p) for p in sorted(V11.glob("*_dft*.md"))]
    if not any("_dft" in str(p) for _, p in items):
        items.append(("DFT electrostatics (es vs lj vs dft, per-site table)", V11 / "closed_set_dev_dft.md"))
    out = []
    for title, p in items:
        ok = p.exists()
        out.append({"title": title, "src": rel(p), "html": md_to_html(p.read_text()) if ok else None})
        src(title, "present" if ok else "pending", p)
    return out


# ---------------------------------------------------------------- page
CSS = r"""
:root{--navy:#14213D;--bg:#F6F5F1;--accent:#D9622B;--blue:#2A6F97;--muted:#5b6478;--line:#d9d6cc;--card:#fff}
*{box-sizing:border-box}html{font-size:clamp(14px,1.25vw,26px)}
body{margin:0;background:var(--bg);color:var(--navy);font-family:-apple-system,"Helvetica Neue",Arial,sans-serif;
overflow:hidden;height:100vh}
nav{position:fixed;top:0;left:0;right:0;height:3.2rem;display:flex;align-items:center;gap:.15rem;padding:0 1rem;
background:var(--navy);z-index:10}
nav .brand{color:#fff;font-weight:700;margin-right:.6rem;font-size:.85rem;white-space:nowrap}
nav button{background:none;border:0;color:#c9cfdd;font:inherit;font-size:.74rem;padding:.45rem .55rem;border-radius:.4rem;
cursor:pointer;white-space:nowrap}
nav button.on{background:var(--accent);color:#fff}nav button:hover:not(.on){color:#fff}
nav .keys{margin-left:auto;color:#8f98ad;font-size:.58rem;white-space:nowrap}
section{position:absolute;top:3.2rem;left:0;right:0;bottom:0;padding:.9rem 2.4rem .6rem;display:none;
flex-direction:column;overflow:auto}
section.on{display:flex}
section>*{flex-shrink:0}
h1{font-size:1.7rem;margin:0 0 .2rem;letter-spacing:-.01em}h1 .n{color:var(--accent);margin-right:.5rem}
.lede{font-size:.92rem;color:var(--muted);margin:0 0 .6rem;max-width:72rem}
.src{font-size:.55rem;color:var(--muted);margin-top:auto;padding-top:.6rem;line-height:1.45}
.src code{font-size:.55rem;color:var(--navy)}
.card{background:var(--card);border:1px solid var(--line);border-radius:.6rem;padding:.9rem 1.1rem}
.row{display:flex;gap:1.4rem;align-items:flex-start;min-height:0}
button.pill{font:inherit;font-size:.78rem;border:2px solid var(--navy);background:none;color:var(--navy);
border-radius:2rem;padding:.28rem .85rem;cursor:pointer}
button.pill.on{background:var(--navy);color:#fff}
input[type=range]{width:100%;accent-color:var(--accent);height:1.6rem}
code,.smi{font-family:ui-monospace,Menlo,monospace}
.big{font-size:2.8rem;font-weight:700;color:var(--accent);line-height:1}
.mid{font-size:1.7rem;font-weight:700;line-height:1.1}
.lab{color:var(--muted);font-size:.8rem}
.tag{display:inline-block;border-radius:.3rem;padding:.1rem .5rem;font-weight:700;font-size:.85rem}
.tag.ok{background:var(--blue);color:#fff}.tag.bad{background:var(--accent);color:#fff}
.tag.na{background:var(--line);color:var(--navy)}
#ptcda{width:23rem;height:23rem;object-fit:contain;border-radius:.6rem;background:#000}
.hlabel{font-size:2rem;font-weight:700}
.pair{width:10rem;height:10rem;object-fit:contain;background:#000;border-radius:.4rem}
.chips{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:.3rem}.chip{border:2px solid var(--blue);color:var(--blue);border-radius:2rem;padding:.25rem .8rem;font-size:.82rem;font-weight:700}
.takeaway{font-size:1.25rem;font-weight:700;margin:.6rem 0 0;border-left:6px solid var(--accent);padding-left:.8rem}
section a{color:var(--blue);font-weight:700}
/* boxes / diagrams */
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem 2.6rem;position:relative}
.box{border:3px solid var(--navy);border-radius:.7rem;padding:.8rem;background:#fff;cursor:pointer;font-weight:700;
font-size:1rem;text-align:center;position:relative;transition:transform .12s}
.box:hover{transform:translateY(-2px)}.box.on{background:var(--navy);color:#fff}
.box.guard{border-color:var(--accent);border-style:dashed}
.box.arrow::after{content:"→";position:absolute;right:-2rem;top:50%;transform:translateY(-50%);color:var(--accent);font-size:1.6rem}
.info{margin-top:1rem;font-size:.95rem;min-height:9rem}
.info h3{margin:.1rem 0 .4rem;font-size:1.25rem}.info ul{margin:.4rem 0 0;padding-left:1.2rem}.info li{margin:.2rem 0}
/* data */
.counts{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem}.counts .card{padding:.45rem .9rem}.counts .big{font-size:1.9rem}
.mols{display:flex;gap:.8rem}.mols .card{flex:1;text-align:center;padding:.6rem}
.mols img{width:4.6rem;height:4.6rem;object-fit:contain;background:#000;border-radius:.3rem}
.split{display:flex;align-items:center;gap:1.2rem}
.split .box{min-width:11rem;padding:.45rem}
.fixes{display:grid;grid-template-columns:1.25fr 1fr 1fr;gap:.6rem}.fixes .card{padding:.5rem .7rem;font-size:.72rem!important}
.fixes img{width:4.8rem;height:4.1rem;object-fit:contain;background:#000;border-radius:.3rem}
/* explorers */
.ctl{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;margin-bottom:.7rem}
select{font:inherit;font-size:.9rem;padding:.3rem .5rem;border-radius:.4rem;border:2px solid var(--navy);
background:#fff;color:var(--navy);min-width:14rem}
#caseimg{max-width:100%;max-height:13.5rem;border-radius:.4rem;border:1px solid var(--line);background:#fff}
.crop{width:11rem;height:11rem;object-fit:contain;border-radius:.4rem;background:#000}
dl{display:grid;grid-template-columns:auto 1fr;gap:.18rem 1rem;margin:0;font-size:.82rem}
dt{color:var(--muted)}dd{margin:0}.smi{font-size:.72rem;word-break:break-all}
svg text{fill:var(--navy);font-family:inherit}
#tip{position:fixed;pointer-events:none;background:var(--navy);color:#fff;padding:.5rem .7rem;border-radius:.4rem;
font-size:.8rem;max-width:26rem;display:none;z-index:20;line-height:1.35}
/* meteorites */
.pipe{display:flex;align-items:stretch;gap:1.6rem;margin:.2rem 0 .8rem}
.pipe .step{background:#fff;border:2px solid var(--navy);border-radius:.6rem;padding:.3rem .7rem;position:relative;flex:1}
.pipe .step:not(:last-child)::after{content:"→";position:absolute;right:-1.4rem;top:50%;transform:translateY(-50%);color:var(--accent);font-size:1.4rem}
.pipe .step b{font-size:1.2rem;display:block}.pipe .step .lab{font-size:.66rem}
.bars{display:flex;flex-direction:column;gap:.35rem}
.hb{display:flex;align-items:center;gap:.5rem;cursor:pointer;font-size:.85rem}
.hb .lbl{width:7.5rem}.hb .trk{flex:1;background:#ebe8df;border-radius:.3rem;height:1.1rem;position:relative}
.hb .fill{height:100%;border-radius:.3rem}.hb .v{width:2.5rem;font-weight:700}
.hb.on .lbl{font-weight:700;color:var(--accent)}
.note{border-left:4px solid var(--accent);padding:.25rem .7rem;font-size:.74rem;margin:.25rem 0 0;background:#fff}
.next{display:grid;grid-template-columns:repeat(auto-fit,minmax(24rem,1fr));gap:1rem}
.next table{border-collapse:collapse;font-size:.6rem;margin:.4rem 0}
.next td,.next th{border-bottom:1px solid var(--line);padding:.15rem .35rem;text-align:left}
.next p{font-size:.7rem;margin:.3rem 0}.next h3,.next h4,.next h5{margin:.4rem 0 .2rem;font-size:.85rem}
.pending{font-size:1.6rem;font-weight:700;color:var(--muted)}
"""

JS = r"""
const D = JSON.parse(document.getElementById('payload').textContent);
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const pct = x => (100*x).toFixed(0) + '%';
const secs = [...$$('section')].map(s => s.id);
let cur = 0;
function go(i){ cur = (i + secs.length) % secs.length;
  $$('section').forEach((s,j) => s.classList.toggle('on', j===cur));
  $$('nav button').forEach((b,j) => b.classList.toggle('on', j===cur));
  try{ history.replaceState(null, '', '#' + secs[cur]); }catch(e){} }
$$('nav button').forEach((b,j) => b.onclick = () => go(j));
const tip = $('#tip');
function showTip(e, h){ tip.innerHTML = h; tip.style.display='block';
  tip.style.left = Math.min(e.clientX + 16, innerWidth - tip.offsetWidth - 10)+'px';
  tip.style.top = Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 10)+'px'; }
function hideTip(){ tip.style.display='none'; }
function tagb(v, yes='correct', no='wrong'){ return v===null||v===undefined ? '<span class="tag na">n/a</span>' : (v ? `<span class="tag ok">${yes}</span>` : `<span class="tag bad">${no}</span>`); }

// 1 problem
const hs = $('#hslider'), P = D.problem.frames; hs.max = P.length - 1;
function setH(i){ i = Math.max(0, Math.min(P.length-1, i)); hs.value = i;
  $('#ptcda').src = P[i].img; $('#hval').textContent = P[i].h.toFixed(1) + ' Å';
  $('#h2sim').src = P[i].h2; $('#h2h').textContent = P[i].h.toFixed(1) + ' Å';
  $('#hticks').innerHTML = P.map((f,j) => `<span style="font-weight:${j==i?700:400};color:${j==i?'var(--accent)':'inherit'}">${f.h.toFixed(1)} Å</span>`).join(''); }
hs.oninput = () => setH(+hs.value); setH(0);

// 2 data: split diagram
function setSplit(id){ const b = D.data.split.find(x => x.id===id);
  $$('#splitd .box[data-id]').forEach(x => x.classList.toggle('on', x.dataset.id===id));
  $('#splitinfo').innerHTML = `<b>${b.title}</b><ul>${b.lines.map(l=>`<li>${l}</li>`).join('')}</ul>`; }
$$('#splitd .box[data-id]').forEach(x => { x.onclick = () => setSplit(x.dataset.id);
  x.onmousemove = e => { const b = D.data.split.find(s => s.id===x.dataset.id); showTip(e, `<b>${b.title}</b><br>${b.lines.join('<br>')}`); };
  x.onmouseleave = hideTip; });
setSplit('test');

// 3 flow
function setBox(id){ const b = D.flow.find(x => x.id===id);
  $$('#flowgrid .box').forEach(x => x.classList.toggle('on', x.dataset.id===id));
  $('#flowinfo').innerHTML = `<h3>${b.title}</h3><div>${b.what}</div><div style="margin-top:.7rem;font-weight:700;color:var(--accent)">Guardrails</div><ul>${b.guard.map(g=>`<li>${g}</li>`).join('')}</ul>`; }
$$('#flowgrid .box').forEach(x => x.onclick = () => setBox(x.dataset.id)); setBox('claude');

// 4 cases
let shown = D.cases; const sel = $('#casesel');
function applyFilter(f){ $$('#filters button').forEach(b => b.classList.toggle('on', b.dataset.f===f));
  shown = D.cases.filter(c => f==='all' || c.mol===f || (f==='correct' && c.correct) || (f==='wrong' && !c.correct));
  sel.innerHTML = shown.map((c,i) => `<option value="${i}">${c.id}  ${c.correct?'✓':'✗'}</option>`).join('');
  $('#ncases').textContent = `${shown.length} of ${D.cases.length} cases`; setCase(0); }
function setCase(i){ if(!shown.length){ $('#casebody').innerHTML='<p>No cases.</p>'; return; }
  i = (i + shown.length) % shown.length; sel.value = i; const c = shown[i];
  const parts = c.conf_parts ? Object.entries(c.conf_parts).map(([k,v]) => `${k} ${v}`).join(', ') : 'not given';
  $('#casebody').innerHTML = `
   <div class="row">
    <div>${c.crop ? `<img class="crop" src="${c.crop}" alt="experiment crop">` : '<div class="card">no crop</div>'}
      <div class="lab" style="font-size:.65rem;margin-top:.3rem">experiment crop (LoG), as given to Claude</div></div>
    <div class="card" style="flex:1">
     <div style="display:flex;gap:1rem;align-items:center;margin-bottom:.6rem"><span class="mid">${c.id}</span>
      ${tagb(c.correct)} <span class="lab">top-3: ${c.top3?'yes':'no'}</span></div>
     <dl>
      <dt>truth</dt><dd class="smi">${c.truth}</dd>
      <dt>predicted</dt><dd class="smi">${c.pred}</dd>
      <dt>stated confidence</dt><dd><b>${c.conf===null?'–':c.conf.toFixed(2)}</b> (whole) · ${parts}</dd>
      <dt>after Platt (dev fit)</dt><dd><b>${c.platt===null?'–':c.platt.toFixed(2)}</b></dd>
      <dt>core Tanimoto</dt><dd>${c.core_tanimoto}</dd>
      <dt>cost · runtime</dt><dd>$${c.cost.toFixed(4)} · ${(c.seconds/60).toFixed(1)} min · pool ${c.pool}</dd>
      <dt>physics-only, closed set</dt><dd>v1.0 ${tagb(c.phys_v10)} &nbsp; v1.1 ${tagb(c.phys_v11)}</dd>
     </dl></div></div>
   ${c.fig ? `<div style="margin-top:.7rem"><img id="caseimg" src="${c.fig}" alt="experiment | simulation | difference">
      <div class="lab" style="font-size:.6rem">${c.fig_src}</div></div>`
           : `<div class="lab" style="margin-top:.7rem">No simulation / difference figure for this case (figures exist for ${D.cases.filter(x=>x.fig).map(x=>x.id).join(', ')}).</div>`}`; }
sel.onchange = () => setCase(+sel.value);
$$('#filters button').forEach(b => b.onclick = () => applyFilter(b.dataset.f)); applyFilter('all');

// 5 chart
let ver = 'v1.0', grp = 'all';
function chart(){ const bars = D.results[grp].filter(b => !(ver==='v1.0' && b.label.includes('v1.1')) && !(ver==='v1.1' && b.label.includes('v1.0')));
  const W = 1500, H = 660, L = 80, B = 150, T = 70, bw = (W - L - 40) / bars.length, y = p => T + (H - T - B) * (1 - p);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:58vh">`;
  const nOpen = bars.filter(b => b.kind==='open').length, xz = L + nOpen*bw;
  s += `<rect x="${L}" y="4" width="${nOpen*bw-8}" height="${H-B+92}" rx="12" fill="#D9622B" fill-opacity=".07"/><text x="${L+16}" y="38" font-size="26" font-weight="700" fill="#D9622B">open set · usable on unknowns</text>`;
  s += `<rect x="${xz+8}" y="4" width="${W-20-xz-8}" height="${H-B+92}" rx="12" fill="#2A6F97" fill-opacity=".08"/><text x="${xz+24}" y="38" font-size="26" font-weight="700" fill="#2A6F97">closed set · needs the answer list</text>`;
  const nn = bars.find(b => b.n); s += `<text x="${W/2}" y="${H-10}" text-anchor="middle" font-size="24" fill="#5b6478">n = ${nn.n}, locked test${grp==='all'?'':' ('+grp+')'}</text>`;
  for (let t=0; t<=1.0001; t+=0.25) s += `<line x1="${L}" x2="${W-20}" y1="${y(t)}" y2="${y(t)}" stroke="#d9d6cc"/><text x="${L-12}" y="${y(t)+8}" text-anchor="end" font-size="24">${pct(t)}</text>`;
  bars.forEach((b,i) => { const x = L + i*bw + bw*0.18, w = bw*0.64;
    const col = b.kind==='open' ? (b.label.startsWith('Agent') ? 'var(--accent)' : '#9aa3b5') : 'var(--blue)';
    const tipH = b.k===null ? `<b>${b.label}</b><br>${pct(b.p)}<br>${b.note}<br><i>${b.src}</i>`
       : `<b>${b.label}</b><br>${b.k}/${b.n} = ${pct(b.p)}<br>Clopper-Pearson 95%: ${pct(b.lo)}–${pct(b.hi)}${b.note?'<br>'+b.note:''}<br><i>${b.src}</i>`;
    s += `<g class="bar" data-tip="${encodeURIComponent(tipH)}" style="cursor:pointer"><rect x="${x-bw*0.15}" y="${T}" width="${bw*0.94}" height="${H-T-B}" fill="transparent"/>`;
    if (b.kind==='chance') s += `<rect x="${x}" y="${y(b.p)}" width="${w}" height="${y(0)-y(b.p)}" fill="url(#hatch)" stroke="var(--navy)" stroke-width="3" stroke-dasharray="8 6"/>`;
    else s += `<rect x="${x}" y="${y(b.p)}" width="${w}" height="${Math.max(y(0)-y(b.p),2)}" fill="${col}" rx="4"/>`;
    if (b.k!==null){ const cx = x + w/2; s += `<line x1="${cx}" x2="${cx}" y1="${y(b.hi)}" y2="${y(b.lo)}" stroke="var(--navy)" stroke-width="4"/><line x1="${cx-14}" x2="${cx+14}" y1="${y(b.hi)}" y2="${y(b.hi)}" stroke="var(--navy)" stroke-width="4"/><line x1="${cx-14}" x2="${cx+14}" y1="${y(b.lo)}" y2="${y(b.lo)}" stroke="var(--navy)" stroke-width="4"/>`; }
    s += `<text x="${x+w/2}" y="${y(b.k===null?b.p:b.hi)-14}" text-anchor="middle" font-size="34" font-weight="700">${b.k===null ? pct(b.p) : b.k+'/'+b.n}</text>`;
    const lines = []; let ln = ''; b.label.split(' ').forEach(wd => { if ((ln+' '+wd).length > 20){ lines.push(ln); ln = wd; } else ln = (ln?ln+' ':'')+wd; }); lines.push(ln);
    lines.forEach((t,j) => s += `<text x="${x+w/2}" y="${H-B+34+j*28}" text-anchor="middle" font-size="23">${t}</text>`);
    s += `</g>`; });
  s += `<defs><pattern id="hatch" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="14" stroke="#9aa3b5" stroke-width="5"/></pattern></defs></svg>`;
  $('#chart').innerHTML = s;
  $$('#chart .bar').forEach(g => { g.onmousemove = e => showTip(e, decodeURIComponent(g.dataset.tip)); g.onmouseleave = hideTip; });
  $$('#vtoggle button').forEach(b => b.classList.toggle('on', b.dataset.v===ver));
  $$('#gtoggle button').forEach(b => b.classList.toggle('on', b.dataset.g===grp)); }
$$('#vtoggle button').forEach(b => b.onclick = () => { ver = b.dataset.v; chart(); });
$$('#gtoggle button').forEach(b => b.onclick = () => { grp = b.dataset.g; chart(); }); chart();

// 6 reliability
(function(){ const W = 760, H = 620, L = 90, B = 80, T = 20, R = 20, x = p => L + (W-L-R)*p, y = p => T + (H-T-B)*(1-p);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:60vh">`;
  for (let t=0; t<=1.0001; t+=0.25) s += `<line x1="${x(0)}" x2="${x(1)}" y1="${y(t)}" y2="${y(t)}" stroke="#e4e1d8"/><text x="${L-10}" y="${y(t)+8}" text-anchor="end" font-size="22">${pct(t)}</text><text x="${x(t)}" y="${H-B+32}" text-anchor="middle" font-size="22">${pct(t)}</text>`;
  s += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="var(--navy)" stroke-dasharray="6 6" stroke-width="2"/>`;
  s += `<text x="${x(0.5)}" y="${H-12}" text-anchor="middle" font-size="24">stated confidence</text><text transform="translate(24 ${y(0.5)}) rotate(-90)" text-anchor="middle" font-size="24">fraction correct</text>`;
  [['before','var(--accent)','stated (Claude)'],['after','var(--blue)','after Platt scaling (fit on dev)']].forEach(([k,col,name]) => { const pts = D.conf[k];
    s += `<polyline fill="none" stroke="${col}" stroke-width="3" points="${pts.map(p=>x(p.mean_conf)+','+y(p.accuracy)).join(' ')}"/>`;
    pts.forEach(p => s += `<circle class="pt" cx="${x(p.mean_conf)}" cy="${y(p.accuracy)}" r="${8 + 3*Math.sqrt(p.n)}" fill="${col}" fill-opacity=".85" stroke="#fff" stroke-width="2" data-tip="${encodeURIComponent(`<b>${name}</b><br>bin ${p.bin}: ${p.n} cases<br>mean confidence ${pct(p.mean_conf)}<br>correct ${Math.round(p.accuracy*p.n)}/${p.n} = ${pct(p.accuracy)}`)}"/>`); });
  $('#rel').innerHTML = s + '</svg>';
  $$('#rel .pt').forEach(c => { c.onmousemove = e => showTip(e, decodeURIComponent(c.dataset.tip)); c.onmouseleave = hideTip; }); })();

// 7 meteorites
const M = D.met; let mshown = M.targets; const msel = $('#metsel');
const SCOL = {answered:'var(--blue)', abstained:'#9aa3b5', failed:'var(--accent)', plausible:'var(--blue)', implausible:'var(--accent)', "can't tell":'#9aa3b5'};
function hbars(el, counts, total, key){ $(el).innerHTML = Object.entries(counts).map(([k,v]) =>
  `<div class="hb" data-k="${key}" data-v="${k}"><span class="lbl">${k}</span><span class="trk"><span class="fill" style="display:block;width:${100*v/total}%;background:${SCOL[k]||'var(--navy)'}"></span></span><span class="v">${v}</span></div>`).join(''); }
hbars('#metstatus', M.status_order, M.targets.length, 'status');
hbars('#metverd', M.verdict_order, M.n_with_smiles, 'verdict');
let mf = null;
function metFilter(k, v){ mf = (k===null || (mf && mf[0]===k && mf[1]===v)) ? null : [k, v];
  $$('.hb').forEach(b => b.classList.toggle('on', !!mf && b.dataset.k===mf[0] && b.dataset.v===mf[1]));
  mshown = mf ? M.targets.filter(t => t[mf[0]]===mf[1]) : M.targets;
  msel.innerHTML = mshown.map((t,i) => `<option value="${i}">${t.id} · ${t.status}</option>`).join('');
  $('#nmet').textContent = mf ? `${mshown.length} of ${M.targets.length} (filter: ${mf[1]}; click again to clear)` : `${M.targets.length} targets`;
  setMet(0); }
$$('.hb').forEach(b => b.onclick = () => metFilter(b.dataset.k, b.dataset.v));
function setMet(i){ if(!mshown.length){ $('#metbody').innerHTML = ''; return; }
  i = (i + mshown.length) % mshown.length; msel.value = i; const t = mshown[i];
  const st = t.status==='answered' ? '<span class="tag ok">answered</span>' : t.status==='abstained' ? '<span class="tag na">abstained</span>' : '<span class="tag bad">failed</span>';
  const parts = t.conf_parts ? Object.entries(t.conf_parts).map(([k,v]) => `${k} ${v}`).join(', ') : 'not given';
  $('#metbody').innerHTML = `<div class="row"><img class="crop" src="${t.crop}" alt="meteorite crop">
   <div class="card" style="flex:1"><div style="display:flex;gap:.8rem;align-items:center;margin-bottom:.5rem"><span class="mid">${t.id}</span>${st}
     ${t.verdict ? `<span class="lab">verdict: <b>${t.verdict}</b></span>` : ''}</div>
   <dl><dt>proposed</dt><dd class="smi">${t.smiles || '– (no structured output)'}</dd>
    <dt>formula</dt><dd><b>${t.formula || '–'}</b> ${t.p!==null && t.p!==undefined ? '· physics p(top) '+t.p.toFixed(2) : ''}</dd>
    <dt>confidence</dt><dd><b>${t.conf===null||t.conf===undefined ? '–' : t.conf.toFixed(2)}</b> (whole) · ${parts}</dd>
    <dt>abstain reason</dt><dd>${t.abstain_reason || '–'}</dd>
    <dt>evidence</dt><dd>${t.evidence || '–'}</dd>
    <dt>vs Fig. 10</dt><dd>${t.fig10 && t.fig10!=='-' ? 'closest panel '+t.fig10+': ' : ''}${t.reason || '–'}</dd>
    <dt>cost · runtime</dt><dd>$${t.cost.toFixed(4)} · ${(t.seconds/60).toFixed(1)} min</dd>
    <dt>image quality</dt><dd>score ${t.score} · contrast ${t.contrast}</dd></dl></div></div>`; }
msel.onchange = () => setMet(+msel.value); metFilter(null, null);

// 8 cost
const cs = $('#nmol');
function setCost(){ const n = +cs.value; $('#nval').textContent = n;
  $('#cval').textContent = '$' + (n*D.cost.per).toFixed(2); $('#tval').textContent = (n*D.cost.secs/3600).toFixed(1) + ' h'; }
cs.oninput = setCost; setCost();

// keys
addEventListener('keydown', e => {
  if (e.target.tagName==='SELECT' && (e.key==='ArrowUp'||e.key==='ArrowDown')) e.preventDefault();
  const id = secs[cur];
  if (e.key==='ArrowRight' || e.key==='PageDown' || e.key===' ') { e.preventDefault(); go(cur+1); }
  else if (e.key==='ArrowLeft' || e.key==='PageUp') { e.preventDefault(); go(cur-1); }
  else if (e.key==='ArrowUp' || e.key==='ArrowDown') { const d = e.key==='ArrowUp' ? -1 : 1; e.preventDefault();
    if (id==='problem') setH(+hs.value + d);
    else if (id==='data') { const ids = D.data.split.map(s=>s.id), i = ids.indexOf($('#splitd .box.on').dataset.id); setSplit(ids[(i+d+ids.length)%ids.length]); }
    else if (id==='flow') { const ids = D.flow.map(b=>b.id), i = ids.indexOf($('#flowgrid .box.on').dataset.id); setBox(ids[(i+d+ids.length)%ids.length]); }
    else if (id==='cases') setCase(+sel.value + d);
    else if (id==='results') { ver = ver==='v1.0' ? 'v1.1' : 'v1.0'; chart(); }
    else if (id==='meteorites') setMet(+msel.value + d);
    else if (id==='cost') { cs.value = Math.max(1, Math.min(300, +cs.value - d*10)); setCost(); } }
  else if (/^[1-9]$/.test(e.key) && +e.key <= secs.length) go(+e.key - 1);
  else if (e.key==='f') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(()=>{}); }
});
const h0 = secs.indexOf((location.hash||'').slice(1)); go(h0 >= 0 ? h0 : 0);
"""


def sources_html(sec: str, note: str = "") -> str:
    by = defaultdict(list)
    for s, label, _, p in SOURCES:
        if s == sec:
            lab = re.sub(r" \[[^\]]+\]$", "", label)
            if lab not in by[p]:
                by[p].append(lab)
    items = "; ".join(f"<code>{html.escape(p)}</code> ({html.escape(', '.join(l))})" for p, l in by.items())
    return f'<div class="src"><b>Sources:</b> {items}{(" · " + note) if note else ""}</div>'


def page(d) -> str:
    esc = html.escape
    c, led, conf, da, mt = d["cost"], d["cost"]["ledger"], d["conf"], d["data"], d["met"]
    t = conf["cal"]["test_exact"]
    n = da["n"]
    flow_boxes = "".join(
        f'<div class="box{" guard" if b["id"] == "guard" else ""}{" arrow" if b["id"] in ("in", "claude", "gen") else ""}" '
        f'data-id="{b["id"]}" style="grid-column:{b["col"] + 1};grid-row:{2 if b["id"] in ("guard", "phys") else 1}">'
        f'{esc(b["title"])}</div>' for b in d["flow"])
    nexts = "".join(
        f'<div class="card"><div style="font-weight:700;font-size:1rem">{esc(x["title"])}</div>'
        + (x["html"] if x["html"] else '<div class="pending">pending</div>')
        + f'<div class="src">{esc(x["src"])}</div></div>' for x in d["next"])
    mol_cards = "".join(
        f'<div class="card">{f"""<img src="{m["img"]}" alt="{esc(m["mol"])}">""" if m.get("img") else ""}'
        f'<div style="font-weight:700;margin-top:.3rem">{esc(m["mol"])}</div>'
        f'<div class="lab">dev {m["dev"]} · test {m["test"]}</div>'
        f'<div class="lab" style="font-size:.55rem">{esc(m.get("case", ""))}</div></div>' for m in da["molecules"])
    names = ["Problem", "Data", "Agent flow", "Cases", "Results", "Confidence", "Meteorites", "Cost", "Next"]
    nav = "".join(f"<button>{i + 1} {nm}</button>" for i, nm in enumerate(names))
    dup = mt["dup"][0] if mt["dup"] else None
    verd_order = {k: mt["verdicts"][k] for k in ("plausible", "implausible", "can't tell")}
    status_order = {k: mt["status"].get(k, 0) for k in ("answered", "abstained", "failed")}
    rerun_txt = "not rerun (no other run in results/eval contains them)" if not mt["rerun"] else "rerun in " + ", ".join(mt["rerun"])
    ra = {b["label"]: b for b in d["results"]["all"]}
    ag = next(b for k, b in ra.items() if k.startswith("Agent")); ph = next(b for k, b in ra.items() if "v1.1" in k)
    card = lambda lab, big, sub, col: (f'<div class="card"><div class="lab">{lab}</div><div class="big" style="color:{col}">{big}</div>'
                                       f'<div class="lab">{sub}</div></div>')
    res_cards = (card("agent, open set", f"{ag['k']}/{ag['n']}", f"95% CI {ag['lo']:.0%}–{ag['hi']:.0%}", "var(--accent)")
                 + card("physics-only v1.1, closed set", f"{ph['k']}/{ph['n']}", f"95% CI {ph['lo']:.0%}–{ph['hi']:.0%}", "var(--blue)")
                 + card("cost per molecule", f"${c['per']:.3f}", f"mean of {c['n_runs']} test runs", "var(--navy)"))
    data = json.dumps({"problem": d["problem"], "flow": d["flow"], "cases": d["cases"], "results": d["results"],
                       "cost": {"per": c["per"], "secs": c["secs"]},
                       "conf": {"before": conf["before"], "after": conf["after"]},
                       "data": {"split": da["split"]},
                       "met": {"targets": mt["targets"], "status_order": status_order, "verdict_order": verd_order,
                               "n_with_smiles": mt["n_with_smiles"]}}).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HR-AFM Structure Agent</title>
<style>{CSS}</style></head><body>
<nav><span class="brand">HR-AFM structure agent · Challenge 1.4</span>{nav}<span class="keys">← → · ↑ ↓ · 1–9 · f</span></nav>

<section id="problem"><h1><span class="n">1</span>The same molecule looks different at every tip height</h1>
<p class="lede">Simulated HR-AFM frequency shift of PTCDA with a CO tip at the three tip heights our pipeline compares. An expert must read
atoms and bonds from one such image, including side groups that stick slightly out of the plane.</p>
<div class="row" style="align-items:flex-start;gap:2.4rem">
 <img id="ptcda" alt="PTCDA simulated at the selected tip height">
 <div style="flex:1"><div class="lab">tip height above the molecule</div>
  <div class="hlabel" id="hval"></div>
  <input id="hslider" type="range" min="0" step="1" value="0" style="margin:.5rem 0 .2rem">
  <div id="hticks" style="display:flex;justify-content:space-between;font-size:.85rem"></div>
  <div style="display:flex;gap:1.4rem;margin-top:1rem;align-items:flex-start">
   <div><img class="pair" src="{d['problem']['real']}" alt="real H2Pc scan"><div class="lab">real scan · {esc(d['problem']['real_case'])} (test)</div></div>
   <div><img class="pair" id="h2sim" alt="simulated H2Pc"><div class="lab">simulated H2Pc · <span id="h2h"></span></div></div>
   <div style="flex:1;font-size:.85rem;padding-top:.3rem">The real image is noisier, filtered and tip-dependent: matching it to a simulation is the core of our method.</div></div>
  <div class="lab" style="margin-top:1rem">the challenge asks for</div>
  <div class="chips">{''.join(f'<span class="chip">{esc(x)}</span>' for x in d['problem']['asks'])}</div>
  <p style="font-size:.9rem;margin:.9rem 0 0">Evaluated on <a href="#cases" onclick="go(secs.indexOf('cases'));return false">{len(d['cases'])} locked test cases</a>
   with exact answers, then used on <a href="#meteorites" onclick="go(secs.indexOf('meteorites'));return false">{len(mt['targets'])} meteorite targets</a>
   chosen from {mt['n_met']} meteorite scans with no answer (<a href="#data" onclick="go(secs.indexOf('data'));return false">data</a>).</p></div></div>
{sources_html('problem', 'ppafm, v1.0 default electrostatics; contrast stretched per image')}</section>

<section id="data"><h1><span class="n">2</span>Data we used</h1>
<p class="lede">CO-tip HR-AFM frequency-shift (Δf) and tunnelling-current maps from Percy Zahl (BNL): raw GXSM scans and his expert crops
(BNL Box "{esc(da['box'])}"), repeated at several tip heights, plus the meteorite data of Frye-Jones et al. 2026
(doi:{esc(da['doi'])}, supplemental data Zenodo {esc(da['zenodo'])}).</p>
<div class="counts">
 <div class="card"><div class="lab">cases in the manifest</div><div class="big" style="color:var(--navy)">{n['total']}</div>
  <div class="lab">{n['with_current']} with a current map</div></div>
 <div class="card"><div class="lab">exact reference structures</div><div class="big">{n['exact']}</div><div class="lab">scored by InChIKey</div></div>
 <div class="card"><div class="lab">expert drawings</div><div class="big" style="color:var(--blue)">{n['expert']}</div>
  <div class="lab">carbon cores only; scored separately; "not ground truth" (Zahl)</div></div>
 <div class="card"><div class="lab">no answer</div><div class="big" style="color:#9aa3b5">{n['none']}</div>
  <div class="lab">{n['met']} meteorite + {n['pitch_none']} pitch scans</div></div></div>
<div class="row" style="margin-top:.8rem;gap:1rem">
 <div style="flex:1.15"><div class="lab" style="margin-bottom:.3rem">molecules with exact answers (crop · cases per split)</div><div class="mols">{mol_cards}</div>
 <div class="lab" style="margin:.6rem 0 .3rem">data problems we fixed</div>
<div class="fixes">
 <div class="card"><div style="display:flex;gap:.4rem"><div><img src="{da['label']['before']}" alt="label burned in"><div class="lab" style="font-size:.55rem">as delivered</div></div>
  <div><img src="{da['label']['after']}" alt="label masked"><div class="lab" style="font-size:.55rem">masked</div></div></div>
  <div style="margin-top:.2rem"><b>Burned-in labels.</b> Coloured text in the expert crops ({da['n_lab']} of 15 meteorite targets) is found and filled before analysis.</div></div>
 <div class="card" style="font-size:.78rem"><b>Scan-window detection.</b> Exported frames contain padding around the real scan; the pipeline finds the real scan window before segmenting molecules.</div>
 <div class="card" style="font-size:.78rem"><b>{da['n_noise']} noise frames.</b> Crops that the quality index scores 0.84–1.0 but with contrast below 3 are flat noise, not molecules; removed before choosing targets. Leave-scan-out: the candidate library never contains the scan's own molecule.</div></div></div>
 <div style="flex:1"><div class="lab" style="margin-bottom:.3rem">split: {esc(da['hash'].upper())} hash of the case id ({float(da['test_frac']):.0%} test); click or hover</div>
  <div class="split" id="splitd"><div class="box" style="cursor:default;min-width:6rem">All<br>{n['total']}</div><span style="color:var(--accent);font-size:1.5rem">→</span>
   <div style="display:flex;flex-direction:column;gap:.4rem;flex:1">{''.join(f'<div class="box" data-id="{s["id"]}">{esc(s["title"])}</div>' for s in da['split'])}</div></div>
  <div id="splitinfo" class="card" style="margin-top:.5rem;font-size:.78rem"></div></div></div>
{sources_html('data', 'fixes: <code>src/hrafm/io.py</code> (label_box, mask_label), <code>src/hrafm/analysis.py</code> (scan_window), <code>src/hrafm/agent.py</code> (_exclude_label)')}</section>

<section id="flow"><h1><span class="n">3</span>Agent flow</h1>
<p class="lede">Click a box (or ↑ ↓) to see what it does and which guardrails apply.</p>
<div class="grid4" id="flowgrid">{flow_boxes}</div><div id="flowinfo" class="card info"></div>
{sources_html('flow')}</section>

<section id="cases"><h1><span class="n">4</span>Case explorer: the {len(d['cases'])} locked test cases</h1>
<div class="ctl"><select id="casesel"></select><span id="filters">
 {''.join(f'<button class="pill" data-f="{f}">{lab}</button> ' for f, lab in [('all','all'),('H2Pc','H2Pc'),('TOAT','TOAT'),('TOAT-Cl-2Br','TOAT-Cl-2Br'),('correct','correct'),('wrong','wrong')])}</span>
 <span id="ncases" class="lab"></span></div>
<div id="casebody"></div>
{sources_html('cases', 'test split, never used for tuning')}</section>

<section id="results"><h1><span class="n">5</span>Results vs baselines (top-1, exact structure)</h1>
<div class="ctl"><span id="vtoggle"><button class="pill" data-v="v1.0">v1.0</button> <button class="pill" data-v="v1.1">v1.1</button></span>
 &nbsp;&nbsp;<span id="gtoggle">{''.join(f'<button class="pill" data-g="{g}">{g}</button> ' for g in d['results'])}</span>
 <span class="lab">hover a bar for the 95% interval</span></div>
<div class="row" style="gap:1.4rem;align-items:center"><div id="chart" style="flex:2.5"></div>
 <div style="flex:1;display:flex;flex-direction:column;gap:.7rem">{res_cards}</div></div>
<p class="takeaway">Physics picks the truth when it is offered; generating the skeleton is the open problem.</p>
{sources_html('results', 'Clopper-Pearson 95% computed from k/n')}</section>

<section id="confidence"><h1><span class="n">6</span>Honest confidence</h1>
<div class="row"><div style="flex:1.2" id="rel"></div>
<div style="flex:1"><div class="card"><div class="lab">expected calibration error (ECE), test, {t['before']['n']} cases</div>
<div><span class="big">{t['before']['ece']:.2f}</span> <span style="font-size:1.6rem">→</span> <span class="big" style="color:var(--blue)">{t['after']['ece']:.2f}</span></div>
<p style="font-size:.9rem">Claude is overconfident: mean stated confidence {t['before']['mean_conf']:.2f}, but accuracy {t['before']['accuracy']:.2f}.
Platt scaling, fitted on dev only ({conf['cal']['n_fit_points']} points from {conf['cal']['n_distinct_cases']} cases, not independent), lowers the mean
confidence to {t['after']['mean_conf']:.2f} and the ECE from {t['before']['ece']:.2f} to {t['after']['ece']:.2f}.</p>
<p style="font-size:.9rem">Separating right from wrong is still weak: AUROC of agent confidence {conf['auroc']['agent confidence']['test']} on test
(physics margin {conf['auroc']['physics margin (best - second)']['test']}); 0.5 = random.</p>
<p class="lab">Points: 5 equal-width bins, size ∝ number of cases. Hover for counts.</p></div></div></div>
{sources_html('confidence', 'ECE recomputed from the bins and checked against calibration.json')}</section>

<section id="meteorites"><h1><span class="n">7</span>Unknown molecules: the meteorites</h1>
<p class="lede">Real unknown samples come without an answer list, so the closed-set physics result ({mt['k_closed']}/{mt['n_closed']}) does not apply:
only the open-set agent can be used. Every structure below is a <b>hypothesis, not an identification</b>.</p>
<div class="pipe">
 <div class="step"><span class="lab">no answer</span><b>{mt['n_none']}</b><span class="lab">cases; {mt['n_met']} meteorite scans in {mt['met_folders']} folders</span></div>
 <div class="step"><span class="lab">quality index + noise removal</span><b>−{mt['n_noise']}</b><span class="lab">noise frames; best noise-free crops per folder</span></div>
 <div class="step"><span class="lab">best targets</span><b>{len(mt['targets'])}</b><span class="lab">{mt['n_folders']} folders × 3</span></div>
 <div class="step"><span class="lab">agent with abstention</span><b>{status_order['answered']} / {status_order['abstained']} / {status_order['failed']}</b><span class="lab">answered / abstained / failed</span></div></div>
<div class="row" style="gap:1.2rem">
 <div style="flex:.9;display:flex;flex-direction:column;gap:.6rem">
  <div class="card"><div class="lab" style="margin-bottom:.3rem">outcome of {len(mt['targets'])} targets (click to filter)</div><div class="bars" id="metstatus"></div>
   <div class="lab" style="font-size:.65rem;margin-top:.3rem">The {status_order['failed']} failed (Meteorite-02b, no structured output) were {rerun_txt}.</div>
   <div style="display:flex;gap:.8rem;align-items:center;margin-top:.4rem"><span class="mid" style="color:var(--blue)">{mt['median_conf']:.2f}</span>
   <span class="lab" style="font-size:.72rem">median whole-structure confidence ({mt['n_conf']} of {mt['n_with_smiles']} have a value; max {mt['max_conf']:.2f}): the agent is cautious on unknowns</span></div></div>
  <div class="card"><div class="lab" style="margin-bottom:.3rem">Muhammed's verdicts vs Fig. 10 of the paper ({mt['n_with_smiles']} with a structure)</div><div class="bars" id="metverd"></div></div>
</div>
 <div style="flex:1.6"><div class="ctl"><select id="metsel"></select><span id="nmet" class="lab"></span></div><div id="metbody"></div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:.6rem">{f'<div class="note"><b>Generator bias:</b> scans {", ".join(dup["scans"])} ({" and ".join(dup["folders"])}) returned the identical {esc(dup["formula"])} structure: a generator prior, not image evidence.</div>' if dup else ''}
  <div class="note"><b>Projected cost:</b> screening all {mt['n_none']} unanswered cases ≈ <b>${mt['n_none'] * mt['cost']:.2f}</b>, {mt['n_none'] * mt['secs'] / 3600:.0f} h one at a time
   ({mt['n_met']} meteorite scans only: ${mt['n_met'] * mt['cost']:.2f}); ${mt['cost']:.3f} and {mt['secs'] / 60:.1f} min per scan, mean of these {len(mt['targets'])} incl. the failed ones.</div></div>
</div></div>
{sources_html('meteorites')}</section>

<section id="cost"><h1><span class="n">8</span>Cost calculator</h1>
<div class="row" style="gap:3rem"><div class="card" style="flex:1.2">
<div class="lab">number of molecules</div><div class="big" id="nval" style="color:var(--navy)"></div>
<input id="nmol" type="range" min="1" max="300" value="100" style="margin:1rem 0">
<div style="display:flex;gap:3rem"><div><div class="lab">API cost</div><div class="big" id="cval"></div></div>
<div><div class="lab">runtime, one at a time</div><div class="big" id="tval" style="color:var(--blue)"></div></div></div>
<p style="font-size:.85rem">${c['per']:.3f} per molecule = mean of {c['n_runs']} test runs · {c['secs'] / 60:.1f} min per molecule (mean, 30 exact cases), mostly local ppafm.</p></div>
<div class="card" style="flex:1"><div style="font-weight:700;font-size:1.1rem;margin-bottom:.6rem">Whole project so far (ledger, to {led['cutoff']} Vienna)</div>
<dl style="font-size:1.1rem"><dt>API calls</dt><dd><b>{led['calls']}</b></dd><dt>input tokens</dt><dd><b>{led['in']:,}</b></dd>
<dt>output tokens</dt><dd><b>{led['out']:,}</b></dd><dt>total</dt><dd><b>USD {led['usd']:.2f}</b></dd></dl>
<p class="lab">Every call goes through the budget guard (worst case reserved before the call). Cache tokens were not logged.</p></div></div>
{sources_html('cost', f'ledger snapshot at {esc(LEDGER_CUTOFF_UTC)}')}</section>

<section id="next"><h1><span class="n">9</span>What's next (v1.1)</h1>
<p class="lede">Running now: dev calibration on more cases, the v1.1 agent on TOAT test, DFT electrostatics on dev. Shown here when their summaries exist at build time.</p>
<div class="next">{nexts}</div>
{sources_html('next')}</section>

<div id="tip"></div>
<script type="application/json" id="payload">{data}</script>
<script>{JS}</script></body></html>"""


def main():
    global SEC
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo/interactive.html"))
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    cal = json.loads((FINAL / "calibration.json").read_text())
    d = {}
    SEC = "problem"; d["problem"] = problem()
    SEC = "data"; d["data"] = data_section()
    SEC = "flow"; d["flow"] = flow()
    SEC = "cases"; d["cases"] = cases(cal)
    SEC = "results"; d["results"] = results(d["cases"])
    SEC = "confidence"; d["conf"] = confidence(d["cases"])
    SEC = "meteorites"; d["met"] = meteorites(d["data"])
    SEC = "cost"; d["cost"] = cost(d["cases"])
    SEC = "next"; d["next"] = next_steps()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(d), encoding="utf-8")
    w = max(len(l) for _, l, _, _ in SOURCES)
    print("Sources (section | number -> file):")
    for s, l, v, p in SOURCES:
        print(f"  {s:<10} {l:<{w}}  {v[:60]:<60}  {p}")
    print(f"-> {out} ({out.stat().st_size / 1e6:.2f} MB)")
    if not a.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(out)], check=False)


if __name__ == "__main__":
    main()
