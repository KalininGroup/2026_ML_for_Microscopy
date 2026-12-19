"""Evaluation harness: run a predictor on benchmark cases and score it.

Predictors
  agent    the Claude agent (vision -> candidates -> ppafm simulation -> ranking), behind the cost guard
  shuffle  chance baseline: each case gets another case's reference structure
  file     score an existing predictions.jsonl ({"case_id":..., "candidates":[{"smiles":..,"p":..}]})

  python scripts/run_eval.py --predictor shuffle
  python scripts/run_eval.py --predictor agent --split dev --kinds exact --max-cases 4 --dry-run
  python scripts/run_eval.py --predictor agent --split test --kinds exact,expert --max-cases 20
Re-running the same --name resumes: cases already in predictions.jsonl are not paid for twice.
"""
import argparse, csv, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass
from hrafm import evaluate as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cases", default="references/benchmark_cases.csv")
ap.add_argument("--cases-csv", default="", help="unlabelled targets (png_path, nc_path, dx_A_per_px), e.g. "
                "references/meteorite_targets.csv: predictions only, no scoring; --split/--kinds/--quality ignored")
ap.add_argument("--predictor", choices=["agent", "shuffle", "file"], default="shuffle")
ap.add_argument("--pred-file")
ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
ap.add_argument("--kinds", default="exact,expert")
ap.add_argument("--max-cases", type=int, default=0)
ap.add_argument("--per-folder", type=int, default=0, help="take at most K cases per sample folder (spread over molecules)")
ap.add_argument("--input", choices=["png", "nc"], default="png",
                help="png = Zahl's LoG-filtered molecule crops (default), nc = raw scans")
ap.add_argument("--quality", default="", help="afm-scores.json from Zahl's index: keep only scans whose verdict is 'good'")
ap.add_argument("--mols", type=int, default=1, help="molecules analysed per scan (largest first)")
ap.add_argument("--hard", action="store_true")
ap.add_argument("--generator", action="store_true", help="v22: Claude proposes cores, generator expands, physics ranks")
ap.add_argument("--no-current", action="store_true",
                help="do not locate/send the tunnelling-current map (default: current map on when available)")
ap.add_argument("--allow-nonplanar", action="store_true",
                help="generator: keep candidates with sp3 carbon in rings (saturated rings, e.g. meteorite targets); "
                "default: planarity filter on")
ap.add_argument("--bridged", action="store_true", help="generator: add heteroatom-bridged core variants (v1.1)")
ap.add_argument("--lj-only", action="store_true", help="simulation without electrostatics (default: v1.0 point charges)")
ap.add_argument("--tip-charge", type=float, default=None, help="CO tip charge in e (default -0.05, v1.0)")
ap.add_argument("--tip-multipole", default=None, help="ppafm tip multipole: s (default, v1.0), pz, dz2")
ap.add_argument("--keep-grids", action="store_true",
                help="keep ppafm *.xsf/*.npy grids (GBs per candidate); default: delete after each simulation")
ap.add_argument("--dry-run", action="store_true", help="agent: count tokens and show cost, no paid calls")
ap.add_argument("--name", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

kinds = set(a.kinds.split(","))
if a.cases_csv:
    cases, TARGET_DX = E.load_target_cases(a.cases_csv)
else:
    cases = [r for r in csv.DictReader(open(a.cases))
             if r["ref_kind"] in kinds and (a.split == "all" or r["split"] == a.split)]
    TARGET_DX = {}
DXMAP = {}
scores_file = Path(a.quality) if a.quality else Path(a.cases).parent.parent / "data/raw/HRAFM-exp-images/afm-scores.json"
if not scores_file.exists():
    scores_file = Path("data/raw/HRAFM-exp-images/afm-scores.json")
if scores_file.exists():
    for k, v in json.loads(scores_file.read_text()).items():
        DXMAP[Path(k).name] = v.get("dx")
DXMAP.update(TARGET_DX)
if a.quality and Path(a.quality).exists() and not a.cases_csv:
    verdict = {}
    for k, v in json.loads(Path(a.quality).read_text()).items():
        folder, fname = k.split("/", 1)
        scan = "".join(ch for ch in fname.split("-Xp-")[0][-4:] if ch.isdigit())
        if scan:
            verdict[(folder, int(scan))] = v.get("verdict")
    before = len(cases)
    cases = [r for r in cases if verdict.get((r["folder"], int(r["scan"]))) in ("good", None)]
    print(f"quality filter: {before} -> {len(cases)} cases (dropped scans Zahl's classifier calls close/far)")
if a.per_folder:
    seen = {}
    picked = []
    for r in cases:
        if seen.get(r["folder"], 0) < a.per_folder:
            picked.append(r); seen[r["folder"]] = seen.get(r["folder"], 0) + 1
    cases = picked
if a.max_cases:
    cases = cases[: a.max_cases]
if not cases:
    sys.exit("no cases selected - run scripts/build_benchmark.py and check --kinds/--split")
name = a.name or f"{a.predictor}_{a.split}_{'-'.join(sorted(kinds))}"
out = Path("results/eval") / name
out.mkdir(parents=True, exist_ok=True)
pred_path = Path(a.pred_file) if a.predictor == "file" else out / "predictions.jsonl"
print(f"{len(cases)} cases ({a.split}, {sorted(kinds)}) -> {out}")

# ---------- predict ----------
done = {}
if pred_path.exists():
    for line in pred_path.read_text().splitlines():
        if line.strip():
            d = json.loads(line); done[d["case_id"]] = d

if a.predictor == "shuffle":
    rng = random.Random(a.seed)
    pool = [r for r in cases if r["ref_smiles"]]
    with open(pred_path, "w") as fh:
        for r in cases:
            other = rng.choice([o for o in pool if o["case_id"] != r["case_id"]] or pool)
            d = {"case_id": r["case_id"], "candidates": [{"smiles": other["ref_smiles"].split("|")[0], "p": 0.5}]}
            done[r["case_id"]] = d; fh.write(json.dumps(d) + "\n")

elif a.predictor == "agent":
    from anthropic import Anthropic
    from hrafm.agent import run_frame
    from hrafm.cost_guard import Guard
    from hrafm import simulate
    simulate.KEEP_GRIDS = a.keep_grids
    simulate.ELECTROSTATICS = not a.lj_only
    from hrafm import generate
    generate.BRIDGED = a.bridged
    if a.tip_charge is not None:
        simulate.TIP_CHARGE = a.tip_charge
    if a.tip_multipole:
        simulate.TIP_MULTIPOLE = a.tip_multipole
    guard = Guard(Anthropic(), dry_run=a.dry_run)
    with open(pred_path, "a") as fh:
        for i, r in enumerate(cases, 1):
            if r["case_id"] in done:
                continue
            path = (r["image"] or r["df"]) if a.input == "png" else (r["df"] or r["image"])
            if not path:
                print(f"[{i}] {r['case_id']}: no image, skipped"); continue
            t0 = time.time()
            try:
                dx = DXMAP.get(Path(path).name) if not path.endswith(".nc") else None
                res = run_frame(path, out / "runs", a.mols, hard=a.hard, guard=guard, dx=dx, generator=a.generator,
                                use_current=not a.no_current, planar_only=not a.allow_nonplanar)
            except Exception as e:
                print(f"[{i}] {r['case_id']}: error {e}"); continue
            cands, cost, stop, extra = [], 0.0, [], {}
            for m in res:
                ag = m["agent"]
                src = ag.get("ranking") or ag.get("candidates") or []
                cands += [{"smiles": c.get("smiles"), "p": float(c.get("p") or 0)} for c in src if c.get("smiles")]
                cost += float((ag.get("cost") or {}).get("spend_usd", 0) or 0)
                stop.append(ag.get("stop_reason"))
                for k in ("evidence", "confidence", "abstain", "abstain_reason", "used_current", "pool"):
                    if k in ag and k not in extra:
                        extra[k] = ag[k]
                if ag.get("ranking") and "ranking" not in extra:  # full physics ranking (ssim, heights_near_best) for calibration
                    extra["ranking"] = ag["ranking"][:8]
            cands.sort(key=lambda c: c["p"], reverse=True)
            d = {"case_id": r["case_id"], "candidates": cands[:5], "cost_usd": round(cost, 5),
                 "seconds": round(time.time() - t0, 1), "stop": stop, **extra}
            if not a.dry_run:
                fh.write(json.dumps(d) + "\n"); fh.flush()
            done[r["case_id"]] = d
            print(f"[{i}/{len(cases)}] {r['case_id']}: {len(cands)} candidates, ${cost:.4f}, {d['seconds']}s, {stop}")
    if a.dry_run:
        sys.exit("dry run: nothing scored")
if a.cases_csv:
    sys.exit(f"targets: {len(done)} predictions in {pred_path} (no references, nothing scored)")

# ---------- score ----------
rows = []
for r in cases:
    d = done.get(r["case_id"])
    refs = r["ref_smiles"].split("|") if r["ref_smiles"] else []
    cands = (d or {}).get("candidates") or []
    if not d or not cands:
        rows.append({"case_id": r["case_id"], "kind": r["ref_kind"], "answered": False, "correct": False,
                     "top3": False, "conf": 0.0}); continue
    top = E.best_against(cands[0]["smiles"], refs, r["ref_kind"])
    top3 = any(E.correct(E.best_against(c["smiles"], refs, r["ref_kind"]), r["ref_kind"]) for c in cands[:3])
    pool = [p["smiles"] for p in (d.get("pool") or [])]
    hit = next((i + 1 for i, smi in enumerate(pool)
                if E.correct(E.best_against(smi, refs, r["ref_kind"]), r["ref_kind"])), None)
    rows.append({"case_id": r["case_id"], "kind": r["ref_kind"], "answered": True,
                 "pred": cands[0]["smiles"], "ref": top.get("ref"), "conf": min(max(cands[0]["p"], 0), 1),
                 "correct": E.correct(top, r["ref_kind"]), "top3": top3,
                 **{k: top.get(k) for k in ("exact", "tanimoto", "formula_ok", "core_exact", "core_tanimoto",
                                            "dC_core", "d_rings", "five_ring_ok")},
                 "cost_usd": d.get("cost_usd", 0), "abstain": bool(d.get("abstain")),
                 "pool_size": len(pool), "truth_pos_in_pool": hit,
                 "used_current": bool(d.get("used_current")),
                 "core_status": (d.get("evidence") or {}).get("core", "")})

keys = sorted({k for r in rows for k in r}, key=lambda k: ["case_id", "kind", "answered", "correct", "top3", "conf"].index(k)
              if k in ["case_id", "kind", "answered", "correct", "top3", "conf"] else 99)
with open(out / "per_case.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

summary, lines = {}, [f"# Evaluation: {name}", "", f"predictor `{a.predictor}`, split `{a.split}`, {len(rows)} cases", ""]
for kind in sorted({r["kind"] for r in rows}):
    R = [r for r in rows if r["kind"] == kind]
    n, k1, k3 = len(R), sum(r["correct"] for r in R), sum(r["top3"] for r in R)
    A = [r for r in R if r["answered"]]
    ct = E.bootstrap_mean([r.get("core_tanimoto") or 0 for r in A])
    dC = [abs(r["dC_core"]) for r in A if r.get("dC_core") is not None]
    conf, hit = [r["conf"] for r in A], [bool(r["correct"]) for r in A]
    e, table = E.ece(conf, hit)
    s = {"n": n, "answered": len(A), "top1": round(k1 / n, 3), "top1_CI95": E.wilson(k1, n),
         "top3": round(k3 / n, 3), "core_tanimoto_mean_CI95": ct,
         "mean_abs_dC_core": round(sum(dC) / len(dC), 2) if dC else None,
         "five_ring_agreement": round(sum(bool(r.get("five_ring_ok")) for r in A) / len(A), 3) if A else None,
         "brier": E.brier(conf, hit), "ece": e, "calibration": table,
         "cost_usd": round(sum(r.get("cost_usd") or 0 for r in R), 4)}
    if kind == "exact":
        s["exact_tanimoto_mean"] = E.bootstrap_mean([r.get("tanimoto") or 0 for r in A])
        s["formula_ok"] = round(sum(bool(r.get("formula_ok")) for r in A) / len(A), 3) if A else None
    summary[kind] = s
    what = "exact structure" if kind == "exact" else "carbon core (expert reference, not ground truth)"
    lines += [f"## {kind} references: correct = {what}", "",
              f"- cases {n}, answered {len(A)}",
              f"- **top-1 {s['top1']:.0%}** (95% CI {s['top1_CI95'][0]:.0%}-{s['top1_CI95'][1]:.0%}), top-3 {s['top3']:.0%}",
              f"- core similarity (Tanimoto) {ct[0]} (CI {ct[1]}-{ct[2]}); mean |carbon difference| {s['mean_abs_dC_core']}",
              f"- five-membered-ring agreement {s['five_ring_agreement']}",
              f"- confidence quality: Brier {s['brier']}, ECE {s['ece']} (0 = perfectly calibrated)",
              f"- cost ${s['cost_usd']}",
              *([f"- generator recall: truth in pool top-6 {sum(1 for r in A if r.get('truth_pos_in_pool') and r['truth_pos_in_pool'] <= 6)}"
                 f"/{len(A)}, top-8 {sum(1 for r in A if r.get('truth_pos_in_pool') and r['truth_pos_in_pool'] <= 8)}/{len(A)}, "
                 f"top-20 {sum(1 for r in A if r.get('truth_pos_in_pool') and r['truth_pos_in_pool'] <= 20)}/{len(A)}, "
                 f"anywhere {sum(1 for r in A if r.get('truth_pos_in_pool'))}/{len(A)}"] if any(r.get('pool_size') for r in A) else []),
              f"- current map used in {sum(bool(r.get('used_current')) for r in A)} of {len(A)}; "
              f"agent abstained in {sum(bool(r.get('abstain')) for r in A)}; core marked identified in "
              f"{sum(r.get('core_status') == 'identified' for r in A)}", ""]
(out / "summary.json").write_text(json.dumps(summary, indent=2))
(out / "summary.md").write_text("\n".join(lines))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect")
    for kind, s in summary.items():
        if s["calibration"]:
            ax.plot([b["mean_conf"] for b in s["calibration"]], [b["accuracy"] for b in s["calibration"]], "o-", label=kind)
    ax.set_xlabel("stated confidence"); ax.set_ylabel("fraction correct"); ax.set_title(name, fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=150)
except Exception as e:
    print(f"(no plot: {e})")
print("\n".join(lines))
print(f"-> {out}/summary.md, per_case.csv, reliability.png")
