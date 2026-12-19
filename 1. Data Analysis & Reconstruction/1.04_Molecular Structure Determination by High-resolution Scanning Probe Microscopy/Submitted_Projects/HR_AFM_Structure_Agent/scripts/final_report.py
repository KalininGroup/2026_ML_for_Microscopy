"""Final results for the submission (no API calls).

  python scripts/final_report.py [--figures]

1. Calibration: Platt scaling fitted on DEV only (m3b_sizefix + night_A1_dev_v23: the same 6 dev cases run
   twice, 12 points), applied unchanged to the test run night_A2_test. ECE/Brier before and after.
2. Results table for test, per molecule, Clopper-Pearson 95 % CIs, with the chance baseline (shuffle
   predictor) on the same exact cases: expected value (closed form) and run_eval --predictor shuffle runs.
3. --figures: experiment | best simulation | difference for one correct H2Pc and one wrong TOAT test case
   (local ppafm only). Rule, fixed before looking: the most confident correct H2Pc and the most confident
   wrong TOAT (the overconfidence the calibration section is about).
Writes results/final/{results.md, results.csv, calibration.json, fig_*.png}.
"""
from __future__ import annotations

import argparse, csv, json, re, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hrafm import evaluate as E  # noqa: E402

EVAL, OUT = ROOT / "results/eval", ROOT / "results/final"
DEV_RUNS = ["m3b_sizefix", "night_A1_dev_v23"]
TEST_RUN = "night_A2_test"
CASES = ROOT / "results/eval/night_A2_cases.csv"
SHUFFLE_SEEDS = range(20)


def molecule(case_id: str) -> str:
    return re.sub(r"(_exp)?-\d+$", "", case_id)


def load(run: str) -> pd.DataFrame:
    d = pd.read_csv(EVAL / run / "per_case.csv")
    d["mol"] = d.case_id.map(molecule)
    d["correct"] = d.correct.astype(str).eq("True")
    d["answered"] = d.answered.astype(str).eq("True")
    return d


def calib_metrics(conf, hit) -> dict:
    return {"n": len(conf), "ece": E.ece(list(conf), list(hit))[0], "brier": E.brier(list(conf), list(hit)),
            "mean_conf": round(float(np.mean(conf)), 3), "accuracy": round(float(np.mean(hit)), 3)}


def reliability_plot(path: Path, series: list[tuple[str, list, list, str]], title: str):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
    for label, conf, hit, marker in series:
        _, rows = E.ece(conf, hit)
        x = [r["mean_conf"] for r in rows]; y = [r["accuracy"] for r in rows]; n = [r["n"] for r in rows]
        ax.plot(x, y, marker=marker, lw=1.5, label=f"{label} (ECE {E.ece(conf, hit)[0]:.2f})")
        for xi, yi, ni in zip(x, y, n):
            ax.annotate(str(ni), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("confidence of top candidate"); ax.set_ylabel("fraction correct")
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.02, 1.08); ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def shuffle_runs() -> list[float]:
    """run_eval's shuffle predictor on the same 30 exact test cases, several seeds (offline, free)."""
    accs = []
    for s in SHUFFLE_SEEDS:
        name = f"final_shuffle_test_s{s}"
        subprocess.run([sys.executable, "scripts/run_eval.py", "--predictor", "shuffle", "--cases", str(CASES),
                        "--split", "test", "--kinds", "exact", "--seed", str(s), "--name", name],
                       cwd=ROOT, check=True, capture_output=True)
        accs.append(load(name).correct.mean())
    return accs


def figures(test: pd.DataFrame, cal: dict):
    from hrafm import simulate
    from hrafm.analysis import log_radii, match_score, match_overlay
    from hrafm.io import load_image
    from hrafm.rank import DEFAULT_HEIGHTS
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = {r["case_id"]: r for r in csv.DictReader(open(CASES))}
    dxmap = {Path(k).name: v.get("dx") for k, v in
             json.loads((ROOT / "data/raw/HRAFM-exp-images/afm-scores.json").read_text()).items()}
    ex = test[test.kind == "exact"]
    picks = {"H2Pc_correct": ex[(ex.mol == "H2Pc") & ex.correct].sort_values("conf").iloc[-1],
             "TOAT_wrong": ex[(ex.mol == "TOAT") & ~ex.correct].sort_values("conf").iloc[-1]}
    out = {}
    for tag, row in picks.items():
        c = cases[row.case_id]
        path = ROOT / c["image"]
        dx, radii = dxmap.get(path.name), log_radii(path.name)
        img = load_image(path); img = (img - img.min()) / (np.ptp(img) + 1e-9)
        panels = []
        for who, smi in (("predicted", row.pred), ("reference", c["ref_smiles"].split("|")[0])):
            if who == "reference" and row.correct:
                continue
            sims = simulate.simulate_smiles(smi, OUT / "sims" / f"{tag}_{who}", heights=DEFAULT_HEIGHTS)
            per = {h: match_score(img, s, dx, sim_filter=radii) for h, s in sims.items()}
            h = max(per, key=lambda k: per[k]["score"])
            o = match_overlay(img, sims[h], dx, per[h]["angle"], per[h]["mirror"], sim_filter=radii)
            panels.append((who, smi, h, per[h]["score"], o))
        p_raw = float(row.conf); p_cal = E.platt_apply([p_raw], cal["a"], cal["b"])[0]
        ncol = 1 + 2 * len(panels)
        fig, axs = plt.subplots(1, ncol, figsize=(3.0 * ncol, 3.4))
        o0 = panels[0][4]
        axs[0].imshow(o0["exp"], cmap="gray"); axs[0].set_title(f"experiment\n{row.case_id} (dx {dx:.3f} Å/px)", fontsize=8)
        k = 1
        for who, smi, h, score, o in panels:
            v = np.abs(o["diff"]).max()
            axs[k].imshow(o["sim"], cmap="gray")
            axs[k].set_title(f"{who} structure, sim z={h} Å\nNCC {score:.3f}", fontsize=8)
            axs[k + 1].imshow(o["diff"], cmap="RdBu_r", vmin=-v, vmax=v)
            axs[k + 1].set_title(f"exp − sim ({who})\nRMS {np.sqrt(np.mean(o['diff'] ** 2)):.2f} (z-units)", fontsize=8)
            k += 2
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        verdict = "CORRECT" if row.correct else "WRONG"
        fig.suptitle(f"{row.mol}: top candidate {verdict}  |  stated p = {p_raw:.2f}, Platt-calibrated p = {p_cal:.2f}"
                     f"  |  core Tanimoto {row.core_tanimoto}", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.88)); fn = OUT / f"fig_{tag}.png"; fig.savefig(fn, dpi=160); plt.close(fig)
        out[tag] = {"case": row.case_id, "pred": row.pred, "ref": c["ref_smiles"], "p": p_raw, "p_cal": p_cal,
                    "scores": {who: round(score, 3) for who, _, _, score, _ in panels}, "file": fn.name}
        print(f"{fn.relative_to(ROOT)}: {out[tag]['scores']}")
    return out


T_RANK = 0.02   # rank.rank softmax temperature: ssim margin = T * ln(p1 / p2)


def _image(case: dict, dxmap: dict):
    from hrafm.analysis import log_radii
    from hrafm.io import load_image
    path = ROOT / case["image"]
    img = load_image(path); img = (img - img.min()) / (np.ptp(img) + 1e-9)
    return img, dxmap.get(path.name), log_radii(path.name)


def _dxmap():
    return {Path(k).name: v.get("dx") for k, v in
            json.loads((ROOT / "data/raw/HRAFM-exp-images/afm-scores.json").read_text()).items()}


def _correct(pred: str | None, ref: str) -> bool:
    return bool(pred) and E.correct(E.best_against(pred, ref.split("|"), "exact"), "exact")


def size_only_baseline(cases: list[dict]) -> dict[str, dict]:
    """Open set: library = known_molecules + Zahl's expert (pitch) structures; pick the one whose extent is
    closest to the image extent. No Claude, no physics."""
    from hrafm.generate import extent_angstrom, image_extent_angstrom
    lib = [r["smiles"] for f in ("known_molecules.csv", "pitch_structures.csv")
           for r in csv.DictReader(open(ROOT / "references" / f)) if r.get("smiles")]
    ext = {s: extent_angstrom(s) for s in dict.fromkeys(lib)}
    ext = {s: e for s, e in ext.items() if e}
    dxmap, out = _dxmap(), {}
    for c in cases:
        img, dx, _ = _image(c, dxmap)
        ie = image_extent_angstrom(img, dx)
        pick = min(ext, key=lambda s: abs(ext[s] - ie)) if ie else None
        out[c["case_id"]] = {"pred": pick, "correct": _correct(pick, c["ref_smiles"]), "image_extent": ie,
                             "lib_size": len(ext)}
    return out


def physics_closed_baseline(cases: list[dict]) -> dict[str, dict]:
    """Closed set: the 3 test molecules only, ranked by ppafm + match_score (best height). Simulations are
    cached per molecule in results/final/sims/closed_*.npz."""
    from hrafm import simulate
    from hrafm.analysis import match_score
    from hrafm.rank import DEFAULT_HEIGHTS
    refs = {}
    for c in cases:
        refs.setdefault(E.key(E.mol(c["ref_smiles"].split("|")[0])), c["ref_smiles"].split("|")[0])
    sims = {}
    for i, (k, smi) in enumerate(refs.items()):
        f = OUT / "sims" / f"closed_{k[:14]}.npz"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            st = simulate.simulate_smiles(smi, OUT / "sims" / f"closed_{i}", heights=DEFAULT_HEIGHTS)
            np.savez(f, **{str(h): v for h, v in st.items()})
        with np.load(f) as z:
            sims[smi] = {float(h): z[h] for h in z.files}
    dxmap, out = _dxmap(), {}
    for c in cases:
        img, dx, radii = _image(c, dxmap)
        sc = {smi: max(match_score(img, v, dx, sim_filter=radii)["score"] for v in st.values())
              for smi, st in sims.items()}
        order = sorted(sc, key=sc.get, reverse=True)
        out[c["case_id"]] = {"pred": order[0], "correct": _correct(order[0], c["ref_smiles"]),
                             "margin": sc[order[0]] - sc[order[1]], "scores": {E.key(E.mol(s))[:14]: round(v, 4)
                                                                               for s, v in sc.items()}}
    return out


def physics_margin(pred_file: Path) -> dict[str, float]:
    """Agent run's physics margin (best minus second ranking score), recovered from the softmax p's:
    s1 - s2 = T ln(p1/p2). One candidate only -> NaN; p2 underflow -> capped."""
    out = {}
    for line in pred_file.read_text().splitlines():
        d = json.loads(line); ps = [c["p"] for c in d.get("candidates", [])]
        out[d["case_id"]] = (T_RANK * np.log(max(ps[0], 1e-300) / max(ps[1], 1e-300))
                             if len(ps) >= 2 and ps[0] > 0 else float("nan"))
    return out


def auroc(score, hit) -> float:
    from sklearn.metrics import roc_auc_score
    s, y = np.asarray(score, float), np.asarray(hit, int)
    ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(set(y[ok])) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--no-shuffle", action="store_true", help="skip the run_eval shuffle runs (closed form only)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 1. calibration: fit on dev only ----
    dev = pd.concat([load(r).assign(run=r) for r in DEV_RUNS])
    dev = dev[dev.answered]
    test = load(TEST_RUN)
    fa, fb = E.platt_fit(dev.conf.tolist(), dev.correct.tolist())
    cal = {"method": "Platt scaling on logit(conf), L2 logistic regression C=1", "a": fa, "b": fb,
           "fit_on": DEV_RUNS, "n_fit_points": len(dev), "n_distinct_cases": dev.case_id.nunique(),
           "caveat": "12 points from 6 dev cases run twice (not independent); 3 molecules only",
           "dev": {"before": calib_metrics(dev.conf, dev.correct),
                   "after": calib_metrics(E.platt_apply(dev.conf, fa, fb), dev.correct)}}
    groups = {"exact": test[(test.kind == "exact") & test.answered], "all answered": test[test.answered]}
    for g, d in groups.items():
        cal[f"test_{g}"] = {"before": calib_metrics(d.conf, d.correct),
                            "after": calib_metrics(E.platt_apply(d.conf, fa, fb), d.correct)}
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=2))
    te = groups["exact"]
    reliability_plot(OUT / "fig_reliability_test.png",
                     [("test, stated", te.conf.tolist(), te.correct.tolist(), "o"),
                      ("test, Platt (fit on dev)", E.platt_apply(te.conf, fa, fb), te.correct.tolist(), "s")],
                     f"Reliability on test exact refs (n={len(te)})")
    reliability_plot(OUT / "fig_reliability_dev.png",
                     [("dev, stated", dev.conf.tolist(), dev.correct.tolist(), "o"),
                      ("dev, Platt (in-sample)", E.platt_apply(dev.conf, fa, fb), dev.correct.tolist(), "s")],
                     f"Reliability on dev (fit set, n={len(dev)})")

    # ---- 2. results table ----
    ex = test[test.kind == "exact"]
    refs = {r["case_id"]: r["ref_smiles"] for r in csv.DictReader(open(CASES))}
    keys = {cid: E.key(E.mol(refs[cid].split("|")[0])) for cid in ex.case_id}
    chance_case = {cid: (sum(keys[o] == keys[cid] for o in keys) - 1) / (len(keys) - 1) for cid in keys}
    shuf = [] if a.no_shuffle else shuffle_runs()
    shuf_case = {}
    if shuf:
        for s in SHUFFLE_SEEDS:
            for _, r in load(f"final_shuffle_test_s{s}").iterrows():
                shuf_case.setdefault(r.case_id, []).append(r.correct)
    rows = []
    sel = [("H2Pc", ex[ex.mol == "H2Pc"]), ("TOAT", ex[ex.mol == "TOAT"]),
           ("TOAT-Cl-2Br", ex[ex.mol == "TOAT-Cl-2Br"]), ("all exact", ex),
           ("expert (agreement with Zahl, carbon core)", test[test.kind == "expert"])]
    for name, d in sel:
        n, k, k3 = len(d), int(d.correct.sum()), int(d.top3.astype(str).eq("True").sum())
        A = d[d.answered]
        lo, hi = E.clopper_pearson(k, n)
        is_exact = name != sel[-1][0]
        ch = float(np.mean([chance_case[c] for c in d.case_id])) if is_exact else None
        sh = float(np.mean([np.mean(shuf_case[c]) for c in d.case_id])) if (is_exact and shuf_case) else None
        rows.append({"group": name, "n": n, "answered": len(A), "abstained": int(d.abstain.astype(str).eq("True").sum()),
                     "top1_k": k, "top1": round(k / n, 3) if n else None, "top1_CI95_lo": lo, "top1_CI95_hi": hi,
                     "top3": round(k3 / n, 3) if n else None,
                     "mean_conf_stated": round(A.conf.mean(), 3) if len(A) else None,
                     "mean_conf_platt": round(float(np.mean(E.platt_apply(A.conf, fa, fb))), 3) if len(A) else None,
                     "core_tanimoto": round(A.core_tanimoto.mean(), 3) if len(A) else None,
                     "chance_top1_expected": round(ch, 3) if ch is not None else None,
                     "chance_top1_shuffle_runs": round(sh, 3) if sh is not None else None,
                     "cost_usd": round(d.cost_usd.fillna(0).sum(), 3)})
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    # ---- 7. fair baselines on the same 30 exact cases ----
    exact_cases = [c for c in csv.DictReader(open(CASES)) if c["case_id"] in set(ex.case_id)]
    base_size = size_only_baseline(exact_cases)
    base_phys = physics_closed_baseline(exact_cases)
    (OUT / "baselines.json").write_text(json.dumps({"size_only": base_size, "physics_closed": base_phys}, indent=1))
    mols = ["H2Pc", "TOAT", "TOAT-Cl-2Br"]
    def brow(name, hits):   # hits: {case_id: bool}
        r = {"method": name}
        for m in mols + ["all exact"]:
            ids = [c for c in ex.case_id if m == "all exact" or molecule(c) == m]
            k = sum(bool(hits[c]) for c in ids); lo, hi = E.clopper_pearson(k, len(ids))
            r[m] = f"{k}/{len(ids)}" + (f" ({lo:.0%}–{hi:.0%})" if m == "all exact" else "")
        return r
    brows = [brow("agent (Claude + generator + physics), open set", dict(zip(ex.case_id, ex.correct))),
             brow("size-only, open set (library of %d)" % next(iter(base_size.values()))["lib_size"],
                  {c: v["correct"] for c, v in base_size.items()}),
             brow("physics-only (ppafm match), closed set of 3", {c: v["correct"] for c, v in base_phys.items()})]
    if shuf_case:
        brows.append({"method": f"shuffle = closed-set chance (mean of {len(shuf)} seeds)",
                      **{m: f"{np.mean([np.mean(shuf_case[c]) for c in ex.case_id if m == 'all exact' or molecule(c) == m]):.0%}"
                         for m in mols + ["all exact"]}})
    brows.append({"method": "closed-set chance, expected",
                  **{m: f"{np.mean([chance_case[c] for c in ex.case_id if m == 'all exact' or molecule(c) == m]):.0%}"
                     for m in mols + ["all exact"]}})
    pd.DataFrame(brows).to_csv(OUT / "baselines.csv", index=False)

    # ---- 8. confidence signal: choose on dev, report on test ----
    def sig(run, d):
        mg = physics_margin(EVAL / run / "predictions.jsonl")
        return d.conf.tolist(), [mg.get(c, float("nan")) for c in d.case_id], d.correct.tolist()
    dconf, dmarg, dhit = [], [], []
    for r in DEV_RUNS:
        d = load(r); d = d[d.answered]; c_, m_, h_ = sig(r, d); dconf += c_; dmarg += m_; dhit += h_
    tconf, tmarg, thit = sig(TEST_RUN, ex[ex.answered])
    sigs = {"agent confidence": (auroc(dconf, dhit), auroc(tconf, thit)),
            "physics margin (best - second)": (auroc(dmarg, dhit), auroc(tmarg, thit))}
    devs = {k: (-1 if np.isnan(v[0]) else v[0]) for k, v in sigs.items()}
    best = max(devs.values())
    tie = sum(v == best for v in devs.values()) > 1
    chosen = "agent confidence" if tie else max(devs, key=devs.get)   # tie on dev -> keep the default signal
    conf_sig = {"dev_n": len(dhit), "test_n": len(thit), "auroc": {k: {"dev": round(v[0], 3), "test": round(v[1], 3)}
                for k, v in sigs.items()}, "chosen_on_dev": chosen, "tie_on_dev": tie,
                "margin_nan_dev": int(np.isnan(dmarg).sum()), "margin_nan_test": int(np.isnan(tmarg).sum())}
    (OUT / "confidence_signal.json").write_text(json.dumps(conf_sig, indent=2))

    figs = figures(test, cal) if a.figures else {}

    # ---- markdown ----
    L = ["# Final results (test split)", "",
         f"Run `{TEST_RUN}` (v23 + v24 tool-list fix for one case), `--predictor agent --generator --input png`, "
         "Claude Sonnet 5.5. Test split never used for tuning. CIs: Clopper-Pearson 95 %.", "",
         "| group | n | top-1 | 95 % CI | top-3 | stated conf | Platt conf | core Tanimoto | chance top-1 (expected / shuffle runs) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ch = "n/a" if r["chance_top1_expected"] is None else (
            f"{r['chance_top1_expected']:.0%}" + (f" / {r['chance_top1_shuffle_runs']:.0%}" if r["chance_top1_shuffle_runs"] is not None else ""))
        L.append(f"| {r['group']} | {r['n']} ({r['answered']} answered) | {r['top1_k']}/{r['n']} = {r['top1']:.0%} | "
                 f"{r['top1_CI95_lo']:.0%}–{r['top1_CI95_hi']:.0%} | {r['top3']:.0%} | {r['mean_conf_stated']} | "
                 f"{r['mean_conf_platt']} | {r['core_tanimoto']} | {ch} |")
    L += ["", "**Chance baseline.** The shuffle predictor gives each case another test case's reference structure. "
          "With only 3 molecules in the exact test set it is strong: it already 'knows' the answer is one of 3 "
          "molecules, which our pipeline does not (it proposes from the image, any structure). "
          f"Expected top-1 = mean over cases of (same-molecule cases − 1)/(n − 1); shuffle runs: {len(shuf)} seeds"
          + (f" (overall mean {np.mean(shuf):.0%}, range {min(shuf):.0%}–{max(shuf):.0%})." if shuf else "."), "",
          "## Baselines on the same 30 exact test cases (no Claude)", "",
          "| method | H2Pc | TOAT | TOAT-Cl-2Br | all exact (95 % CI) |", "|---|---|---|---|---|"]
    L += [f"| {b['method']} | {b['H2Pc']} | {b['TOAT']} | {b['TOAT-Cl-2Br']} | {b['all exact']} |" for b in brows]
    L += ["", "Open set = the method may answer any structure; closed set = it chooses among the 3 test molecules "
          "(a prior the agent does not get). Size-only: image extent (brightest 30 % of the crop) vs 2-D extent of "
          "each library SMILES. Physics-only: ppafm at 3 tip heights, best match_score.", "",
          "## Confidence signal (chosen on dev, reported on test)", "",
          "| signal | AUROC dev | AUROC test |", "|---|---|---|"]
    L += [f"| {k}{(' (kept: tie on dev)' if tie else ' **(chosen on dev)**') if k == chosen else ''} | {v['dev']} | {v['test']} |"
          for k, v in conf_sig["auroc"].items()]
    L += ["", ("**Tie on dev** (both separate the 12 dev points perfectly: dev is too small to choose); the default "
               "signal, agent confidence, is kept. " if tie else "") + f"Dev: {conf_sig['dev_n']} points (6 cases x 2 runs), test: {conf_sig['test_n']}. Physics margin is "
          "recovered from the stored softmax p (T = 0.02); undefined (single candidate) for "
          f"{conf_sig['margin_nan_dev']} dev / {conf_sig['margin_nan_test']} test cases, which are left out of its AUROC. "
          "AUROC 0.5 = no better than random at separating right from wrong.", "",
          "## Calibration (fitted on dev only)", "",
          f"Platt scaling p' = σ(a·logit(p) + b), a = {fa:.3f}, b = {fb:.3f}, fitted on {len(dev)} dev points "
          f"({dev.case_id.nunique()} distinct cases, each run twice: {', '.join(DEV_RUNS)}). This is a very small, "
          "non-independent fit set; treat the calibrated numbers as indicative only.", "",
          "| set | n | accuracy | mean conf before → after | ECE before → after | Brier before → after |", "|---|---|---|---|---|---|"]
    for tag, key in (("dev (in-sample)", "dev"), ("test, exact", "test_exact"), ("test, all answered", "test_all answered")):
        b, f = cal[key]["before"], cal[key]["after"]
        L.append(f"| {tag} | {b['n']} | {b['accuracy']:.0%} | {b['mean_conf']:.2f} → {f['mean_conf']:.2f} | "
                 f"{b['ece']:.3f} → {f['ece']:.3f} | {b['brier']:.3f} → {f['brier']:.3f} |")
    L += ["", "Plots: `fig_reliability_test.png`, `fig_reliability_dev.png`.", "",
          "## Findings to report as they are", "",
          f"- TOAT and TOAT-Cl-2Br: {rows[1]['top1_k'] + rows[2]['top1_k']}/{rows[1]['n'] + rows[2]['n']} correct on "
          f"test (0/4 on dev). TOAT is where the stated confidence is highest (mean {rows[1]['mean_conf_stated']}).",
          f"- Overall top-1 on exact refs ({rows[3]['top1']:.0%}) is not above the shuffle chance baseline "
          f"({rows[3]['chance_top1_expected']:.0%}), which knows the 3-molecule answer set; H2Pc alone "
          f"({rows[0]['top1']:.0%} vs {rows[0]['chance_top1_expected']:.0%}) is also within chance.",
          "- Platt scaling (dev fit) removes most of the overconfidence on test but under-states H2Pc confidence; "
          "it hinges on the clipping of p = 1.0 (logit eps 1e-4), since dev correct cases all had p ≈ 1.",
          "- In some H2Pc test cases the true structure was the generator's top pool entry but was not ranked first "
          "by the physics ranking (e.g. H2Pc-85, H2Pc-91). Reported as a finding; ranking was NOT changed using test cases.",
          f"- Physics-only on the closed set of 3 molecules gets {brows[2]['all exact']}, the agent {brows[0]['all exact']}: "
          "the physics comparison works when the true structure is among the candidates; the weak link is generating "
          "it (open set). The closed-set prior is not available for unknown samples (meteorites).",
          "- On test both confidence signals barely separate right from wrong (AUROC ~0.58).",
          "- Expert references measure agreement with Zahl's carbon cores, not ground truth.", ""]
    if figs:
        L += ["## Figures", ""] + [f"- `{v['file']}`: {v['case']}, NCC scores {v['scores']}, stated p {v['p']:.2f}, "
                                    f"Platt p {v['p_cal']:.2f}" for v in figs.values()] + [""]
    (OUT / "results.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
