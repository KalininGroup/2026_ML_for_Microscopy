"""A6: does a tip estimate help? Part A radius benchmark per class, part B soft scene vs blunter tip.

Run from the repo root (about 30 min with 6 workers; per-scan results cached, a rerun only redoes the analysis):
    PYTHONPATH=. NUMBA_NUM_THREADS=1 F:/Anaconda/envs/microhack/python.exe results/track_a/a6_tip_bench.py
    ... a6_tip_bench.py check      # one scan: radius rule here == segment_tip.reconstruct, tree scores == detector
Writes ../HackathonNSF_ext/copilot_data/a6_report.md; cache ../HackathonNSF_ext/copilot_data/a6_cache/.

Scans: tune and tune_sparse (all 600 each), held-back clean clean_sparse 750..1049 and clean_calib 1500..1739
(negatives only), the two clean SimuScan bacteria val scans (named). Tree scores per line (stored model, raw
logit, smooth 1) come from probe_info_weight.npz (same scans); alarm = first p_deg >= TAU (no gate).
Windows: positive [onset, onset + 128) of every damaged scan; per clean scan one random window (start 256..896)
and the window (start 256..896, step 16) where the scene's tip sensitivity D drops most against the 256 lines
before it ("soft"; hard negative if the ratio < 0.6). Val bacteria: window ending at the alarm line.
"""
from __future__ import annotations

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import DATA

CACHE = DATA / "a6_cache"  # pickles written by this script only (trusted, local)
REPORT = DATA / "a6_report.md"
SETS = {"tune": range(600), "tune_sparse": range(600), "clean_sparse": range(750, 1050),
        "clean_calib": range(1500, 1740)}
PROBE_OFFSET = {"tune": 0, "tune_sparse": 0, "clean_sparse": 750, "clean_calib": 1500}
VAL_NAMED = ("scan_val_001", "scan_val_005")
HARD = 0.6
STATS = ("dR", "cert_w", "cert_lr", "top_res", "top_res_lr", "old_minus_own", "curv_sd", "curv_sd_d",
         "open_old", "open_rev", "lobe_x", "ghost")


def tree_scores() -> tuple[dict, dict]:
    """Raw per-line tree logits per list (stored model) and the labels, from probe_info_weight.npz."""
    b = np.load(DATA / "probe_info_weight.npz")
    labels = json.loads(str(b["labels"]))
    return {k: b[f"{k}_s"] for k in labels}, labels


def alarm_line(s: np.ndarray, smooth: int) -> int:
    p = te.accumulate(s.astype(np.float64), smooth)
    hit = np.flatnonzero(p >= te.TAU)
    return int(hit[0]) if hit.size else -1


def windows_for(lab: dict, D: np.ndarray, seed: int) -> list[tuple[str, int, int, float]]:
    """(kind, a, b, soft ratio) windows of one scan."""
    def ratio(a, b):
        return float(D[a:b].mean() / max(D[max(0, a - 256):a].mean(), 1e-9))
    onset = lab["onset_line"]
    if lab["degradation_class"] > 0:
        a, b = onset, min(onset + 128, 1024)
        return [("pos", a, b, ratio(a, b))]
    rng = np.random.default_rng(seed)
    a = int(rng.integers(256, 897))
    starts = list(range(256, 897, 16))
    r = [ratio(s, s + 128) for s in starts]
    s = starts[int(np.argmin(r))]
    return [("neg_random", a, a + 128, ratio(a, a + 128)), ("neg_soft", s, s + 128, float(min(r)))]


def job(arg: tuple) -> dict:
    """Everything of one generated scan; cached."""
    name, i, split = arg
    path = CACHE / f"{name}_{i:05d}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from copilot.official import datasets
    from copilot.detect import segment_tip as st
    from copilot.tip import villarrubia as v
    import a6_tip_stats as a6
    scoring._setup_path()
    from evaluation import metrics
    lab = datasets.label(name, i)
    scan = datasets.generate(lab)
    T, Rt = scan["height_trace"], scan["height_retrace"]
    px = float(lab["pixel_size_nm"])
    truth = scan["tip_radius_per_line"].astype(np.float64)
    D = a6.tip_sensitivity(scan["true_surface"], px)
    out = {"scan_id": lab["scan_id"], "list": name, "cls": lab["degradation_class"], "onset": lab["onset_line"],
           "px": px, "kind": lab["sample_category"], "source": lab["sample_source"], "alarm": split,
           "tip_params": lab["tip_params"], "windows": []}
    if lab["degradation_class"] > 0:
        onset = lab["onset_line"]
        image = st.level_image(T, Rt)
        thresh = a6.noise_thresh(T, Rt)
        step = v.default_step(image)
        n = T.shape[0]
        sp = split if split >= 0 else n
        r_alarm, blk_alarm = a6.recon_radius(image, thresh, step, px, sp)
        r_true, blk_true = a6.recon_radius(image, thresh, step, px, onset)
        r_const = np.full(n, st.R0_NM)
        r_const[sp:] = st.FALLBACK_NM
        rm = {k: metrics.radius_rmse(r, truth, onset) for k, r in
              (("finalize", r_alarm), ("split18", r_const), ("nominal", np.full(n, st.R0_NM)),
               ("true_split", r_true))}
        out.update(rmse=rm, blocks_true=[(*b_, float(truth[b_[0]:b_[1]].mean())) for b_ in blk_true],
                   blocks_alarm=[(*b_, float(truth[b_[0]:b_[1]].mean())) for b_ in blk_alarm])
    for kind, a, b, ratio in windows_for(lab, D, lab["seed"]):
        w = a6.window_stats(T, Rt, a, b, px, keep=lab["degradation_class"] == 3)
        w.update(win=kind, a=a, b=b, soft=ratio, r_true_end=float(truth[b - 1]))
        if lab["degradation_class"] == 3:
            arr = w.pop("_arrays")
            du_nm, dv_nm, dz = lab["tip_params"]["offset_nm"]
            du, dv = int(round(du_nm / px)), int(round(dv_nm / px))
            ex = a6.excess_map(arr["Gw"], arr["floor_w"])
            exr = a6.excess_map(arr["Gr"], arr["floor_r"])
            hg = ex.shape[0] // 2
            sl = (slice(hg + dv - 1, hg + dv + 2), slice(hg + du - 1, hg + du + 2))  # true offset +- 1 px
            w.update(true_du=du, true_dv=dv, true_dz=dz,
                     ex_true=float(np.max(ex[sl])) / arr["thresh"],
                     ex_true_ref=float(np.max(exr[sl])) / arr["thresh"],
                     ghost_true=a6.oracle_ghost(T, Rt, a, b, du, dv))
        out["windows"].append(w)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def val_job(arg: tuple) -> dict:
    """Named clean val scans: statistics on the window ending at the alarm, and sliding windows (stride 64)."""
    sid, alarm = arg
    path = CACHE / f"{sid}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    import a6_tip_stats as a6
    entry = next(e for e in scoring.load_entries("val") if e["scan_id"] == sid)
    T, Rt, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    out = {"scan_id": sid, "px": px, "alarm": alarm, "kind": entry["labels"]["sample_category"],
           "source": entry["labels"]["sample_source"], "windows": []}
    b = alarm if alarm >= 0 else 1024
    w = a6.window_stats(T, Rt, b - 128, b, px)
    w.update(win="val_alarm", a=b - 128, b=b)
    out["windows"].append(w)
    for a in range(256, 897, 64):
        w = a6.window_stats(T, Rt, a, a + 128, px)
        w.update(win="val_slide", a=a, b=a + 128)
        out["windows"].append(w)
    path.write_bytes(pickle.dumps(out))
    return out


# ------------------------------------------------------------------ analysis

def auc(pos: np.ndarray, neg: np.ndarray) -> tuple[float, int, int]:
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return np.nan, len(pos), len(neg)
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    ranks = rankdata(allv)
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg))), len(pos), len(neg)


def cv_logistic(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities of a standardised logistic fit, 5 folds grouped by scan."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.empty(len(y))
    for tr, te_ in GroupKFold(5).split(X, y, groups):
        if len(set(y[tr])) < 2:
            p[te_] = 0.5
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr])
        p[te_] = m.predict_proba(X[te_])[:, 1]
    return p


def corr(x: np.ndarray, y: np.ndarray) -> str:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return "n/a"
    from scipy.stats import spearmanr
    return f"{np.corrcoef(x[ok], y[ok])[0, 1]:+.2f} / {spearmanr(x[ok], y[ok])[0]:+.2f} (n {ok.sum()})"


def analyse(results: list[dict], vals: list[dict], S: dict, smooth: int, runtime: str) -> str:
    L = []
    L.append("# A6: tip estimate as evidence for tip change (track A, 3.10)\n")
    L.append(f"Script `results/track_a/a6_tip_bench.py` (+ `a6_tip_stats.py`), {runtime}. Stored model "
             f"`copilot/detect/model_v1.npz`, TAU {te.TAU}, no gate, tree logits from probe_info_weight.npz.\n")
    # ---------------- A
    L.append("## A. Radius per class (RMSE nm over lines onset..end, organisers' `metrics.radius_rmse`)\n")
    L.append("Rules: (i) finalize = segment_tip rule, split at the detector alarm (2 nm everywhere when no alarm); "
             "(ii) same split, 18 nm after it; (iii) 2 nm everywhere; (iv) segment_tip rule with the TRUE onset as "
             "split. The official score uses classes 1-2 only; 3-4 shown for completeness (true radius stays "
             "2 nm there, so any blunting estimate is an error).\n")
    for name in ("tune", "tune_sparse"):
        R = [r for r in results if r["list"] == name and r["cls"] > 0]
        L.append(f"\n### {name} (all {len(R)} damaged scans)\n")
        L.append("| class | n | no alarm | (i) finalize mean / median | (ii) split + 18 nm | (iii) 2 nm | "
                 "(iv) true split |")
        L.append("|---|---|---|---|---|---|---|")
        for c in (1, 2, 3, 4, "1-2"):
            rr = [r for r in R if (r["cls"] in (1, 2) if c == "1-2" else r["cls"] == c)]
            cells = []
            for k in ("finalize", "split18", "nominal", "true_split"):
                x = np.array([r["rmse"][k] for r in rr])
                cells.append(f"{x.mean():.2f} / {np.median(x):.2f}")
            na = sum(r["alarm"] < 0 for r in rr)
            L.append(f"| {c} | {len(rr)} | {na} | " + " | ".join(cells) + " |")
        # block fit vs truth
        L.append("\nVillarrubia block fit vs true mean radius of the block (true-onset split): Pearson / Spearman "
                 "of log values. `raw` = fitted radius of the block estimate; `rule` = 2 + fit - reference fit "
                 "(before fallback); `fallback` = share of blocks given 18 nm.\n")
        L.append("| class | raw fit vs truth | rule vs truth | fallback share | median raw fit (nm) |")
        L.append("|---|---|---|---|---|")
        for c in (1, 2, 3, 4):
            B = np.array([b_ for r in R if r["cls"] == c for b_ in r["blocks_true"]], dtype=float)
            if not len(B):
                continue
            raw, rule, fb, tr = B[:, 2], 2 + B[:, 2] - B[:, 4], B[:, 6] == 18.0, B[:, 7]
            fb_ = (B[:, 2] >= 100) | (B[:, 4] >= 100) | (np.minimum(B[:, 3], B[:, 5]) < 4)
            L.append(f"| {c} | {corr(np.log(raw), np.log(tr))} | {corr(np.log(np.clip(rule, 0.5, None)), np.log(tr))}"
                     f" | {fb_.mean():.2f} | {np.median(raw):.1f} |")
        L.append("\nPer scene kind (classes 1-2 pooled, raw fit vs truth):\n")
        L.append("| kind | px 1 nm | px 5 nm |")
        L.append("|---|---|---|")
        for kind in sorted({r["kind"] for r in R}):
            cells = []
            for px in (1.0, 5.0):
                B = np.array([b_ for r in R if r["cls"] in (1, 2) and r["kind"] == kind and r["px"] == px
                              for b_ in r["blocks_true"]], dtype=float)
                cells.append(corr(np.log(B[:, 2]), np.log(B[:, 7])) if len(B) else "n/a")
            L.append(f"| {kind} | " + " | ".join(cells) + " |")
        # class 3 lobe
        W3 = [w for r in R if r["cls"] == 3 for w in r["windows"]]
        found = np.array([(w["lobe_du"], w["lobe_dv"]) in
                          {(w["true_du"] + a, w["true_dv"] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)} for w in W3])
        foundn = np.array([(w["lobe_du"], w["lobe_dv"]) in
                           {(-w["true_du"] + a, -w["true_dv"] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
                           for w in W3])
        ex = np.array([w["ex_true"] for w in W3])
        exr = np.array([w["ex_true_ref"] for w in W3])
        gt = np.array([w["ghost_true"] for w in W3])
        dz = np.array([w["true_dz"] for w in W3])
        px3 = np.array([r["px"] for r in R if r["cls"] == 3])
        L.append(f"\nClass 3, big-kernel (42 nm) estimate of the window [onset, onset+128): the strongest lobe lies "
                 f"within 1 px of the true offset in {found.sum()}/{len(W3)} scans (mirrored offset: "
                 f"{foundn.sum()}); at 1 nm/px {found[px3 == 1].sum()}/{(px3 == 1).sum()}, at 5 nm/px "
                 f"{found[px3 == 5].sum()}/{(px3 == 5).sum()}. Excess of the estimate at the true offset (units of "
                 f"thresh): window median {np.median(ex):.2f}, reference (old tip) median {np.median(exr):.2f}; "
                 f"window > ref + 1 in {(ex > exr + 1).mean():.2f} of scans. dz < 1 nm in {(dz < 1).sum()} scans "
                 f"(found there {found[dz < 1].sum()}). Oracle ghost correlation at the TRUE offset (window minus "
                 f"ref): median {np.nanmedian(gt):+.3f}, > 0.05 in {(gt > 0.05).mean():.2f}.\n")
    # ---------------- B
    rows = []
    for r in results:
        s = S[r["list"]][r["_probe"]]
        p = te.accumulate(s.astype(np.float64), smooth)
        for w in r["windows"]:
            b = w["b"]
            rows.append({**w, "list": r["list"], "scan_id": r["scan_id"], "cls": r["cls"], "px": r["px"],
                         "kind": r["kind"], "sparse": r["source"] == "sparse",
                         "logit_end": float(s[b - 1]), "logit_m16": float(s[b - 16:b].mean()),
                         "p_end": float(p[b - 1])})
    tree_cols = ("logit_m16", "logit_end", "p_end")
    cols = (*tree_cols, *STATS)

    def arr(sel, k):
        return np.array([w[k] for w in sel], dtype=float)

    pos = [w for w in rows if w["win"] == "pos"]
    neg = [w for w in rows if w["win"] != "pos"]
    hard = [w for w in rows if w["win"] == "neg_soft" and w["soft"] < HARD]
    hard_sp = [w for w in hard if w["sparse"]]
    groups = {"all neg": neg, "hard neg (soft<0.6)": hard, "hard sparse": hard_sp}
    L.append("\n## B. Soft scene vs blunter tip: window statistics\n")
    L.append(f"Windows: {len(pos)} positive ([onset, onset+128) of damaged tune + tune_sparse scans), {len(neg)} "
             f"negative (clean tune / tune_sparse / clean_sparse 750-1049 / clean_calib 1500-1739, one random + "
             f"one softest window each). Hard negatives: softest windows with scene tip-sensitivity ratio < {HARD}: "
             f"{len(hard)} ({len(hard_sp)} sparse). Positive windows' own scene ratio: median "
             f"{np.median(arr(pos, 'soft')):.2f}; share < {HARD}: {(arr(pos, 'soft') < HARD).mean():.2f}.\n")
    L.append("AUC = P(stat of a positive window > stat of a negative window); < 0.5 means the statistic is lower "
             "for positives (the separation is |AUC - 0.5|). n of finite values in brackets for the first column.\n")
    for gname, G in groups.items():
        L.append(f"\n### positives vs {gname}\n")
        L.append("| statistic | all pos | cls 1 | cls 2 | cls 3 | cls 4 | analytic pos vs analytic neg | "
                 "sparse pos vs sparse neg |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k in cols:
            a_all = auc(arr(pos, k), arr(G, k))
            cells = [f"{a_all[0]:.2f} ({a_all[1]}/{a_all[2]})"]
            for c in (1, 2, 3, 4):
                cells.append(f"{auc(arr([w for w in pos if w['cls'] == c], k), arr(G, k))[0]:.2f}")
            for sp in (False, True):
                cells.append(f"{auc(arr([w for w in pos if w['sparse'] == sp], k), arr([w for w in G if w['sparse'] == sp], k))[0]:.2f}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    # added information: logistic CV
    L.append("\n### Information beyond the tree score\n")
    L.append("Out-of-fold (5 folds grouped by scan) logistic fit on [tree logit mean over last 16 lines, stat]; "
             "AUC of the fit vs tree alone on the same rows, evaluated on all negatives, on hard negatives, and on "
             "the sparse part. Last column: AUC of the stat alone within the stratum the tree calls damaged "
             f"(p_end >= TAU {te.TAU}), i.e. can it reject the tree's false alarms.\n")
    L.append("| statistic | rows | tree alone all / hard / sparse | tree + stat all / hard / sparse | "
             "stat within p_end >= TAU (n pos/neg) |")
    L.append("|---|---|---|---|---|")
    allw = pos + neg
    y = np.array([w["win"] == "pos" for w in allw], float)
    ids = sorted({w["scan_id"] for w in allw})
    grp = np.array([ids.index(w["scan_id"]) for w in allw])
    ishard = np.array([w["win"] == "pos" or (w["win"] == "neg_soft" and w["soft"] < HARD) for w in allw])
    issp = np.array([w["sparse"] for w in allw])
    tree = arr(allw, "logit_m16")
    pend = arr(allw, "p_end")
    for k in STATS:
        x = arr(allw, k)
        ok = np.isfinite(x) & np.isfinite(tree)
        X1, X2 = tree[ok, None], np.c_[tree[ok], x[ok]]
        p1 = cv_logistic(X1, y[ok], grp[ok])
        p2 = cv_logistic(X2, y[ok], grp[ok])
        cells = []
        for p in (p1, p2):
            yy = y[ok]
            sub = [np.ones(ok.sum(), bool), ishard[ok], issp[ok]]
            cells.append(" / ".join(f"{auc(p[m & (yy == 1)], p[m & (yy == 0)])[0]:.3f}" for m in sub))
        hi = ok & (pend >= te.TAU)
        a_hi = auc(x[hi & (y == 1)], x[hi & (y == 0)])
        L.append(f"| {k} | {ok.sum()} | {cells[0]} | {cells[1]} | {a_hi[0]:.2f} ({a_hi[1]}/{a_hi[2]}) |")
    # distribution summary per group
    L.append("\n### Medians per group\n")
    gl = {"pos cls1": [w for w in pos if w["cls"] == 1], "pos cls2": [w for w in pos if w["cls"] == 2],
          "pos cls3": [w for w in pos if w["cls"] == 3], "pos cls4": [w for w in pos if w["cls"] == 4],
          "neg random": [w for w in neg if w["win"] == "neg_random"], "neg soft (all)": [w for w in neg if w["win"] == "neg_soft"],
          "hard neg": hard}
    L.append("| statistic | " + " | ".join(gl) + " |")
    L.append("|---|" + "---|" * len(gl))
    for k in cols:
        L.append(f"| {k} | " + " | ".join(f"{np.nanmedian(arr(G, k)):.3g}" for G in gl.values()) + " |")
    # val named
    L.append("\n### Named hard negatives: clean SimuScan bacteria val scans\n")
    L.append("Window = the 128 lines ending at the alarm line (first p_deg >= TAU). `pct neg` / `pct pos` = "
             "share of generated negative / positive windows with a lower value.\n")
    L.append("| scan | px | alarm | " + " | ".join(STATS) + " |")
    L.append("|---|---|---|" + "---|" * len(STATS))
    for vr in vals:
        w = vr["windows"][0]
        cells = []
        for k in STATS:
            x = w[k]
            pn = np.nanmean(arr(neg, k) < x) if np.isfinite(x) else np.nan
            pp = np.nanmean(arr(pos, k) < x) if np.isfinite(x) else np.nan
            cells.append(f"{x:.3g} ({pn:.2f}/{pp:.2f})")
        L.append(f"| {vr['scan_id']} | {vr['px']:g} | {vr['alarm']} | " + " | ".join(cells) + " |")
    L.append("\nSliding windows (start 256..896 step 64) on the same scans, min / median / max:\n")
    L.append("| scan | " + " | ".join(STATS) + " |")
    L.append("|---|" + "---|" * len(STATS))
    for vr in vals:
        sl = [w for w in vr["windows"] if w["win"] == "val_slide"]
        L.append(f"| {vr['scan_id']} | " + " | ".join(
            f"{np.nanmin(arr(sl, k)):.3g} / {np.nanmedian(arr(sl, k)):.3g} / {np.nanmax(arr(sl, k)):.3g}"
            for k in STATS) + " |")
    return "\n".join(L) + "\n"


def check() -> None:
    """Radius rule copy equals segment_tip.reconstruct; probe tree scores equal the streaming detector."""
    from copilot.official import datasets
    from copilot.detect import segment_tip as st
    from copilot.tip import villarrubia as v
    import a6_tip_stats as a6
    S, labels = tree_scores()
    for name, i in (("tune", 1), ("tune_sparse", 2)):
        lab = datasets.label(name, i)
        scan = datasets.generate(lab)
        T, Rt = scan["height_trace"], scan["height_retrace"]
        det = te.TipEventDetector({"pixel_size_nm": lab["pixel_size_nm"], "n_columns": T.shape[1]})
        raw = []
        for y in range(T.shape[0]):
            det.step(y, T[y], Rt[y])
            raw.append(det._raw[0])
        assert np.allclose(raw, S[name][i], atol=1e-4), "probe tree scores differ from the detector"
        split = alarm_line(S[name][i], te.load_model()["smooth"])
        split = split if split >= 0 else 1024
        ref = st.reconstruct(T, Rt, split, lab["pixel_size_nm"])["tip_radius_per_line"]
        image = st.level_image(T, Rt)
        mine, _ = a6.recon_radius(image, a6.noise_thresh(T, Rt), v.default_step(image), lab["pixel_size_nm"], split)
        assert np.allclose(mine, ref, atol=1e-4), "radius rule copy differs"
        print(name, i, "split", split, "ok")
    print("all checks passed")


def main() -> None:
    import time
    t0 = time.time()
    S, labels = tree_scores()
    smooth = te.load_model()["smooth"]
    jobs = []
    for name, idx in SETS.items():
        for i in idx:
            jobs.append((name, i, alarm_line(S[name][i - PROBE_OFFSET[name]], smooth)))
    val_ids = [lab["scan_id"] for lab in labels["val"]]
    vjobs = [(sid, alarm_line(S["val"][val_ids.index(sid)], smooth)) for sid in VAL_NAMED]
    with ProcessPoolExecutor(6) as pool:
        results = []
        for k, r in enumerate(pool.map(job, jobs, chunksize=4)):
            results.append(r)
            if k % 100 == 0:
                print(k, len(jobs), f"{time.time() - t0:.0f} s", flush=True)
        vals = list(pool.map(val_job, vjobs))
    for r, (name, i, _) in zip(results, jobs):
        r["_probe"] = i - PROBE_OFFSET[name]
    runtime = f"last run {time.time() - t0:.0f} s wall with 6 workers (cached scans are not recomputed)"
    REPORT.write_text(analyse(results, vals, S, smooth, runtime), encoding="utf-8")
    print(f"written {REPORT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    scoring._setup_path()
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        main()
