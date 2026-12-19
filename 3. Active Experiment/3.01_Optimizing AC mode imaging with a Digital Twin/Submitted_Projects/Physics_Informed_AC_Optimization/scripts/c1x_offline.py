"""Offline analysis for Challenge 1 (no twin access). This is the only Challenge-1 code that
reads ground truth (Truth channel, tip radius), and only to *evaluate* observable proxies.

    py -3.14 scripts/c1x_offline.py

Writes results/c1x/offline/*.csv|json and figures/c1x/*.png:
  blocks.csv           one row per (sample, setting): observables, physics features, truth
  proxy_ablation.json  within-sample rank correlation and selection regret per proxy variant
  violations.csv       every tuning line of the existing algorithm A that broke its cap,
                       with the control decision that preceded it
  force_model.json     how well the physics force scale orders the measured peak force
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import core                       # noqa: E402
from afmac.c1x import features, quality      # noqa: E402

RES = ROOT / "results"
OUT = RES / "c1x" / "offline"
FIG = ROOT / "figures" / "c1x"
NM = 1e-9


AC240 = dict(k=3.43, f0=60500.0, q=120.0, m_per_drive_volt=5.1773e-07, amp_invols=5.45e-08,
             probe="AC240")


class Inst:                                   # minimal stand-in for core.Instrument
    def __init__(self, d):
        self.__dict__.update(d)


def truth_error(d, pixel, tip):
    """Per-line feedback error against the tip-dilated truth (evaluation only)."""
    out = []
    for k in core.DIRS:
        h, tr = np.asarray(d["data"]["Height"][k], float), np.asarray(d["data"]["Truth"][k], float)
        f = h - core.dilate(np.nan_to_num(tr), pixel, tip)
        out.append(f - np.nanmedian(f))
    return np.concatenate(out)


def run_files():
    yield "map_default", "map", RES / "map_AC240.json"
    yield "map_default", "map_gain", RES / "map_AC240_gain.json"
    for folder in ["bench", "bench_v0", "bench_c1_v1", "bench_c1_v2", "bench_c3_old",
                   "bench_c3_v1", "bench_c3_v2"]:
        for f in sorted((RES / folder).glob("c[0-9][0-9]_*_*.json")):
            cond, method = f.stem.rsplit("_", 1)
            if method == "c5":
                continue
            yield cond, f"{folder}/{method}", f


def build_blocks():
    blocks = defaultdict(lambda: dict(lines=[], err=[]))
    for sample, source, f in run_files():
        r = json.loads(f.read_text())
        # the twin-default runs did not save their calibration: AC240's is the same in every
        # saved run (drive -> A0 5.177e-7 m/V, setpoint 5.45e-8 m/V, k, Q, f0)
        inst = Inst(r.get("instrument") or AC240)
        p, sc = r["params"], r["scan"]
        pixel = sc["scan_size"] / sc["points"]
        tip = core.tip_array(pixel, p["tip_radius"], p["half_angle"], p.get("tip_shape", "sphere"))
        prev_key = None
        for d in r["lines"]:
            ap = d["applied"]
            A0 = ap["drive_amp"] * inst.m_per_drive_volt
            A_sp = d.get("setpoint") or ap["setpoint_ac"] * inst.amp_invols
            key = (sample, round(A0 / NM, 1), round(A_sp / A0, 3), round(float(ap["gain"]), 1),
                   round(float(ap.get("scan_rate") or sc["scan_rate"]), 2))
            settled = key == prev_key          # first line after a change carries a transient
            prev_key = key
            o = quality.line_observables(d, A0, A_sp)
            o["settled"] = settled
            b = blocks[key]
            b["lines"].append(o)
            b["err"].append(truth_error(d, pixel, tip))
            b.update(source=source, inst=inst, points=sc["points"], params=p)
    rows = []
    for key, b in blocks.items():
        sample, A0n, r, gain, rate = key
        obs = quality.block_observables(b["lines"])
        e = np.concatenate(b["err"])
        ft = features.features(b["inst"], A0n * NM, r, gain, rate, b["points"])
        rows.append(dict(sample=sample, source=b["source"], A0_nm=A0n, r=r, gain=gain, rate=rate,
                         n_lines=len(b["lines"]), **obs,
                         true_err_nm=float(np.sqrt(np.nanmean(e ** 2))) / NM,
                         **{k: v for k, v in ft.items() if k not in ("A0_nm", "r", "gain", "rate")},
                         profile=b["params"].get("profile"), depth_nm=b["params"]["depth"] / NM))
    return rows


def ablation(rows, fmax_max=20e-9):
    """Rank correlation and selection regret, within each sample, for every proxy variant.
    Only blocks in the force range Challenge 1 works in (peak <= 20 nN) are compared."""
    by = defaultdict(list)
    for r in rows:
        if r.get("fmax", np.inf) <= fmax_max:
            by[r["sample"]].append(r)
    res = {}
    for v in quality.VARIANTS:
        rhos, regrets = [], {1: [], 3: [], 10: []}
        for s, rs in by.items():
            ref = max(x["relief"] for x in rs)
            floor = quality.RELIEF_FLOOR * np.median([x["relief"] for x in rs])
            L = np.array([quality.loss(x, ref, v) if x["relief"] >= floor else np.inf for x in rs])
            T = np.array([x["true_err_nm"] for x in rs])
            F = np.array([x.get("fmax", np.inf) for x in rs]) / 1e-9
            if len(rs) >= 4:
                rhos.append(stats.spearmanr(L, T).statistic)
            for cap in regrets:
                ok = F <= cap
                if ok.sum() >= 3:
                    pick = np.argmin(np.where(ok, L, np.inf))
                    regrets[cap].append(T[pick] / T[ok].min() - 1)
        res[v] = dict(spearman_median=float(np.median(rhos)), spearman_min=float(np.min(rhos)),
                      n_samples=len(rhos),
                      **{f"regret_cap{c}_median": float(np.median(x)) for c, x in regrets.items() if x},
                      **{f"regret_cap{c}_max": float(np.max(x)) for c, x in regrets.items() if x},
                      **{f"regret_cap{c}_n": len(x) for c, x in regrets.items()})
    return res


LOSO_SETS = {"tr": ["tr"], "tr+amp": ["tr", "amp"], "tr+relief": ["tr", "relief"],
             "tr+relief+force": ["tr", "relief", "force"],
             "tr+amp+relief+force": ["tr", "amp", "relief", "force"],
             "tr+amp+parachute+relief+force": ["tr", "amp", "para", "relief", "force"]}


def loso(rows, fmax_max=20e-9):
    """Fitted proxies: regress log true error on log observables within each sample (sample
    means removed), leave one sample out, test ranking and regret on the held-out sample."""
    by = defaultdict(list)
    for r in rows:
        if r.get("fmax", np.inf) <= fmax_max:
            by[r["sample"]].append(r)

    def X(r, med, cols):
        f = {"tr": np.log(r["tr_rt"] / NM + 0.05), "amp": np.log(r["amp_rms"] / NM + 0.05),
             "para": r["parachute"], "relief": np.log(r["relief"] / med),
             "force": np.log(max(r["f99"], 0) / 1e-9 + 0.1)}
        return [f[c] for c in cols]

    def design(rs, cols):
        med = np.median([x["relief"] for x in rs])
        M = np.array([X(x, med, cols) for x in rs])
        y = np.log([x["true_err_nm"] for x in rs])
        return M - M.mean(0), y - y.mean(), M, y

    samples, out = sorted(by), {}
    for name, cols in LOSO_SETS.items():
        rhos, reg = [], {1: [], 3: [], 10: []}
        for hold in samples:
            parts = [design(by[s], cols) for s in samples if s != hold]
            beta = np.linalg.lstsq(np.vstack([p[0] for p in parts]),
                                   np.concatenate([p[1] for p in parts]), rcond=None)[0]
            _, _, M, y = design(by[hold], cols)
            pred, T = M @ beta, np.exp(y)
            if len(T) >= 4:
                rhos.append(stats.spearmanr(pred, T).statistic)
            F = np.array([x["fmax"] for x in by[hold]]) / 1e-9
            for cap in reg:
                ok = F <= cap
                if ok.sum() >= 3:
                    k = np.argmin(np.where(ok, pred, np.inf))
                    reg[cap].append(T[k] / T[ok].min() - 1)
        out[name] = dict(spearman_median=float(np.median(rhos)), spearman_min=float(np.min(rhos)),
                         **{f"regret_cap{c}_median": float(np.median(x)) for c, x in reg.items()},
                         **{f"regret_cap{c}_max": float(np.max(x)) for c, x in reg.items()})
    return out


def violations():
    out = []
    for f in sorted((RES / "bench").glob("c[0-9][0-9]_*_c1.json")):
        r = json.loads(f.read_text())
        cap, L = r["f_max"], r["tuning_lines"]
        for i, s in enumerate(L):
            if s["fmax"] <= cap:
                continue
            p = L[i - 1] if i else None
            change = [k for k in ("A0", "r", "gain", "rate") if p and abs(s[k] - p[k]) > 1e-12]
            if not change:
                cause = "repeat of a setting already over the cap" if p and p["fmax"] > cap else \
                    "re-measure (no change)"
            elif change == ["gain"] and s["gain"] > p["gain"]:
                cause = "gain step up"
            elif change == ["gain"]:
                cause = "settling after a gain cut"
            elif change == ["r"] and s["r"] < p["r"]:
                cause = "setpoint step down"
            elif "A0" in change and s["A0"] > p["A0"]:
                cause = "new, larger amplitude rung"
            else:
                cause = "drive transition (goto)"
            out.append(dict(sample=f.stem.rsplit("_", 1)[0], cap_nN=cap / 1e-9, line=i,
                            A0_nm=s["A0"] / NM, r=s["r"], gain=s["gain"], fmax_nN=s["fmax"] / 1e-9,
                            f99_nN=s["f99"] / 1e-9, prev_fmax_nN=p["fmax"] / 1e-9 if p else None,
                            prev_frac_of_cap=p["fmax"] / cap if p else None,
                            change="+".join(change) or "none", cause=cause))
    return out


def force_model(rows):
    """Does the physics scale k A0 sqrt(1-r^2)/Q order the measured peak force (per sample)?"""
    by = defaultdict(list)
    for r in rows:
        if r.get("fmax") is not None and r["source"] != "bench/c2":
            by[r["sample"]].append(r)
    rhos = {s: float(stats.spearmanr([x["force_scale_nN"] for x in rs], [x["fmax"] for x in rs]).statistic)
            for s, rs in by.items() if len(rs) >= 5}
    return dict(per_sample_spearman=rhos, median=float(np.median(list(rhos.values()))))


def heatmaps(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = [r for r in rows if r["sample"] == "map_default" and r["source"] == "map"]
    A = sorted({r["A0_nm"] for r in m})
    R = sorted({r["r"] for r in m})
    grids = {}
    for key in ("fmax", "true_err_nm", "proxy_nm"):
        g = np.full((len(R), len(A)), np.nan)
        ref = max(x["relief"] for x in m)
        for r in m:
            v = r["fmax"] / 1e-9 if key == "fmax" else r[key] if key != "proxy_nm" else \
                quality.loss(r, ref) / NM
            g[R.index(r["r"]), A.index(r["A0_nm"])] = v
        grids[key] = g
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    titles = {"fmax": "peak force MaxForce (nN, log)", "true_err_nm": "true feedback error (nm)",
              "proxy_nm": f"observable loss '{quality.FROZEN}' (nm)"}
    for ax, (k, g) in zip(axs, grids.items()):
        data = np.log10(np.clip(g, 0.05, None)) if k == "fmax" else g
        im = ax.imshow(data, origin="lower", aspect="auto", cmap="magma" if k == "fmax" else "viridis")
        ax.set_xticks(range(len(A)), [f"{a:g}" for a in A], fontsize=7)
        ax.set_yticks(range(len(R)), [f"{r:g}" for r in R], fontsize=7)
        ax.set_xlabel("free amplitude A0 (nm)"); ax.set_ylabel("setpoint ratio r")
        ax.set_title(titles[k], fontsize=9)
        cb = fig.colorbar(im, ax=ax)
        if k == "fmax":
            cb.set_ticks([-1, 0, 1, 2], labels=["0.1", "1", "10", "100"])
        for i in range(len(R)):
            for j in range(len(A)):
                if np.isfinite(g[i, j]):
                    ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6,
                            color="w" if k != "fmax" else "c")
    fig.suptitle("Parameter response on the stiff/soft grating (AC240, gain 30, 1 Hz; map_AC240.json)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "heatmaps_A0_r.png", dpi=150)


def proxy_figure(rows, abl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = defaultdict(list)
    for r in rows:
        by[r["sample"]].append(r)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    cmap = plt.get_cmap("tab10")
    for i, (s, rs) in enumerate(sorted(by.items())):
        ref = max(x["relief"] for x in rs)
        axs[0].scatter([quality.loss(x, ref) / NM for x in rs], [x["true_err_nm"] for x in rs], s=10,
                       color=cmap(i % 10), label=s)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel(f"observable loss '{quality.FROZEN}' (nm)"); axs[0].set_ylabel("true feedback error (nm)")
    axs[0].legend(fontsize=6, frameon=False)
    names = list(abl)
    axs[1].barh(names, [abl[n]["spearman_median"] for n in names], color="#2c6fd6")
    axs[1].set_xlabel("median within-sample Spearman rho with true error")
    axs[1].set_xlim(0, 1)
    for j, n in enumerate(names):
        axs[1].text(0.02, j, f"regret@3nN {100*abl[n].get('regret_cap3_median', np.nan):.0f} % "
                    f"(max {100*abl[n].get('regret_cap3_max', np.nan):.0f} %)", va="center", fontsize=7, color="w")
    fig.tight_layout()
    fig.savefig(FIG / "proxy_validation.png", dpi=150)


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = build_blocks()
    save_csv(OUT / "blocks.csv", rows)
    abl = ablation(rows)
    lo = loso(rows)
    (OUT / "proxy_ablation.json").write_text(json.dumps(dict(variants=abl, fitted_loso=lo), indent=1))
    v = violations()
    save_csv(OUT / "violations.csv", v)
    fm = force_model(rows)
    (OUT / "force_model.json").write_text(json.dumps(fm, indent=1))
    heatmaps(rows)
    proxy_figure(rows, abl)
    print(len(rows), "blocks from", len({r["sample"] for r in rows}), "samples")
    for k, a in abl.items():
        print(f"{k:26s} rho med {a['spearman_median']:.2f} min {a['spearman_min']:.2f} | regret@1 "
              f"{a.get('regret_cap1_median', np.nan):.2f}/{a.get('regret_cap1_max', np.nan):.2f} @3 "
              f"{a.get('regret_cap3_median', np.nan):.2f}/{a.get('regret_cap3_max', np.nan):.2f} @10 "
              f"{a.get('regret_cap10_median', np.nan):.2f}/{a.get('regret_cap10_max', np.nan):.2f}")
    for k, a in lo.items():
        print(f"fitted {k:30s} LOSO rho med {a['spearman_median']:+.2f} min {a['spearman_min']:+.2f}"
              f" | regret@3 {a['regret_cap3_median']:.2f}/{a['regret_cap3_max']:.2f}")
    print("force scale vs fmax:", fm)
    from collections import Counter
    print("violations:", len(v), Counter(x["cause"] for x in v))
