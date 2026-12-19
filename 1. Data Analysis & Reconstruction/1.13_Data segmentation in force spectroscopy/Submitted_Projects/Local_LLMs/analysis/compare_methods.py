"""Run every segmentation method of the project on ONE scan and compare them.

    python analysis/compare_methods.py <scan.nhf> [--out <folder>] [--k K] [--no-backward] [--no-fibres]

* Works on any Nanosurf WaveMode NMA .nhf file: pixel count, samples per curve, tapping frequency and probe settings are read
  from the file (analyze_scan.features). The force curves are processed once and cached (analysis/cache/compare/),
  so a second run on the same file takes seconds.
* 11 phase methods and 4 fibre methods (see methods.py). Number of phases: --k, or the GMM silhouette estimate.
* Without --no-backward, every method also runs on the backward scan, an independent repeat of the same area:
  forward/backward agreement is the main check that a map is real and not noise.

Writes to the output folder (default agent_runs/<file>/compare/):
  phase_methods.png          topography + the 11 phase maps (forward), with each method's scores
  phase_methods_backward.png the same for the backward scan
  agreement.png              pairwise agreement of the methods (ARI) and their scores as bars
  consensus.png              majority vote of the two-class methods and the pixels they disagree on
  fibre_methods.png          the 4 fibre maps on the topography (whole image and a zoom)
  phase_comparison.csv       one row per method: classes, area of each class, forward/backward ARI, agreement with the others, time
  fibre_comparison.csv       one row per fibre method: fibre %, forward/backward Dice, stiffness/dissipation ratios, notes
  summary.json               everything above, plus scan settings
  maps_forward.npz           all maps (and maps_backward.npz)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_scan as AS  # noqa: E402
import methods as M  # noqa: E402

CACHE = os.path.join(HERE, "cache", "compare")
TWO_CLASS = [m for m in M.PHASE_METHODS if m != "HDBSCAN"]          # HDBSCAN picks its own number of classes
COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


# ------------------------------------------------------------------------------------------------ features, cached
def load_features(path, direction):
    st = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{direction}|v2".encode()).hexdigest()[:10]
    f = os.path.join(CACHE, f"{os.path.splitext(os.path.basename(path))[0]}_{direction}_{key}.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        ft = {k: z[k] for k in z.files if k != "_meta"}; ft["_meta"] = z["_meta"].item(); return ft, True
    ft = AS.features(path, direction, extra=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(f, **{k: v for k, v in ft.items() if k != "_meta"}, _meta=np.array(ft["_meta"], dtype=object))
    return ft, False


# ------------------------------------------------------------------------------------------------ figures
def _cmap(k):
    from matplotlib.colors import ListedColormap
    return ListedColormap((COLS * 2)[:max(k, 2)])


def fig_phase(out, name, topo, labels, rows, ext, title):
    import matplotlib.pyplot as plt
    n = len(M.PHASE_METHODS) + 1; ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.3 * nrow))
    ax = ax.ravel(); lo, hi = np.percentile(topo, [1, 99])
    ax[0].imshow(topo, origin="lower", extent=ext, cmap="afmhot", vmin=lo, vmax=hi); ax[0].set_title("topography (nm)", fontsize=9)
    for a, m in zip(ax[1:], M.PHASE_METHODS):
        lab = labels[m]; k = int(lab.max()) + 1; r = rows[m]
        a.imshow(lab, origin="lower", extent=ext, cmap=_cmap(k), vmin=-.5, vmax=max(k, 2) - .5, interpolation="nearest")
        s = f"{m}\nk={k}, class 0 = {100 * (lab == 0).mean():.0f}%"
        if r.get("fwd_bwd_ARI") is not None:
            s += f", fwd/bwd {r['fwd_bwd_ARI']:.2f}"
        s += f", vs others {r['ARI_vs_consensus']:.2f}"
        a.set_title(s, fontsize=8.5)
    for a in ax[n:]:
        a.axis("off")
    for a in ax[:n]:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title + "\nclass 0 (blue) = lowest adhesion; fwd/bwd = agreement with the backward scan (ARI, 1 = identical); "
                 "vs others = agreement with the majority of the other two-class methods", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=80); plt.close(fig)


def fig_agreement(out, labels, table, title):
    import matplotlib.pyplot as plt
    ms = M.PHASE_METHODS; A = np.array([[M.ari(labels[a], labels[b], 5) for b in ms] for a in ms])
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    im = ax[0].imshow(A, vmin=0, vmax=1, cmap="viridis")
    ax[0].set_xticks(range(len(ms))); ax[0].set_xticklabels(ms, rotation=45, ha="right", fontsize=8)
    ax[0].set_yticks(range(len(ms))); ax[0].set_yticklabels(ms, fontsize=8)
    for i in range(len(ms)):
        for j in range(len(ms)):
            ax[0].text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if A[i, j] < .6 else "k")
    plt.colorbar(im, ax=ax[0], fraction=.046, label="ARI"); ax[0].set_title("pairwise agreement (forward scan)")
    y = np.arange(len(ms)); h = 0.38
    ax[1].barh(y - h / 2, [table[m]["ARI_vs_consensus"] for m in ms], h, label="agreement with the other methods")
    fb = [table[m].get("fwd_bwd_ARI") for m in ms]
    if fb[0] is not None:
        ax[1].barh(y + h / 2, fb, h, label="forward vs backward scan")
    ax[1].set_yticks(y); ax[1].set_yticklabels(ms, fontsize=8); ax[1].invert_yaxis(); ax[1].set_xlim(0, 1)
    ax[1].axvline(0.8, color="0.5", ls=":", lw=1); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8); ax[1].set_xlabel("ARI")
    ax[1].set_title("scores (dotted line: 0.8 = good)")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(out, "agreement.png"), dpi=80); plt.close(fig)
    return A


def fig_consensus(out, topo, vote, ndis, n_methods, ext, title):
    import matplotlib.pyplot as plt
    k = int(vote.max()) + 1; lo, hi = np.percentile(topo, [1, 99])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    ax[0].imshow(topo, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi); ax[0].set_title("topography")
    ax[1].imshow(vote, origin="lower", extent=ext, cmap=_cmap(k), vmin=-.5, vmax=max(k, 2) - .5, interpolation="nearest")
    ax[1].set_title(f"majority vote of {n_methods} two-class methods\n" + ", ".join(f"class {c}: {100 * (vote == c).mean():.1f}%" for c in range(k)))
    ov = np.zeros(topo.shape + (4,)); ov[ndis >= 2] = [0.9, 0, 0, 0.9]
    ax[2].imshow(topo, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi); ax[2].imshow(ov, origin="lower", extent=ext, interpolation="nearest")
    ax[2].set_title(f"uncertain (red, 2 or more methods disagree): {100 * (ndis >= 2).mean():.1f}% of image")
    for a in ax:
        a.set_xlabel("µm")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(out, "consensus.png"), dpi=80); plt.close(fig)


def fig_fibres(out, topo, fib, ftab, ext, title):
    import matplotlib.pyplot as plt
    ny, nx = topo.shape; c = min(ny, nx) // 2; h = max(32, min(ny, nx) // 5)
    crop = (slice(max(0, ny // 2 - h), ny // 2 + h), slice(max(0, nx // 2 - h), nx // 2 + h))
    fig, ax = plt.subplots(2, 5, figsize=(21, 8.8))
    for i, (sl, tag) in enumerate([((slice(None), slice(None)), "whole image"), (crop, "zoom (centre)")]):
        t = topo[sl]; lo, hi = np.percentile(t, [1, 99])
        ax[i, 0].imshow(t, cmap="afmhot", vmin=lo, vmax=hi, origin="lower"); ax[i, 0].set_title(f"topography, {tag}", fontsize=9)
        for a, m in zip(ax[i, 1:], M.FIBRE_METHODS):
            a.imshow(t, cmap="gray", vmin=lo, vmax=hi, origin="lower")
            mk = fib[m]["mask"]; r = ftab[m]
            if mk is not None:
                a.imshow(np.ma.masked_where(~mk[sl], mk[sl]), cmap="autumn", alpha=.6, interpolation="nearest", origin="lower")
                s = f"{m}\nfibres {r['fibre_pct_of_region']:.1f}% of its matrix"
                if r.get("fwd_bwd_dice") is not None and np.isfinite(r["fwd_bwd_dice"]):
                    s += f", fwd/bwd Dice {r['fwd_bwd_dice']:.2f}"
            else:
                s = f"{m}\n{r['note']}"
            a.set_title(s, fontsize=8.5)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title + "  (fibres in red)", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(out, "fibre_methods.png"), dpi=80); plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def compare(path, out, k=None, backward=True, fibres=True, log=print):
    t_all = time.time(); os.makedirs(out, exist_ok=True)
    dirs = ["forward"] + (["backward"] if backward else [])
    FT, PH, FB = {}, {}, {}
    for d in dirs:
        t0 = time.time(); ft, cached = load_features(path, d)
        if d == "backward" and "backward" not in ft["_meta"]["directions"]:
            break
        FT[d] = ft; log(f"{d}: features {'from cache' if cached else 'computed'} in {time.time() - t0:.0f} s")
    dirs = list(FT)
    meta = FT["forward"]["_meta"]
    ks = AS.choose_k({kk: v for kk, v in FT["forward"].items() if not kk.startswith("_")})
    k_sil = max(ks, key=lambda q: ks[q]["silhouette"]); k_use = int(k or k_sil)
    log(f"silhouette by k: {', '.join(f'{q}: {v['silhouette']:.2f}' for q, v in ks.items())} -> k = {k_use}" + (" (set by --k)" if k else ""))
    for d in dirs:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            PH[d] = M.all_phase_methods(FT[d], k_use)
            if fibres:
                FB[d] = M.all_fibre_methods(FT[d], PH[d], meta)
        log(f"{d}: all methods in {time.time() - t0:.0f} s")

    L = PH["forward"]["labels"]; ftl = PH["forward"]["seg"]["ft"]; topo = FT["forward"]["topo"]
    vote, ndis, _ = M.consensus(L, TWO_CLASS)
    table = {}
    for m in M.PHASE_METHODS:
        lab = L[m]; others = [o for o in TWO_CLASS if o != m]
        loo, _, _ = M.consensus(L, others, ref="GMM + MRF" if m != "GMM + MRF" else "GMM + mode filter")
        r = dict(method=m, n_classes=int(lab.max()) + 1,
                 class_area_pct=[round(100 * float((lab == c).mean()), 2) for c in range(int(lab.max()) + 1)],
                 ARI_vs_consensus=round(M.ari(lab, loo), 3), fragmentation_pct=round(M.fragmentation(lab), 2),
                 seconds=round(sum(PH[d]["seconds"][m] for d in dirs), 2))
        if "backward" in PH:
            r["fwd_bwd_ARI"] = round(M.ari(lab, PH["backward"]["labels"][m]), 3)
        for f in ["k_eff", "E_diss", "F_adh"]:
            v = [float(np.median(ftl[f][lab == c])) for c in range(int(lab.max()) + 1) if (lab == c).any()]
            r[f"{f}_ratio_class1_to_class0"] = round(v[1] / v[0], 3) if len(v) > 1 and v[0] != 0 else None
        table[m] = r

    ftab = {}
    if fibres:
        ref = PH["forward"]["seg"]["ft"]
        for m in M.FIBRE_METHODS:
            e = FB["forward"][m]; mk = e["mask"]; r = dict(method=m, note=e.get("note"), seconds=round(sum(FB[d][m]["seconds"] for d in dirs), 2))
            if mk is not None:
                reg = e["region"] if e["region"] is not None else np.ones(mk.shape, bool)
                near = M.ndi.binary_dilation(mk, iterations=4) & ~mk & reg
                ratio = (lambda f: round(float(np.median(ref[f][mk]) / np.median(ref[f][near])), 3) if mk.sum() > 20 and near.sum() > 20 else None)
                r.update(fibre_pct_of_region=round(100 * float(mk.sum()) / max(int(reg.sum()), 1), 2), fibre_pct_of_image=round(100 * float(mk.mean()), 2),
                         k_eff_ratio_fibre_to_surroundings=ratio("k_eff"), E_diss_ratio_fibre_to_surroundings=ratio("E_diss"))
                if "backward" in FB and FB["backward"][m]["mask"] is not None:
                    r["fwd_bwd_dice"] = round(M.dice_tol(mk, FB["backward"][m]["mask"]), 3)
            ftab[m] = r

    ext = [0, meta["scan_um"][0], 0, meta["scan_um"][1]]
    title = f"{meta['file']}  ({meta['scan_um'][0]:g} µm, {meta['nx']} x {meta['ny']} px, {meta['pixel_nm']:.1f} nm/px, {meta['tapping_hz'] / 1000:g} kHz)"
    import matplotlib
    matplotlib.use("Agg")
    fig_phase(out, "phase_methods.png", topo, L, table, ext, title + ", forward scan")
    if "backward" in PH:
        fig_phase(out, "phase_methods_backward.png", FT["backward"]["topo"], PH["backward"]["labels"], table, ext, title + ", backward scan")
    A = fig_agreement(out, L, table, title)
    fig_consensus(out, topo, vote, ndis, len(TWO_CLASS), ext, title)
    if fibres:
        fig_fibres(out, topo, FB["forward"], ftab, ext, title)

    import csv
    with open(os.path.join(out, "phase_comparison.csv"), "w", newline="", encoding="utf-8") as fh:
        keys = list(next(iter(table.values())).keys()); w = csv.DictWriter(fh, keys); w.writeheader()
        for r in table.values():
            w.writerow({kk: (";".join(map(str, v)) if isinstance(v, list) else v) for kk, v in r.items()})
    if fibres:
        with open(os.path.join(out, "fibre_comparison.csv"), "w", newline="", encoding="utf-8") as fh:
            keys = sorted({kk for r in ftab.values() for kk in r}, key=lambda s: (s != "method", s)); w = csv.DictWriter(fh, keys); w.writeheader()
            for r in ftab.values():
                w.writerow(r)
    for d in dirs:
        maps = {f"phase__{M.PHASE_METHODS.index(m) + 1:02d}__{m}": PH[d]["labels"][m].astype(np.uint8) for m in M.PHASE_METHODS}
        if fibres:
            maps.update({f"fibre__{m}": FB[d][m]["mask"].astype(np.uint8) for m in M.FIBRE_METHODS if FB[d][m]["mask"] is not None})
        maps["topography_nm"] = FT[d]["topo"]
        np.savez_compressed(os.path.join(out, f"maps_{d}.npz"), **maps)

    # ranking: forward/backward agreement (or agreement with the others without a backward scan); one-class maps are trivially reproducible
    best = sorted([r for r in table.values() if r["n_classes"] > 1],
                  key=lambda r: -(r.get("fwd_bwd_ARI") if r.get("fwd_bwd_ARI") is not None else r["ARI_vs_consensus"]))
    meta_out = {kk: v for kk, v in meta.items()}
    summary = dict(tool="compare_methods.py", seconds=round(time.time() - t_all, 1), scan=meta_out,
                   number_of_phases=dict(silhouette_by_k={str(q): round(v["silhouette"], 3) for q, v in ks.items()},
                                         best_k_by_silhouette=int(k_sil), k_used=k_use,
                                         HDBSCAN_classes=int(L["HDBSCAN"].max()) + 1),
                   consensus=dict(methods=TWO_CLASS, class_area_pct=[round(100 * float((vote == c).mean()), 2) for c in range(int(vote.max()) + 1)],
                                  uncertain_pixels_pct=round(100 * float((ndis >= 2).mean()), 2)),
                   phase_methods=list(table.values()), fibre_methods=list(ftab.values()),
                   pairwise_ARI=dict(methods=M.PHASE_METHODS, matrix=np.round(A, 3).tolist()),
                   most_reproducible=[r["method"] for r in best[:3]],
                   notes=["ARI = adjusted Rand index: 1 identical maps, 0 chance agreement.",
                          "fwd_bwd_ARI compares the forward and backward scans (independent repeats): the main sign that a map is real.",
                          "ARI_vs_consensus compares a method with the majority vote of the other two-class methods.",
                          "k_eff and E_diss are uncalibrated; use the ratios.",
                          "Fibre methods were tuned on PS-LDPE (LDPE lamellae, 5 µm scans); on other samples treat their maps as candidates only."])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    return summary


def print_table(s, log=print):
    log(f"\n{'phase method':30s} {'k':>2s} {'class areas %':>18s} {'fwd/bwd':>8s} {'vs others':>9s} {'time s':>7s}")
    for r in s["phase_methods"]:
        fb = f"{r['fwd_bwd_ARI']:.2f}" if r.get("fwd_bwd_ARI") is not None else "-"
        log(f"{r['method']:30s} {r['n_classes']:2d} {'/'.join(f'{a:.0f}' for a in r['class_area_pct']):>18s} {fb:>8s} {r['ARI_vs_consensus']:9.2f} {r['seconds']:7.1f}")
    if s["fibre_methods"]:
        log(f"\n{'fibre method':30s} {'fibre %':>8s} {'fwd/bwd':>8s} {'k_eff ratio':>11s}  note")
        for r in s["fibre_methods"]:
            pct = f"{r['fibre_pct_of_region']:.1f}" if "fibre_pct_of_region" in r else "-"
            dc = f"{r['fwd_bwd_dice']:.2f}" if r.get("fwd_bwd_dice") is not None else "-"
            kr = f"{r['k_eff_ratio_fibre_to_surroundings']:.2f}" if r.get("k_eff_ratio_fibre_to_surroundings") is not None else "-"
            log(f"{r['method']:30s} {pct:>8s} {dc:>8s} {kr:>11s}  {r['note'] or ''}")
    log(f"\nconsensus: {s['consensus']['class_area_pct']} % per class, {s['consensus']['uncertain_pixels_pct']} % uncertain;"
        f" most reproducible: {', '.join(s['most_reproducible'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan"); ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=None, help="number of phases (default: GMM silhouette estimate)")
    ap.add_argument("--no-backward", action="store_true", help="forward scan only (about half the time, no reproducibility check)")
    ap.add_argument("--no-fibres", action="store_true", help="skip the four fibre methods")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(HERE), "agent_runs", os.path.splitext(os.path.basename(a.scan))[0], "compare")
    s = compare(a.scan, out, k=a.k, backward=not a.no_backward, fibres=not a.no_fibres)
    print_table(s)
    print(f"\nwritten to {out}  ({s['seconds']} s)")
