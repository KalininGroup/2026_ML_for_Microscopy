"""The smaller figures quoted in the README text, each computed from the stored runs.

    python -m pdafas.side_numbers --results results_cv5 --exh results_exh --ppo-runs ppo_retrained/runs \
        --data ~/SEM-FASTGym/data/sem_fastgym_v1 --repo ~/SEM-FASTGym --out final

Writes side_numbers.md. The main tables come from pdafas.summarize and pdafas.exhaustive; this
file covers the sentences around them (stop-rule differences, images by starting distance,
classifier accuracy, synthesized probes, per-volume remarks, band response, step sizes).

The held-out accuracy of the jump classifiers needs the fitted models (results/models/*.pkl,
not kept in git). When they are present it is computed and saved next to them as
fold{k}_heldout_accuracy.json; when they are absent that saved file is read instead.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .exhaustive import load_ppo
from .features import DEFAULT
from .model import PROBE_SETS, load_table, training_set
from .physctrl import band_power


def load(folder, method):
    eps = {}
    for f in sorted(glob.glob(str(Path(folder) / "episodes" / f"{method}_fold*.csv"))):
        fold = int(re.search(r"_fold(\d+)\.csv$", f).group(1))
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = (r["volume_id"], int(r["start_iz"]), int(r["start_ix"]), int(r["start_iy"]))
                eps[key] = {"ok": int(r["success"]), "steps": int(r["steps"]), "outcome": r["outcome"], "fold": fold,
                            "d0": int(r["initial_distance"]), "d1": int(r["final_distance"])}
    return eps


def pct(x):
    return f"{100 * x:.1f}%"


def mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_cv5")
    ap.add_argument("--exh", default="results_exh")
    ap.add_argument("--ppo-runs", default="ppo_retrained/runs")
    ap.add_argument("--hybrid", default="results_fold0_hybrid")
    ap.add_argument("--data", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="final")
    a = ap.parse_args(argv)
    res, exh, out = Path(a.results), Path(a.exh), Path(a.out)
    tables = res / "tables_v2"
    plan = json.loads((Path(a.repo).expanduser() / "configs" / "folds_cv5.json").read_text())
    folds = {int(f["fold"]): f for f in plan["folds"]}
    fold_of = {v: k for k, f in folds.items() for v in f["val"]}
    vols = sorted(fold_of)
    band_of = {k: tuple(json.loads((res / "models" / f"fold{k}_band.json").read_text())["band"]) for k in folds}
    L = []

    ours64, hill64, cv64, rl64 = (load(res, m) for m in ("pd_phys", "phys_hill", "rl_cv", "rl"))
    ppo_all = load_ppo(a.ppo_runs, a.data)
    seeds = sorted(ppo_all)
    ppo0 = ppo_all[seeds[0]]

    # ---- 1. the two PPO evaluations on the 64-start sample
    L += [f"## PPO through our adapter vs the repository's own evaluation (64-start sample, seed {seeds[0]})", ""]
    pairs = Counter((cv64[k]["outcome"], ppo0[k]["outcome"]) for k in cv64)
    stop_both = sum(n for (x, y), n in pairs.items() if y in ("success", "wrong_stop"))
    stop_same = sum(1 for k in cv64 if ppo0[k]["outcome"] in ("success", "wrong_stop")
                    and cv64[k]["outcome"] == ppo0[k]["outcome"] and cv64[k]["steps"] == ppo0[k]["steps"])
    capped = sum(n for (x, y), n in pairs.items() if y == "truncated")
    left = [k for k in cv64 if ppo0[k]["outcome"] == "left_area"]
    L += [f"- runs: {len(cv64)}; adapter success {pct(mean([e['ok'] for e in cv64.values()]))}; "
          f"repository's rule on the same starts {pct(mean([ppo0[k]['ok'] for k in cv64]))}",
          f"- runs the repository ends with a STOP action: {stop_both}, of which identical outcome and image count in the adapter: {stop_same}",
          f"- runs the repository truncates at its step cap: {capped}, of which the adapter counts as success: {pairs[('success', 'truncated')]}",
          f"- runs that leave the lattice: {len(left)}; same outcome in the adapter: {sum(cv64[k]['outcome'] == 'left_area' for k in left)}; "
          f"adapter image count minus the repository's raw step count: "
          f"{sorted(set(cv64[k]['steps'] - ppo0[k]['steps'] + 1 for k in left))} (the +1 is already added by pdafas.exhaustive)",
          f"- every start point, all seeds: runs truncated at the repository's cap of 50 moves (counted as 50 images): "
          f"{pct(mean([mean([e['outcome'] == 'truncated' for e in ppo_all[s].values()]) for s in seeds]))}",
          f"- every start point, repository's rule: {pct(mean([e['ok'] for e in ppo0.values()]))}; "
          f"counting runs truncated on the optimum as well: {pct(mean([e['ok_lenient'] for e in ppo0.values()]))}", ""]

    # ---- 2. images on failed runs (64-start)
    L += ["## Images per run on failed runs (64-start sample)", "",
          f"- ours: {mean([e['steps'] for e in ours64.values() if not e['ok']]):.1f} "
          f"({sum(not e['ok'] for e in ours64.values())} runs); retrained PPO (adapter): "
          f"{mean([e['steps'] for e in cv64.values() if not e['ok']]):.1f} ({sum(not e['ok'] for e in cv64.values())} runs)", ""]

    # ---- 3. images by starting distance
    ours_all = load(exh, "pd_phys")
    L += ["## Mean images by starting distance", ""]
    if ours_all:
        for name, sel in (("one step away", lambda d: d == 1), ("ten or more steps away", lambda d: d >= 10)):
            ks = [k for k, e in ours_all.items() if sel(e["d0"]) and all(k in ppo_all[s] for s in seeds)]
            L.append(f"- every start, {name} ({len(ks)} runs): ours {mean([ours_all[k]['steps'] for k in ks]):.2f}, "
                     f"retrained PPO {mean([mean([ppo_all[s][k]['steps'] for s in seeds]) for k in ks]):.2f} (mean of seeds {seeds})")
    one = [e["steps"] for e in rl64.values() if e["d0"] == 1]
    L += [f"- 64-start sample, authors' bundle, one step away: {mean(one):.1f} images ({len(one)} runs, minimum {min(one)})", ""]

    # ---- 4. ending within one lattice step of the label
    L += ["## Runs that end within one lattice step of the label (runs that leave the lattice excluded)", ""]
    near = lambda eps: mean([e["outcome"] != "left_area" and e["d1"] <= 1 for e in eps.values()])
    L.append(f"- 64-start sample: ours {pct(near(ours64))}, retrained PPO (adapter) {pct(near(cv64))}")
    if ours_all:
        ppo_near = mean([mean([e["outcome"] != "left_area" and e["final_distance"] <= 1 for e in ppo_all[s].values()]) for s in seeds])
        L.append(f"- every start: ours {pct(near(ours_all))}, retrained PPO (repository's evaluation, mean of seeds {seeds}) {pct(ppo_near)}")
    L.append("")

    # ---- 5. probes inside the recorded lattice vs synthesized by the simulator
    half = {v: load_table(tables, v)[2] for v in vols}
    L += ["## Success by whether both focus probes are recorded images (64-start sample)", ""]
    for name, eps in (("ours", ours64), ("mid-band hill climb (uses no probes)", hill64), ("retrained PPO (uses no probes)", cv64)):
        g = defaultdict(list)
        for k, e in eps.items():
            g[abs(k[1]) <= half[k[0]][0] - 2].append(e["ok"])
        L.append(f"- {name}: both probes recorded {pct(mean(g[True]))} ({len(g[True])} starts); "
                 f"one probe synthesized {pct(mean(g[False]))} ({len(g[False])} starts)")
    L.append("")

    # ---- 5b. every start: starts whose probes are both recorded images; runs where both methods succeed
    if ours_all:
        L += [f"## Every start: by probe type, and where both methods succeed (PPO = mean of seeds {seeds})", ""]
        shared = [k for k in ours_all if all(k in ppo_all[s] for s in seeds)]
        for name, want in (("both probes recorded", True), ("one probe synthesized", False)):
            ks = [k for k in shared if (abs(k[1]) <= half[k[0]][0] - 2) == want]
            L.append(f"- {name} ({len(ks)} starts): ours {pct(mean([ours_all[k]['ok'] for k in ks]))} in "
                     f"{mean([ours_all[k]['steps'] for k in ks]):.1f} images; retrained PPO "
                     f"{pct(mean([mean([ppo_all[s][k]['ok'] for s in seeds]) for k in ks]))} in "
                     f"{mean([mean([ppo_all[s][k]['steps'] for s in seeds]) for k in ks]):.1f} images")
        hill_all = load(exh, "phys_hill")
        if hill_all:
            g = defaultdict(list)
            for k, e in hill_all.items():
                g[abs(k[1]) <= half[k[0]][0] - 2].append(e["ok"])
            L.append(f"- mid-band hill climb (uses no probes): both probes recorded {pct(mean(g[True]))}; one probe synthesized {pct(mean(g[False]))}")
        both = []
        for s_ in seeds:
            ks = [k for k in shared if ours_all[k]["ok"] and ppo_all[s_][k]["ok"]]
            both.append((len(ks), mean([ours_all[k]["steps"] for k in ks]), mean([ppo_all[s_][k]["steps"] for k in ks])))
        n, ia, ib = (mean([b[i] for b in both]) for i in range(3))
        fa = mean([e["steps"] for e in ours_all.values() if not e["ok"]])
        fb = mean([mean([ppo_all[s_][k]["steps"] for k in shared if not ppo_all[s_][k]["ok"]]) for s_ in seeds])
        L += [f"- runs where both succeed (mean over seeds: {n:.0f} runs): ours {ia:.1f} images, PPO {ib:.1f} ({100 * (ia / ib - 1):+.0f}%)",
              f"- images on failed runs: ours {fa:.1f}, PPO {fb:.1f}", ""]

    # ---- 6. per-volume remarks (every start)
    if ours_all:
        va, vb = defaultdict(list), defaultdict(list)
        for k, e in ours_all.items():
            va[k[0]].append(e["ok"])
            vb[k[0]].append(mean([ppo_all[s][k]["ok"] for s in seeds]))
        A = {v: mean(va[v]) for v in vols}
        B = {v: mean(vb[v]) for v in vols}
        lo_a, lo_b = {v for v in vols if A[v] < 0.6}, {v for v in vols if B[v] < 0.6}
        L += [f"## Per volume, every start (PPO = mean of seeds {seeds})", "",
              f"- below 60%: ours {len(lo_a)} ({', '.join(sorted(lo_a))}); PPO {len(lo_b)} ({', '.join(sorted(lo_b))}); "
              f"shared {len(lo_a & lo_b)} ({', '.join(sorted(lo_a & lo_b))})",
              "- PPO on the volumes named in the README: " +
              ", ".join(f"{v} {pct(B[v])}" for v in ("vol_10", "vol_12", "vol_13", "vol_25", "vol_35")),
              "- ours on the same volumes: " +
              ", ".join(f"{v} {pct(A[v])}" for v in ("vol_10", "vol_12", "vol_13", "vol_25", "vol_35")), ""]

    # ---- 7. is the label the maximum of the band its fold selected?
    L += ["## Label vs the maximum of the band selected for the volume's fold (held-out volumes)", ""]
    miss, resp, margin = [], [], []
    for v in vols:
        lut, F, h = load_table(tables, v)
        rec = [o for o in lut if all(abs(o[i]) <= h[i] for i in range(3))]
        S = {o: band_power(F[lut[o]], band_of[fold_of[v]]) for o in rec}
        best = max(rec, key=S.get)
        if best != (0, 0, 0):
            miss.append(f"{v} (bands [{band_of[fold_of[v]][0]},{band_of[fold_of[v]][1]}), maximum at {best}, +{S[best] - S[(0, 0, 0)]:.4f})")
        S36 = {o: band_power(F[lut[o]], (3, 6)) for o in rec}                 # bands 3-5, the same for every volume
        margin.append(S36[(0, 0, 0)] - max(x for o, x in S36.items() if o != (0, 0, 0)))
        G = np.array([F[lut[o]].reshape(DEFAULT.n_angles, DEFAULT.n_bands).mean(0) for o in rec])
        resp.append(G.max(0) - G.min(0))
    mg = np.sort(np.array(margin))
    L += [f"- label is the maximum in {len(vols) - len(miss)} of {len(vols)} volumes; not in: " + "; ".join(miss),
          f"- bands 3-5, label minus the best other setting (natural-log units): negative in {int((mg < 0).sum())} volumes "
          f"({', '.join(f'{x:.4f}' for x in mg[mg < 0])}); among the other {int((mg > 0).sum())}: smallest {mg[mg > 0].min():.4f}, "
          f"below 0.03 in {int(((mg > 0) & (mg < 0.03)).sum())}, median {np.median(mg[mg > 0]):.3f}", "",
          "## Response of each radial band to the settings of one volume (max minus min of mean log power; median over volumes)", "",
          "- bands 0 to 7: " + ", ".join(f"{x:.2f}" for x in np.median(np.array(resp), 0)), ""]

    # ---- 8. lattice step against the authors' magnification law
    pv = out / "physics_per_volume.csv"
    if pv.is_file():
        rows = [r for r in csv.DictReader(open(pv)) if r["step_over_law_stig"]]
        ratio = sorted(((max(float(r["step_over_law_focus"]), float(r["step_over_law_stig"])), r["volume_id"]) for r in rows), reverse=True)
        L += ["## Lattice step over the step of the authors' magnification law (larger of focus and stigmator)", "",
              "- " + ", ".join(f"{v} {x:.2f}" for x, v in ratio[:4]) + f" ... ({len(rows)} volumes with a recorded magnification)", ""]

    # ---- 9. held-out accuracy of the jump classifiers
    L += ["## Jump classifiers on held-out volumes (every recorded setting with both probes available)", ""]
    accs = []
    for k in sorted(folds):
        pkl, cache = res / "models" / f"fold{k}_z.pkl", res / "models" / f"fold{k}_heldout_accuracy.json"
        if pkl.is_file():
            b = pickle.loads(pkl.read_bytes())
            X, Y = training_set(tables, sorted(folds[k]["val"]), PROBE_SETS["z"])
            P = np.stack([m.predict(X) for m in b["models"]], 1)
            acc = {"n": int(len(X)), "exact": (P == Y).mean(0).tolist(), "within1": (np.abs(P - Y) <= 1).mean(0).tolist(),
                   "all_three_exact": float((P == Y).all(1).mean()), "both_stig_exact": float((P[:, 1:] == Y[:, 1:]).all(1).mean())}
            # settings whose two focus probes are both recorded images, against those with one synthesized probe
            hz = np.concatenate([np.full(len(training_set(tables, [v], PROBE_SETS["z"])[1]), half[v][0]) for v in sorted(folds[k]["val"])])
            inner = np.abs(Y[:, 0]) <= hz - 2
            for name, m in (("recorded", inner), ("synthesized", ~inner)):
                acc[f"n_{name}"] = int(m.sum())
                acc[f"exact_{name}"] = (P[m] == Y[m]).mean(0).tolist()
                acc[f"within1_{name}"] = (np.abs(P[m] - Y[m]) <= 1).mean(0).tolist()
            # what the fitted classifiers rely on: remove the variation across direction (test time only)
            na, nb = DEFAULT.n_angles, DEFAULT.n_bands
            B = X.reshape(len(X), 3, na, nb)                    # blocks: current-spectrum shape, ratio to +2, ratio to -2
            flat = np.broadcast_to(B.mean(2, keepdims=True), B.shape)
            for name, blocks in (("ratios_angle_averaged", (1, 2)), ("shape_angle_averaged", (0,)), ("all_angle_averaged", (0, 1, 2))):
                Z = B.copy()
                for j in blocks:
                    Z[:, j] = flat[:, j]
                Pz = np.stack([m.predict(Z.reshape(len(X), -1)) for m in b["models"]], 1)
                acc[f"exact_{name}"] = (Pz == Y).mean(0).tolist()
            acc["chance_majority"] = [float(np.max(np.bincount(Y[:, i] - Y[:, i].min())) / len(Y)) for i in range(3)]
            cache.write_text(json.dumps(acc, indent=2))
        elif cache.is_file() and "exact_all_angle_averaged" in json.loads(cache.read_text()):
            acc = json.loads(cache.read_text())
        else:
            L.append(f"- fold {k}: no fitted model and no up-to-date saved accuracy file")
            continue
        accs.append(acc)
        L.append(f"- fold {k} ({acc['n']} settings): exact focus/stigX/stigY {pct(acc['exact'][0])} / {pct(acc['exact'][1])} / {pct(acc['exact'][2])}; "
                 f"focus within one step {pct(acc['within1'][0])}; all three exact {pct(acc['all_three_exact'])}")
    if accs:
        rng = lambda v: f"{100 * min(v):.1f}-{100 * max(v):.1f}%"
        L.append(f"- ranges over folds: focus within one step {rng([x['within1'][0] for x in accs])}; "
                 f"stigX exact {rng([x['exact'][1] for x in accs])}; stigY exact {rng([x['exact'][2] for x in accs])}; "
                 f"all three exact {rng([x['all_three_exact'] for x in accs])}")
        w = np.array([x["n"] for x in accs], float)
        pool = lambda key: (np.array([x[key] for x in accs]) * w[:, None]).sum(0) / w.sum()
        tri = lambda v: " / ".join(f"{100 * x:.1f}%" for x in v)
        wr, ws = (np.array([x[f"n_{n}"] for x in accs], float) for n in ("recorded", "synthesized"))
        pr = (np.array([x["exact_recorded"] for x in accs]) * wr[:, None]).sum(0) / wr.sum()
        ps = (np.array([x["exact_synthesized"] for x in accs]) * ws[:, None]).sum(0) / ws.sum()
        L += ["", "Pooled over folds, exact focus / stigX / stigY:", "",
              f"- settings with both probes recorded ({int(wr.sum())}): {tri(pr)}; with one probe synthesized ({int(ws.sum())}): {tri(ps)}",
              f"- all features: {tri(pool('exact'))}",
              f"- direction-dependence removed from the two probe ratios: {tri(pool('exact_ratios_angle_averaged'))}",
              f"- direction-dependence removed from the current spectrum's shape: {tri(pool('exact_shape_angle_averaged'))}",
              f"- removed from both: {tri(pool('exact_all_angle_averaged'))}",
              f"- always guessing the most frequent class: {tri(pool('chance_majority'))}"]
    L.append("")

    # ---- 10. jump then PPO (fold 0, authors' bundle)
    hyb = Path(a.hybrid)
    if (hyb / "episodes").is_dir():
        h1, h2 = load(hyb, "pd_rl"), load(hyb, "rl")
        if h1 and h2:
            per_vol = Counter(k[0] for k in h1)
            L += ["## Jump, then the authors' PPO bundle (fold 0)", "",
                  f"- jump then PPO: {pct(mean([e['ok'] for e in h1.values()]))} in {mean([e['steps'] for e in h1.values()]):.1f} images; "
                  f"PPO alone: {pct(mean([e['ok'] for e in h2.values()]))} in {mean([e['steps'] for e in h2.values()]):.1f} images; "
                  f"{len(h1)} runs, {sorted(set(per_vol.values()))} starts per volume", ""]

    out.mkdir(parents=True, exist_ok=True)
    (out / "side_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
