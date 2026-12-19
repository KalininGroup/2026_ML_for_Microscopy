"""Saved-data analysis of the original Challenge-3 algorithm A (results/bench/*_c3.json) and
the twin defaults (*_default.json).  Offline only.  Truth is read for SCORING only.

Writes results/c3x/offline/A_runs.csv and analysis.json.

  py -3.14 scripts/c3x_offline.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac import core  # noqa: E402
from afmac.c3x import features as F  # noqa: E402

NM, NN = 1e-9, 1e-9
OUT = ROOT / "results" / "c3x" / "offline"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def stages(T):
    """Split A's tuning lines into its stages from the settings sequence."""
    rate0 = T[0]["rate"]
    out = []
    for i, s in enumerate(T):
        if s["rate"] > rate0 * 1.001:
            out.append("speed")
        elif i > 0 and s["gain"] != T[i - 1]["gain"] and out and out[-1] in ("window", "confirm", "gain"):
            out.append("gain")
        elif out and out[-1] == "gain" and s["gain"] == T[i - 1]["gain"]:
            out.append("gain")
        else:
            out.append("window")
    return out


def spike_context(d, i_line, k, j):
    """Height slope in the scan direction around a pixel (rising edge = positive)."""
    h = np.asarray(d["lines"][i_line]["data"]["Height"][k], float)
    if k == "Retrace":
        h = h[::-1]
        j = h.size - 1 - j
    lo, hi = max(0, j - 3), min(h.size - 1, j + 1)
    return float((h[hi] - h[lo]) / max(hi - lo, 1))


def analyse(cond):
    d = load(ROOT / "results" / "bench" / f"{cond}_c3.json")
    dd = load(ROOT / "results" / "bench" / f"{cond}_default.json")
    ch, inst = d["choice"], d["instrument"]
    T = d["tuning_lines"]
    A0, r = ch["A0"], ch["r"]
    img = F.image_features(d["lines"], A0, A0 * r)
    # every non-attractive reading with its cause, using the r actually applied per line
    rs = {g["number"]: g["r"] for g in d["guard"]}
    where = []
    for i, ln in enumerate(d["lines"]):
        rr = rs.get(i - 1, r) if i else r
        _, w = F.classify_nonattractive(ln, A0, A0 * rr, run_start=(i == 0))
        where += [(i, *x) for x in w]
    # peak-force pixel and its surroundings
    Fm = np.array([[ln["data"]["MaxForce"][k] for k in core.DIRS] for ln in d["lines"]], float)
    i, kk, j = np.unravel_index(np.nanargmax(Fm), Fm.shape)
    k = core.DIRS[kk]
    ph = d["lines"][i]["data"]["Phase"][k][j]
    slope = spike_context(d, i, k, j)
    st = stages(T)
    sim_tune = sum(1.0 / s["rate"] for s in T)
    below9 = sum(1 for s in T if s["A0"] < 9e-9)
    # replay: remove A's window candidates below 9 nm; does the chosen A0 change?
    recs = [c for c in ch.get("candidates", [])]
    best_all = max(recs, key=lambda c: c["reserve"])["A0"] if recs else None
    rec9 = [c for c in recs if c["A0"] >= 9e-9]
    best9 = max(rec9, key=lambda c: c["reserve"])["A0"] if rec9 else None
    sc, scd = d["score"], dd["score"]
    row = dict(cond=cond, final_rate=d["final_rate"], frame_s=32 / d["final_rate"], frame_speedup=d["final_rate"],
               tuning_lines=len(T), tuning_sim_s=sim_tune, total_sim_s=sim_tune + 32 / d["final_rate"],
               total_sim_speedup=32.0 / (sim_tune + 32 / d["final_rate"]),
               wall_total_s=d["total_seconds"], wall_final_s=d["seconds"],
               wall_tune_s=sum(x["seconds"] for x in d["tuning_runs"]), wall_prepare_s=inst.get("seconds"),
               wall_default_s=dd["total_seconds"], wall_speedup=dd["total_seconds"] / d["total_seconds"],
               A0_nm=A0 / NM, r=r, gain=ch["gain"], gain_first_bad=ch.get("gain_first_bad"),
               att_frac=img["att_frac"], nonatt=img["nonatt"], lines_affected=img["lines_affected"],
               margin=img["margin"], **{f"cls_{c}": v for c, v in img["classes"].items()},
               fmax_nN=img["fmax_nN"], f99_nN=img["f99_nN"], fmed_nN=img["fmed_nN"], n_spike2=img["n_spike2"],
               n_spike6=img["n_spike6"], touch_frac=img["touch_frac"], att_low_force=img["att_low_force_frac"],
               peak_line=int(i), peak_dir=k, peak_px=int(j), peak_phase=float(ph), peak_slope_nm_px=slope / NM,
               feedback_nm=sc["feedback_err_nm"], feedback_default_nm=scd["feedback_err_nm"],
               topo_nm=sc["topo_err_nm"], tr_rt_nm=img["tr_rt_nm"], p2p_nm=img["p2p_nm"],
               tune_fmax_nN=max(s["fmax"] for s in T) / NN,
               tune_fmax_stage=st[int(np.argmax([s["fmax"] for s in T]))],
               tune_fmax_gain=T[int(np.argmax([s["fmax"] for s in T]))]["gain"],
               tune_lines_over_6nN=sum(1 for s in T if s["fmax"] > 6e-9),
               lines_below_9nm=below9, best_A0_nm=None if best_all is None else best_all / NM,
               best_A0_without_below9_nm=None if best9 is None else best9 / NM,
               stage_counts={s: st.count(s) for s in set(st)})
    return row, where, T, st


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conds = [p.stem[:-3] for p in sorted((ROOT / "results" / "bench").glob("c0*_c3.json"))]
    rows, detail = [], {}
    for c in conds:
        row, where, T, st = analyse(c)
        rows.append(row)
        detail[c] = dict(nonattractive=where[:60], tuning=[dict(i=i, stage=st[i], A0_nm=s["A0"] / NM, r=s["r"], gain=s["gain"],
                                                                rate=s["rate"], att_frac=s["att_frac"], fmax_nN=s["fmax"] / NN,
                                                                f99_nN=s["f99"] / NN, p2p_nm=s["height_p2p"] / NM,
                                                                tr_rt_nm=s["tr_rt"] / NM, lag1=s.get("lag1"),
                                                                amp_err=s.get("amp_err"))
                                                           for i, s in enumerate(T)])
    keys = [k for k in rows[0] if k != "stage_counts"]
    with open(OUT / "A_runs.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "analysis.json").write_text(json.dumps(dict(rows=rows, detail=detail), indent=1, default=float), encoding="utf8")
    for r in rows:
        print(f"{r['cond']:15s} rate {r['final_rate']:.2f} frame {r['frame_s']:5.1f}s  tune {r['tuning_lines']:2d} lines "
              f"{r['tuning_sim_s']:5.1f} sim-s  total-sim x{r['total_sim_speedup']:.2f}  wall {r['wall_total_s']:.0f}/{r['wall_default_s']:.0f}s  "
              f"att {100*r['att_frac']:.3f}% ({r['nonatt']}) fmax {r['fmax_nN']:.1f} f99 {r['f99_nN']:.2f}  "
              f"tune fmax {r['tune_fmax_nN']:.0f} nN [{r['tune_fmax_stage']} g {r['tune_fmax_gain']:.1f}]  "
              f"peak@L{r['peak_line']}{r['peak_dir'][0]}{r['peak_px']} ph {r['peak_phase']:.0f} slope {r['peak_slope_nm_px']:.2f}  "
              f"<9nm {r['lines_below_9nm']} A0 {r['best_A0_nm']:.2f}->{r['best_A0_without_below9_nm']:.2f}  {r['stage_counts']}")
    for c in conds:
        w = detail[c]["nonattractive"]
        if w:
            print(c, "non-attractive:", w[:14])


if __name__ == "__main__":
    main()
