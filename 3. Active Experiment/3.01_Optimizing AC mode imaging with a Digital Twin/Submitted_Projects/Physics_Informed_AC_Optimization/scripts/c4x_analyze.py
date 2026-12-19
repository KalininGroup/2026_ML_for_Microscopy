"""Challenge 4: tables and figures from the saved runs (results/c4x and, for the dev set's A and
default images, results/bench).  Scoring uses Truth offline only (core.image_score, stored in
each file as "score"); controllers never saw it.

    py -3.14 scripts/c4x_analyze.py   -> results/c4x/summary.md, summary.csv, figures/*.png

Acceptance and comparison rules (fixed before validation, 17 Dec ~10:00 EST).  The C4 algorithms
(afmac/c4x, InitConfig/StateConfig defaults, lambda 0.90) were frozen at 10:45 EST after the smoke
set (dev c01, c03, c04, c06) and before dev c00/c02/c05/c07, val and the blind set were run:
  * a final image "fails" if it crashed, if its peak MaxForce exceeds the internal 5 nN budget,
    or if any line shows the severe-instability signature (states OSC_SEVERE in the recorded
    log, or for A/default: line amplitude error x gain >= 2x the frame median with > 10 nN);
  * quality is the feedback error (Height vs tip-dilated Truth, nm RMS) and topography error;
    trace/retrace and amplitude error are secondary; the number of gain changes is reported;
  * comparisons are paired by condition (sign test over conditions; pixels are not replicates).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from afmac.c4x import features  # noqa: E402

C4 = ROOT / "results" / "c4x"
FIG = C4 / "figures"
SETS = ("smoke", "dev", "val", "blind", "repeat", "dynamic")
NN = 1e-9
ORDER = ("default", "A", "opfix30", "fixed", "B", "C", "D")


def load(p):
    return json.load(open(p, encoding="utf8"))


def gain_stats(gains):
    g = np.asarray(gains, float)
    d = np.diff(g)
    return dict(gain_first=float(g[0]), gain_last=float(g[-1]), gain_min=float(g.min()), gain_max=float(g.max()),
                gain_ups=int(np.sum(d > 1e-9)), gain_downs=int(np.sum(d < -1e-9)),
                gain_tv=float(np.sum(np.abs(d))))


def frame_amp(res, inst):
    """Instrument-side numbers of a final frame (amplitude error vs the applied setpoint)."""
    out = []
    for L in res["lines"]:
        a = L.get("applied") or {}
        sp = (a.get("setpoint_ac") or 0) * inst["amp_invols"]
        A0 = (a.get("drive_amp") or 0) * inst["m_per_drive_volt"]
        out.append(features.line_features(L, A0, sp, a.get("gain")))
    return out


def severe_lines(fs):
    a = np.array([f.get("a_demand") or np.nan for f in fs])
    fm = np.array([f.get("fmax") or 0 for f in fs])
    med = np.nanmedian(a)
    return int(np.sum((a >= 2 * med) & (fm > 10 * NN)))


def row_of(setn, cond, variant, res, inst, extra):
    s = res["score"]
    fs = frame_amp(res, inst)
    gains = [(L.get("applied") or {}).get("gain") for L in res["lines"]]
    rs = [(L.get("applied") or {}).get("setpoint_ac") for L in res["lines"]]
    amp = [f["amp_err"] for f in fs if f.get("amp_err")]
    log = res.get("control") or []
    sev = sum("OSC_SEVERE" in e.get("states", []) for e in log) if log else severe_lines(fs)
    r = dict(set=setn, cond=cond, variant=variant, probe=extra.get("probe"), rate=extra.get("rate"),
             fb_nm=s["feedback_err_nm"], fb_p99_nm=s["feedback_p99_nm"], topo_nm=s["topo_err_nm"],
             tr_nm=s["trace_retrace_nm"], fmax_nN=s["fmax_nN"], f99_nN=s["f99_nN"], fmed_nN=s["fmed_nN"],
             amp_err_pm=1e12 * float(np.sqrt(np.mean(np.square(amp)))) if amp else None,
             over_budget=s["fmax_nN"] > 5.0, n_spike5=int(sum(f.get("n_spike5") or 0 for f in fs)),
             severe_lines=sev, setpoint_changes=int(sum(1 for a, b in zip(rs, rs[1:]) if a and b and abs(a - b) > 1e-9)),
             decisions=(sum(e["decision"] != "hold" for e in log) if log else
                        sum(x.get("action", "hold") != "hold" for x in res.get("adaptive") or [])),
             frame_sim_s=s["scan_seconds"],
             frame_wall_s=s["wall_seconds"], **gain_stats([g for g in gains if g]), **extra.get("timing", {}))
    r["fails"] = bool(r["over_budget"] or sev > 0)
    return r


def collect():
    rows, crashes = [], []
    import benchmark as bm
    devnames = {c["name"] for c in bm.conditions(8)}
    for setn in SETS:
        d = C4 / setn
        if not d.exists():
            continue
        for p in sorted(d.glob("*.error.txt")):
            crashes.append((setn, p.stem))
        for p in sorted(d.glob("*.json")):
            name = p.stem
            base = name[:-3] if name.endswith("_r1") else name
            cond, kind = base.rsplit("_", 1)
            res = load(p)
            c = res.get("condition", {})
            ex = dict(probe=c.get("probe"), rate=c.get("scan_rate"))
            if kind == "M":
                inst = res["instrument"]
                t = res["timing"]
                ex["timing"] = dict(tuning_lines=t["tuning_lines"], tuning_sim_s=t["tuning_sim_s"],
                                    tuning_fmax_nN=t["tuning_fmax_nN"], prepare_wall_s=t["prepare_wall_s"],
                                    tuning_wall_s=t["tuning_wall_s"])
                for v, fr in res["finals"].items():
                    rows.append(row_of(setn, cond, v, fr, inst, ex))
                    rows[-1].update(init_A0_nm=res["choice"]["A0"] / 1e-9, init_r=res["choice"]["r"],
                                    init_gain=res["choice"]["gain"], init_gain_ok=res["choice"]["gain_ok"],
                                    init_stop=res["choice"]["stop"], init_ceiling=res["choice"]["ceiling_est"],
                                    ctl_cpu_s=fr.get("control_cpu_s"))
            elif kind in ("A", "default"):
                inst = res.get("instrument") or {}
                if kind == "A":
                    tl = res["tuning_lines"]
                    ex["timing"] = dict(tuning_lines=len(tl), tuning_sim_s=sum(1.0 / (t.get("rate") or 1) for t in tl),
                                        tuning_fmax_nN=max(t["fmax"] for t in tl) / NN)
                if not inst:
                    inst = {"amp_invols": 54.5e-9, "m_per_drive_volt": 5.18e-7}
                rows.append(row_of(setn, cond, kind, res, inst, ex))
        if setn in ("smoke", "dev"):                       # A and default for dev conditions: results/bench
            for cond in sorted({r["cond"] for r in rows if r["set"] == setn}):
                for kind, suf in (("A", "c4"), ("default", "default")):
                    q = ROOT / "results" / "bench" / f"{cond}_{suf}.json"
                    if q.exists() and cond in devnames:
                        res = load(q)
                        inst = res.get("instrument") or {"amp_invols": 54.5e-9, "m_per_drive_volt": 5.18e-7}
                        ex = dict(probe="AC240", rate=1.0)
                        if kind == "A":
                            tl = res["tuning_lines"]
                            ex["timing"] = dict(tuning_lines=len(tl), tuning_sim_s=float(len(tl)),
                                                tuning_fmax_nN=max(t["fmax"] for t in tl) / NN)
                        rows.append(row_of(setn, cond, kind, res, inst, ex))
    return rows, crashes


def paired(rows, a, b, metric, sets):
    by = {}
    for r in rows:
        if r["set"] in sets and r["variant"] in (a, b) and r.get(metric) is not None:
            by.setdefault(r["cond"], {})[r["variant"]] = r[metric]
    pairs = [(v[a], v[b]) for v in by.values() if a in v and b in v and v[a] and v[a] > 0]
    if not pairs:
        return None
    ratio = [y / x for x, y in pairs]
    better = sum(y < x for x, y in pairs)
    worse = sum(y > x for x, y in pairs)
    n = better + worse
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(better, worse) + 1)) / 2 ** n) if n else 1.0
    return dict(n=len(pairs), median_ratio=float(np.median(ratio)), lo=float(min(ratio)), hi=float(max(ratio)),
                lower_on=better, higher_on=worse, p=p)


def table(rows, sets, title):
    sub = [r for r in rows if r["set"] in sets]
    vs = [v for v in ORDER if any(r["variant"] == v for r in sub)]
    out = [f"## {title}", "", "| variant | n | fails | over 5 nN | severe lines | median fb nm | median topo nm | "
           "median tr nm | median amp err pm | median peak nN | worst peak nN | median gain changes | "
           "median tuning lines | max tuning peak nN |", "|" + "---|" * 14]
    for v in vs:
        rr = [r for r in sub if r["variant"] == v]
        med = lambda k: float(np.median([r[k] for r in rr if r.get(k) is not None])) if any(r.get(k) is not None for r in rr) else float("nan")   # noqa: E731
        out.append(f"| {v} | {len(rr)} | {sum(r['fails'] for r in rr)} | {sum(r['over_budget'] for r in rr)} | "
                   f"{sum(r['severe_lines'] for r in rr)} | {med('fb_nm'):.3f} | {med('topo_nm'):.3f} | {med('tr_nm'):.3f} | "
                   f"{med('amp_err_pm'):.0f} | {med('fmax_nN'):.2f} | {max(r['fmax_nN'] for r in rr):.1f} | "
                   f"{med('decisions'):.0f} | {med('tuning_lines'):.0f} | "
                   f"{max((r.get('tuning_fmax_nN') or 0) for r in rr):.1f} |")
    return out + [""]


def summarize(rows, crashes):
    L = ["# Challenge 4 results (generated by scripts/c4x_analyze.py)", ""]
    groups = [(("smoke", "dev"), "dev (smoke + dev; A and default from results/bench)"), (("val",), "val"),
              (("blind",), "blind"), (("smoke", "dev", "val", "blind"), "dev + val + blind"), (("repeat",), "repeat"),
              (("dynamic",), "dynamic (recovery and disturbance tests)")]
    for sets, title in groups:
        if any(r["set"] in sets for r in rows):
            L += table(rows, sets, title)
    L += ["## Paired comparisons (ratio = second / first, per condition; sign test)", "",
          "| pair | metric | sets | n | median ratio | range | second lower on | second higher on | p |",
          "|---|---|---|---|---|---|---|---|---|"]
    pairs = [("default", "A"), ("default", "opfix30"), ("opfix30", "fixed"), ("fixed", "B"), ("fixed", "C"),
             ("fixed", "D"), ("A", "B"), ("A", "fixed"), ("A", "D"), ("B", "C"), ("B", "D"), ("default", "B")]
    for a, b in pairs:
        for metric in ("fb_nm", "topo_nm", "tr_nm", "amp_err_pm", "fmax_nN", "decisions"):
            for sets, lab in ((("smoke", "dev", "val", "blind"), "all"), (("blind",), "blind")):
                x = paired(rows, a, b, metric, sets)
                if x:
                    L.append(f"| {a}->{b} | {metric} | {lab} | {x['n']} | {x['median_ratio']:.3f} | {x['lo']:.2f}-{x['hi']:.2f} | "
                             f"{x['lower_on']} | {x['higher_on']} | {x['p']:.3f} |")
    L += ["", "## Crashed runs", ""] + ([f"* {s}/{n}" for s, n in crashes] or ["none"])
    L += ["", "## Per frame", "", "| set | cond | variant | fb nm | topo nm | tr nm | amp pm | peak nN | f99 nN | "
          "gain first->last (min-max) | ups/downs | r changes | decisions | fails |", "|" + "---|" * 14]
    for r in sorted(rows, key=lambda r: (r["set"], r["cond"], ORDER.index(r["variant"].split("_")[0])
                                         if r["variant"].split("_")[0] in ORDER else 9, r["variant"])):
        L.append(f"| {r['set']} | {r['cond']} | {r['variant']} | {r['fb_nm']:.3f} | {r['topo_nm']:.3f} | {r['tr_nm']:.3f} | "
                 f"{(r['amp_err_pm'] or 0):.0f} | {r['fmax_nN']:.2f} | {r['f99_nN']:.2f} | {r['gain_first']:.1f}->{r['gain_last']:.1f} "
                 f"({r['gain_min']:.1f}-{r['gain_max']:.1f}) | {r['gain_ups']}/{r['gain_downs']} | {r['setpoint_changes']} | "
                 f"{r['decisions']} | {'FAIL' if r['fails'] else ''} |")
    (C4 / "summary.md").write_text("\n".join(L), encoding="utf8")
    keys = sorted({k for r in rows for k in r})
    with open(C4 / "summary.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    rows, crashes = collect()
    summarize(rows, crashes)
    try:
        import c4x_figures
        c4x_figures.make_all(rows)
    except ImportError:
        pass
    print(f"{len(rows)} frames, {len(crashes)} crashed runs -> {C4 / 'summary.md'}")


if __name__ == "__main__":
    main()
