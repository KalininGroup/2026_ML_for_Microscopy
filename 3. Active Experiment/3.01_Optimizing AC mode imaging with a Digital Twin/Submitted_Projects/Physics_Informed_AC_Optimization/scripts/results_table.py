"""Turn results/bench/*.json into the markdown tables of README.md (between the markers
<!-- RESULTS --> and <!-- /RESULTS -->).  Run:  py -3.14 scripts/results_table.py [--print]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bench"


def load():
    data = {}
    for f in sorted(OUT.glob("c*_*.json")):
        if f.stem == "conditions":
            continue
        cond, which = f.stem.rsplit("_", 1)
        data.setdefault(cond, {})[which] = json.loads(f.read_text())
    return data


def g(r, *keys, default=None):
    for k in keys:
        if r is None or k not in r or r[k] is None:
            return default
        r = r[k]
    return r


def fmt(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "**no**"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def describe(c):
    p = c["params"]
    s = p.get("profile", "?")
    return (f"{s}, {p['depth']*1e9:.0f} nm, rough {p['roughness_rms']*1e9:.1f} nm, "
            f"R {p['tip_radius']*1e9:.1f} nm")


def tables(data):
    out = []
    conds = [data[k] for k in sorted(data)]
    any_ = lambda c: next(iter(c.values()))
    # conditions
    out.append("Benchmark: 8 randomized conditions (seed 2026; profile, step height, roughness, "
               "modulus, tip radius drawn at random), AC240, 1 µm, 128 points × 32 lines, "
               "1 Hz unless the algorithm chooses otherwise. `default` = the twin's own AC set-up "
               "(auto-tune, centre phase, setpoint 0.8 V, gain 30). Feedback error = RMS of "
               "Height − tip-dilated Truth (what a perfect feedback loop would record with this "
               "tip), line offsets removed. Forces are the twin's MaxForce channel.\n")
    out.append("| cond | sample | F limit (C1) |\n|---|---|---|")
    for k in sorted(data):
        c = any_(data[k])["condition"]
        out.append(f"| {k} | {describe(c)} | {c.get('f_limit', 0)*1e9:.0f} nN |")
    # C1
    out.append("\n**C1: best image under a maximum force**\n")
    out.append("| cond | F limit nN | default: err nm / Fmax nN | C1: err nm | C1 Fmax nN | within limit |\n|---|---|---|---|---|---|")
    for k in sorted(data):
        d, r = data[k].get("default"), data[k].get("c1")
        if r is None:
            continue
        out.append(f"| {k} | {fmt(r.get('f_max', 0)*1e9, 0)} | {fmt(g(d,'score','feedback_err_nm'))} / "
                   f"{fmt(g(d,'score','fmax_nN'),1)} | {fmt(g(r,'score','feedback_err_nm'))} | "
                   f"{fmt(g(r,'score','fmax_nN'))} | {fmt(g(r,'score','force_ok'))} |")
    # C2
    out.append("\n**C2: stable repulsive mode at the lowest force**\n")
    out.append("| cond | repulsive pixels | Fmax nN | median F nN | err nm | A0 nm / r |\n|---|---|---|---|---|---|")
    for k in sorted(data):
        r = data[k].get("c2")
        if r is None:
            continue
        out.append(f"| {k} | {fmt(100*g(r,'score','phase_rep_frac',default=0),1)} % | {fmt(g(r,'score','fmax_nN'),1)} | "
                   f"{fmt(g(r,'score','fmed_nN'),1)} | {fmt(g(r,'score','feedback_err_nm'))} | "
                   f"{fmt(g(r,'choice','A0',default=0)*1e9,0)} / {fmt(g(r,'choice','r'))} |")
    # C3
    out.append("\n**C3: fastest attractive-mode scan**\n")
    out.append("| cond | attractive pixels | final rate Hz | scan s (1 Hz = 32 s) | f99 nN | Fmax nN | err nm (default) |\n|---|---|---|---|---|---|---|")
    for k in sorted(data):
        d, r = data[k].get("default"), data[k].get("c3")
        if r is None:
            continue
        out.append(f"| {k} | {fmt(100*g(r,'score','phase_att_frac',default=0),1)} % | {fmt(r.get('final_rate'))} | "
                   f"{fmt(g(r,'score','scan_seconds'),1)} | {fmt(g(r,'score','f99_nN'))} | {fmt(g(r,'score','fmax_nN'),1)} | "
                   f"{fmt(g(r,'score','feedback_err_nm'))} ({fmt(g(d,'score','feedback_err_nm'))}) |")
    # C4
    out.append("\n**C4: self-tuning feedback**\n")
    out.append("| cond | gain chosen | first unstable gain | err nm (default) | Fmax nN (default) | trace/retrace nm |\n|---|---|---|---|---|---|")
    for k in sorted(data):
        d, r = data[k].get("default"), data[k].get("c4")
        if r is None:
            continue
        out.append(f"| {k} | {fmt(g(r,'choice','gain'),1)} | {fmt(g(r,'choice','gain_first_bad'),1)} | "
                   f"{fmt(g(r,'score','feedback_err_nm'))} ({fmt(g(d,'score','feedback_err_nm'))}) | "
                   f"{fmt(g(r,'score','fmax_nN'),1)} ({fmt(g(d,'score','fmax_nN'),1)}) | "
                   f"{fmt(g(r,'score','trace_retrace_nm'))} |")
    # C5
    out.append("\n**C5: sample-independent tip estimation**\n")
    out.append("| cond | sample | true R nm | estimate nm | range nm | error |\n|---|---|---|---|---|---|")
    errs = []
    for k in sorted(data):
        r = data[k].get("c5")
        if r is None:
            continue
        est, tr = r.get("radius"), r.get("true_radius")
        rng = r.get("radius_range") or [None, None]
        e = (est - tr) / tr if est and tr else None
        if e is not None:
            errs.append(abs(e))
        out.append(f"| {k} | {r['condition']['params'].get('profile')} | {fmt(tr*1e9 if tr else None,1)} | "
                   f"{fmt(est*1e9 if est else None,1)} | {fmt(rng[0]*1e9 if rng[0] else None,1)}–"
                   f"{fmt(rng[1]*1e9 if rng[1] else None,1)} | {fmt(100*e if e is not None else None,0)} % |")
    if errs:
        errs.sort()
        out.append(f"\nMedian |error| {100*errs[len(errs)//2]:.0f} %, worst {100*errs[-1]:.0f} % over {len(errs)} conditions.")
    return "\n".join(out)


if __name__ == "__main__":
    md = tables(load())
    if "--print" in sys.argv:
        print(md)
        raise SystemExit
    readme = ROOT / "README.md"
    t = readme.read_text(encoding="utf8")
    a, b = "<!-- RESULTS -->", "<!-- /RESULTS -->"
    if a not in t:
        t = t.replace("RESULTS_TABLES", f"{a}\n{b}")
    pre, rest = t.split(a, 1)
    _, post = rest.split(b, 1)
    readme.write_text(f"{pre}{a}\n{md}\n{b}{post}", encoding="utf8")
    print("README updated")
