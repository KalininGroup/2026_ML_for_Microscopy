"""Tip grade for each kind of tip damage, true tip against track A's tracker (needs AUBURN_ROOT, 6 workers).
conda run -n microhack python results/track_q/tip_damage.py <repo root> <out.csv> [tune] [model_v1.npz]

By default on 100 scans of a list of its own (OWN), which no alarm was fitted to or chosen with. "tune" gives the
scans of the table of 2026-12-15; track A uses that list to choose between alarms. A model file name selects that tip
alarm with its own level (default: the one in use).

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys, csv
sys.path.insert(0, sys.argv[1])
import numpy as np
from concurrent.futures import ProcessPoolExecutor
NAME = "tune" if "tune" in sys.argv[3:] else "own"
MODEL = next((a for a in sys.argv[3:] if a.endswith(".npz")), None)
OWN = {"base": 40_000_000, "n": 100, "classes": (0, 1, 2, 3, 4)}      # same rule as "tune", unused seeds
def job(task):
    name, i, model = task
    from copilot import contracts as c
    from copilot.official import datasets
    from copilot.quality.score import tip_part
    from copilot.quality.segments import score_segments
    from copilot.tracker.tracker import TipTracker
    datasets.LISTS["own"] = OWN
    surfaces, tips, _ = datasets._sim(True)
    lab = datasets.label(name, i); px = float(lab["pixel_size_nm"]); kind = tips.CLASSES[lab["degradation_class"]] if isinstance(lab.get("degradation_class"), int) else lab.get("degradation_class")
    sc = datasets.generate(lab); sch = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
    on = int(lab["onset_line"]); refs = [np.asarray(surfaces.generate_surface(lab["sample_category"], seed=k, pixel_size_nm=px), float) for k in (9001, 9002)]
    end = c.TipParams.from_auburn(sch[-1]); fresh = c.TipParams.from_auburn(sch[0])
    true = tip_part(end, refs, px, fresh)["tip"]
    T, R = sc["height_trace"], sc["height_retrace"]
    h = c.ScanHeader(scan_id=str(i), n_lines=T.shape[0], n_px=T.shape[1], pixel_size_nm=px, nominal_tip=fresh)
    e = [x for x in score_segments(T, R, h, refs, tracker=TipTracker(model=model))["segments"]]
    ev = [x["first_line"] for x in e[1:]]; good = [v for v in ev if v >= on] if on >= 0 else ev
    scored = [x for x in e if "tip" in x]; last = scored[-1]
    return dict(i=i, kind=kind, sample=lab["sample_category"], px=px, onset=on, true_tip=round(true, 3), n_events=len(ev), delay=(good[0] - on) if good and on >= 0 else "", false_before=sum(v < on for v in ev) if on >= 0 else len(ev),
                est_tip=round(float(last["tip"]), 3), usable=last["tip_usable"], within=round(float(np.mean([x["within"] for x in scored])), 3))
if __name__ == "__main__":
    from copilot.official import datasets
    datasets.LISTS["own"] = OWN; lab = datasets.label(NAME, 0); print(NAME, {k: lab[k] for k in lab if k not in ("confounders",)}, flush=True)
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(job, [(NAME, i, MODEL) for i in range(100)]))
    with open(sys.argv[2], "w", newline="") as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
    for k in dict.fromkeys(r["kind"] for r in R):
        q = [r for r in R if r["kind"] == k]; t = np.array([r["true_tip"] for r in q]); e = np.array([r["est_tip"] for r in q]); d = [r["delay"] for r in q if r["delay"] != ""]
        hit = np.array([r["delay"] != "" for r in q]); err = np.abs(e - t)
        print(f"{k:17s} n {len(q)} | true tip grade median {np.median(t):.2f} ({t.min():.2f}-{t.max():.2f}) | noticed {hit.sum()}, delay median {np.median(d) if d else float('nan')} | estimated grade median {np.nanmedian(e):.2f}; off median {np.nanmedian(err):.2f}, where noticed {np.nanmedian(err[hit]) if hit.any() else float('nan'):.2f}; too good by > 0.1: {np.sum(e - t > 0.1)}; withheld {np.isnan(e).sum()} | false events before onset {sum(r['false_before'] for r in q)}")
