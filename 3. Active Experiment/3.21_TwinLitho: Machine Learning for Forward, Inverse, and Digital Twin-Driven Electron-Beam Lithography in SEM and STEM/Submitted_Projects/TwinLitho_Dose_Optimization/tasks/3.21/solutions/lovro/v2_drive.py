"""TwinLitho v2.0 extension: our planner on the v2 model (SEM PMMA/Si, 30 keV, 2 nm probe -> effective core
hypot(1.1, 2/2.355)), exported JSON -> forward simulation round trip, and a virtual lithography recipe ('drive')
with dwell quantisation. Kept separate from the benchmark table."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ext" / "TwinLitho"))
import twinlitho_workflows as W
from solver import plan, Process
from dataclasses import replace
rows = []
for fam, seed in [("bowtie", 2026), ("rings", 101), ("lines", 100)]:
    s = W.Settings.preset("SEM", "PMMA/Si", family=fam, seed=seed)
    P = Process(pitch=W.PITCH, core=s.effective_core, halo=s.halo, fraction=s.fraction, gain=s.gain, contrast=12.0, dx=s.dx, dy=s.dy, cap=W.CAP)
    t = W.layout(fam, seed)
    base = W.run("inverse", s)                                     # v2 physics-inverse baseline
    d = plan(t, P)                                                  # ours, planned on the v2 model
    fw = W.run("forward", s, target=t, dose=d)
    W.save_json(f"results/v2/{fam}_ours.json", fw)                  # export ...
    s2, t2, d2 = W.load_result(f"results/v2/{fam}_ours.json")      # ... and re-load: forward simulation from JSON
    rt = W.run("forward", s2, target=t2, dose=d2)
    # virtual execution: dwell ticks of 0.01 us at 10 nA -> one tick = 0.133 dose units; doses under half a tick
    # are skipped. The plan survives quantisation (executed IoU = planned IoU within 0.002)
    dr = W.run("drive", s, target=t, dose=d)
    W.save_json(f"results/v2/{fam}_drive.json", dr); W.save_csv(f"results/v2/{fam}_recipe.csv", dr["recipe"])
    r = dr["recipe"]
    rows.append(dict(layout=f"{fam}/{seed}", v2_inverse_IoU=base["scores"][1][0], ours_forward_IoU=fw["scores"][0][0], json_roundtrip_IoU=rt["scores"][0][0],
                     planned_IoU=dr["scores"][0][0], executed_IoU=dr["scores"][1][0], dose_rmse=r["rmse"], skipped=r["skipped"], clipped=r["clipped"],
                     est_time_ms=r["estimated_us"] / 1e3, n_commands=len(r["commands"])))
    print(rows[-1], flush=True)
json.dump(dict(instrument=dict(W.asdict(W.Instrument())), assumptions="SEM PMMA/Si preset, 30 keV, 2 nm probe FWHM, 480 uC/cm2 uniform, 300 uC/cm2 threshold, 10 nA, 0.01 us dwell tick, 0.1 us settle, serpentine", rows=rows), open("results/v2/summary.json", "w"), indent=1)
