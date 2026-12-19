import json
import os
import numpy as np
from scipy.special import expit
import twinlitho_workflows as W

# --- settings ---
OUT = "results/twin"
LAYOUTS = [("bowtie", 2026), ("lines", 2026), ("dots", 7), ("rings", 11)]
CURRENTS = [10.0, 50.0, 100.0]      # pA; higher current = coarser dose quantum
SHARP = [12.0, 48.0, 192.0]
ITERS = 100
QUANT_ITERS = 100                   # instrument-aware polish at the final sharpness
LR = 0.05
PENALTY = 1e-3
EXPORT_LAYOUT = "bowtie"
EXPORT_CURRENT = 50.0
os.makedirs(OUT, exist_ok=True)

# --- 1. forward simulation of a previously exported JSON (starter example) ---
s0, t0, d0 = W.load_result("examples/starter_inverse.json")
fw = W.run("forward", s0, t0, d0)
log = {"forward_from_starter_json": dict(zip(fw["score_names"], fw["scores"]))}
print("forward from starter JSON:", log["forward_from_starter_json"])

# --- 2. plan, export, reload and drive each layout ---
rows = []
for family, seed in LAYOUTS:
    s = W.Settings.preset(family=family, seed=seed)
    M = W.Model(s)
    t = W.layout(family, seed)
    tb = t.astype(bool)
    win = 1.0 / tb.sum()
    wout = 1.0 / (~tb).sum()
    # continuous soft-development plan on the v2 model (Adam, sharpness continuation)
    d = np.clip(1.6 * t, 0, W.CAP)
    mo = np.zeros_like(d)
    v = np.zeros_like(d)
    k = 0
    for sh in SHARP:
        for it in range(ITERS):
            z = sh * (M.forward(d) - 1.0)
            gt = np.where(tb, -win * expit(-z), wout * expit(z)) * sh
            g = M.blur(W.shift(gt, -s.dx, -s.dy, s.gain)) + PENALTY / d.size
            k += 1
            mo = 0.9 * mo + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            d = np.clip(d - LR * (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12), 0, W.CAP)
    # export in the TwinLitho JSON format and reload it, as the desktop app would
    res = W.run("forward", s, t, d)
    path = OUT + "/plan_%s_%d.json" % (family, seed)
    W.save_json(path, res)
    s, t, d = W.load_result(path)
    phys = M.inverse(t)
    for cur in CURRENTS:
        inst = W.Instrument(current=cur)
        quantum = inst.tick / (0.01 * s.threshold_uC_cm2 * W.PITCH**2 / inst.current)
        # instrument-aware polish: optimise through the dwell quantisation (straight-through)
        dq = d.copy()
        mo = np.zeros_like(dq)
        v = np.zeros_like(dq)
        k = 0
        for it in range(QUANT_ITERS):
            snapped = np.minimum(np.round(dq / quantum) * quantum, W.CAP)
            z = SHARP[-1] * (M.forward(snapped) - 1.0)
            gt = np.where(tb, -win * expit(-z), wout * expit(z)) * SHARP[-1]
            g = M.blur(W.shift(gt, -s.dx, -s.dy, s.gain)) + PENALTY / dq.size
            k += 1
            mo = 0.9 * mo + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            dq = np.clip(dq - LR * (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12), 0, W.CAP)
        for name, plan in [("v2 physics inverse", phys), ("ours", d), ("ours, instrument-aware", dq)]:
            rec = W.recipe(plan, s, inst)
            dl = np.array(rec["delivered_dose"])
            planned = W.score(W.develop(M.forward(plan)), t, plan)
            executed = W.score(W.develop(M.forward(dl)), t, dl)
            rows.append(dict(layout="%s %d" % (family, seed), current_pA=cur,
                             dose_quantum=float(quantum), method=name,
                             planned_IoU=planned[0], executed_IoU=executed[0],
                             dose_rmse=rec["rmse"], skipped=rec["skipped"], clipped=rec["clipped"],
                             commands=len(rec["commands"]), est_time_ms=rec["estimated_us"] / 1e3))
            r = rows[-1]
            print("%-10s %5.0f pA q=%.2f %-24s planned %.3f executed %.3f rmse %.3f skip %d clip %d %.1f ms" % (
                r["layout"], cur, quantum, name, r["planned_IoU"], r["executed_IoU"],
                r["dose_rmse"], r["skipped"], r["clipped"], r["est_time_ms"]))
            if family == EXPORT_LAYOUT and cur == EXPORT_CURRENT and name == "ours, instrument-aware":
                W.save_json(OUT + "/virtual_recipe_bowtie_50pA.json", rec)
                W.save_csv(OUT + "/virtual_recipe_bowtie_50pA.csv", rec)
                np.savez_compressed(OUT + "/bowtie_50pA_maps.npz", target=t, planned=plan,
                                    delivered=dl, planned_mask=W.develop(M.forward(plan)),
                                    executed_mask=W.develop(M.forward(dl)))
log["drive"] = rows
json.dump(log, open(OUT + "/twin_summary.json", "w"), indent=1)
print("saved", OUT)
