import csv
import json
import os
import sys
import numpy as np
from scipy.stats import t as tdist
from scipy.stats import norm
from holo_challenge.core import sideband_wave, reconstruct, measurement, estimate
from holo_challenge.synthetic import simulate

# --- settings (looks, thresholds frozen on validation, see s00_validate.py) ---
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "validation"
OUT = "results/" + SPLIT
LOOKS = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [4, 8, 16]
SNR_MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0     # pooled fringe SNR per pixel
SPLIT_Z = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0     # half-vs-half stability test
TOL = 0.03
FUTILITY = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5   # stop early if the budget cannot reach it
SE_MODE = sys.argv[6] if len(sys.argv) > 6 else "photon"   # photon (parametric bootstrap) or jackknife
BOOT = 40                      # photon-noise bootstrap draws per look
ALPHA = 0.05
PAIRS = 16
SIZE = 128
NOISE_CARRIER = (40, 0)          # empty Fourier region with the same aperture: noise floor
COUNTS = [1, 2, 5, 15, 50, 150]
VIS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6]
os.makedirs(OUT, exist_ok=True)

# --- scene list: grid of count level x visibility, plus stress scenes ---
scenes = []
if SPLIT in ("validation", "test"):
    base = 100 if SPLIT == "validation" else 10000
    reps = 4 if SPLIT == "validation" else 6
    k = 0
    for c in COUNTS:
        for v in VIS:
            for r in range(reps):
                scenes.append(dict(seed=base + k, counts=c, visibility=v, kind="clean"))
                k += 1
    # stress: specimen drift across pairs, and a biased (mismatched) reference
    for c in [15, 50, 150]:
        for r in range(reps):
            scenes.append(dict(seed=base + 5000 + k, counts=c, visibility=0.35, kind="drift"))
            k += 1
            scenes.append(dict(seed=base + 5000 + k, counts=c, visibility=0.35, kind="biased_reference"))
            k += 1
if SPLIT == "starter_test":
    for i, (c, v) in enumerate([(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]):
        scenes.append(dict(seed=10000 + i, counts=c, visibility=v, kind="clean"))
if SPLIT == "starter_validation":
    for i, (c, v) in enumerate([(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]):
        scenes.append(dict(seed=100 + i, counts=c, visibility=v, kind="clean"))

rows = []
zs = []
for sc in scenes:
    # --- clean scenes: the starter's own simulator; stress scenes: same model plus a defect ---
    if sc["kind"] == "clean":
        objs, refs, truth = simulate(sc["seed"], counts=sc["counts"], visibility=sc["visibility"])
    else:
        rng = np.random.default_rng(sc["seed"])
        y, x = np.indices((SIZE, SIZE)) / SIZE
        amp = 0.25 + 0.15 * rng.random()
        off = rng.uniform(-0.3, 0.3)
        background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
        carrier = 2 * np.pi * 28 * x
        objs = []
        refs = []
        truths = []
        for i in range(PAIRS):
            sh = 0.02 * i if sc["kind"] == "drift" else 0.0     # specimen moves 2.6 px per pair
            ph = amp * np.sin(2 * np.pi * (x - sh) + off)
            ph = ph + 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * (x - sh))
            truths.append(ph)
            rb = background + (0.1 * x if sc["kind"] == "biased_reference" else 0.0)   # 0.05 rad bias in the measurement
            oi = sc["counts"] * (1 + sc["visibility"] * np.cos(carrier + background + ph))
            ri = sc["counts"] * (1 + sc["visibility"] * np.cos(carrier + rb))
            objs.append(rng.poisson(oi).astype(np.float32))
            refs.append(rng.poisson(ri).astype(np.float32))
        truth = truths[0]                 # the measurement refers to the first frame's specimen
    tv = measurement(truth)
    # --- per-pair sideband waves (same aperture as the starter) ---
    ow = []
    rw = []
    nw = []
    phases = []
    vis_d = []
    for i in range(PAIRS):
        a, va = sideband_wave(objs[i])
        b, vb = sideband_wave(refs[i])
        e, _ = sideband_wave(objs[i], NOISE_CARRIER)
        ow.append(a)
        rw.append(b)
        nw.append(e)
        r = reconstruct(objs[i], refs[i])
        phases.append(r.phase)
        vis_d.append(r.visibility)
    ow = np.array(ow)
    rw = np.array(rw)
    nw = np.array(nw)
    # --- starter policies (controls and quality gate) ---
    est = {}
    for n in [4, 8, 16]:
        est[n] = estimate(phases[:n], vis_d[:n], planned_looks=3)
    gate_n = next((n for n in [4, 8, 16] if est[n]["decision"] != "acquire_more"), 16)
    gate = dict(est[gate_n])
    if gate["decision"] == "acquire_more":
        gate["decision"] = "invalid"
    results = {"fixed 4 pairs": (dict(est[4], decision="accept"), 4),
               "fixed 16 pairs": (dict(est[16], decision="accept"), 16),
               "starter quality gate": (gate, gate_n)}
    # --- ours: pooled waves, jackknife interval, fringe SNR, stability test, finer looks ---
    ours = None
    brng = np.random.default_rng(sc["seed"] + 777)
    for n in LOOKS:
        O = ow[:n].sum(0)
        R = rw[:n].sum(0)
        pm = np.unwrap(np.unwrap(np.angle(O * np.conj(R)), axis=0), axis=1)
        m = measurement(pm - pm.mean())
        if SE_MODE == "jackknife":
            jk = []
            for i in range(n):
                Oi = O - ow[i]
                Ri = R - rw[i]
                pj = np.unwrap(np.unwrap(np.angle(Oi * np.conj(Ri)), axis=0), axis=1)
                jk.append(measurement(pj - pj.mean()))
            jk = np.array(jk)
            se = float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean())**2)))
            q = tdist.ppf(1 - ALPHA / (2 * len(LOOKS)), n - 1)
        else:
            # photon-noise bootstrap: add Poisson-level white noise of the pooled frames, same filter
            bs = []
            # noise variance: Poisson level rescaled by the measured noise floor in an empty
            # aperture, so the model also holds for detectors that are not photon counting
            vo = float(np.sum([o.mean() for o in objs[:n]]))
            vr = float(np.sum([r.mean() for r in refs[:n]]))
            ref_noise, _ = sideband_wave(brng.normal(0, np.sqrt(vo), (SIZE, SIZE)) + 1e4, NOISE_CARRIER)
            gain = float(np.mean(np.abs(nw[:n].sum(0))**2) / np.mean(np.abs(ref_noise)**2))
            vo = vo * gain
            vr = vr * gain
            for k in range(BOOT):
                no, _ = sideband_wave(brng.normal(0, np.sqrt(vo), (SIZE, SIZE)) + 1e4)
                nr, _ = sideband_wave(brng.normal(0, np.sqrt(vr), (SIZE, SIZE)) + 1e4)
                pb = np.unwrap(np.unwrap(np.angle((O + no) * np.conj(R + nr)), axis=0), axis=1)
                bs.append(measurement(pb - pb.mean()))
            se = float(np.std(bs, ddof=1))
            q = norm.ppf(1 - ALPHA / (2 * len(LOOKS)))
        hw = float(q * se)
        # fringe SNR: pooled sideband power over the same-aperture noise floor
        noise = float(np.mean(np.abs(nw[:n].sum(0))**2))
        snr = float(min(np.mean(np.abs(O)**2), np.mean(np.abs(R)**2)) / noise - 1.0)
        # stability: first half vs second half of the pairs
        h = n // 2
        O1 = ow[:h].sum(0)
        R1 = rw[:h].sum(0)
        O2 = ow[h:n].sum(0)
        R2 = rw[h:n].sum(0)
        p1 = np.unwrap(np.unwrap(np.angle(O1 * np.conj(R1)), axis=0), axis=1)
        p2 = np.unwrap(np.unwrap(np.angle(O2 * np.conj(R2)), axis=0), axis=1)
        dz = abs(measurement(p1 - p1.mean()) - measurement(p2 - p2.mean())) / (2 * se + 1e-9)
        # futility: even at the full budget the fringes or the precision would not suffice
        snr_end = snr * PAIRS / n
        hw_end = hw * np.sqrt(n / PAIRS)
        if SE_MODE == "jackknife":
            hw_end = hw_end * tdist.ppf(1 - ALPHA / (2 * len(LOOKS)), PAIRS - 1) / q
        if snr_end < SNR_MIN:
            dec = "invalid"
            reason = "no_usable_fringes"
        elif snr < SNR_MIN:
            dec = "acquire_more"
            reason = "weak_fringes"
        elif hw_end > FUTILITY * TOL:
            dec = "invalid"
            reason = "precision_unreachable"
        elif dz > SPLIT_Z:
            dec = "invalid"
            reason = "unstable_between_halves"
        elif hw <= TOL:
            dec = "accept"
            reason = "precision_met"
        else:
            dec = "acquire_more"
            reason = "too_wide"
        ours = dict(estimate_rad=m, half_width_rad=hw, lower_rad=m - hw, upper_rad=m + hw,
                    decision=dec, reason=reason, snr=snr, split_z=float(dz), se=se)
        if dec != "acquire_more":
            break
    if ours["decision"] == "acquire_more":
        ours["decision"] = "invalid"
        ours["reason"] = "budget_exhausted_" + ours["reason"]
    results["ours"] = (ours, n)
    zs.append(dict(kind=sc["kind"], counts=sc["counts"], visibility=sc["visibility"],
                   z=float((ours["estimate_rad"] - tv) / max(ours["se"], 1e-9))))
    for pol, (e, n) in results.items():
        err = abs(e["estimate_rad"] - tv)
        rows.append(dict(split=SPLIT, seed=sc["seed"], kind=sc["kind"], counts=sc["counts"],
                         visibility=sc["visibility"], policy=pol, pairs=n, frames=2 * n,
                         estimate_rad=e["estimate_rad"], truth_rad=tv, error_rad=err,
                         half_width_rad=e["half_width_rad"], decision=e["decision"],
                         reason=e.get("reason", ""),
                         covers=bool(e["lower_rad"] <= tv <= e["upper_rad"]),
                         wrong_accept=bool(e["decision"] == "accept" and err > TOL),
                         good_accept=bool(e["decision"] == "accept" and err <= TOL)))

# --- write rows and a per-policy summary ---
with open(OUT + "/measurements.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
summary = {"se_mode": SE_MODE, "split": SPLIT, "looks": LOOKS, "snr_min": SNR_MIN, "split_z": SPLIT_Z, "futility": FUTILITY,
           "scenes": len(scenes), "policies": {}}
for kind in ["all", "clean", "drift", "biased_reference"]:
    summary["policies"][kind] = {}
    for pol in ["fixed 4 pairs", "fixed 16 pairs", "starter quality gate", "ours"]:
        r = [x for x in rows if x["policy"] == pol and (kind == "all" or x["kind"] == kind)]
        if not r:
            continue
        acc = [x for x in r if x["decision"] == "accept"]
        reachable = [x for x in r if x["kind"] == "clean"]
        summary["policies"][kind][pol] = dict(
            scenes=len(r), accepted=len(acc), wrong_accepts=sum(x["wrong_accept"] for x in r),
            good_accepts=sum(x["good_accept"] for x in r),
            accepted_mae_rad=float(np.mean([x["error_rad"] for x in acc])) if acc else None,
            interval_coverage=float(np.mean([x["covers"] for x in r])),
            mean_frames=float(np.mean([x["frames"] for x in r])))
        s = summary["policies"][kind][pol]
        print("%-16s %-22s accepted %3d/%3d good %3d wrong %2d  coverage %.3f  frames %.1f" % (
            kind, pol, s["accepted"], s["scenes"], s["good_accepts"], s["wrong_accepts"],
            s["interval_coverage"], s["mean_frames"]))
json.dump(summary, open(OUT + "/summary.json", "w"), indent=1)
json.dump(zs, open(OUT + "/zscores.json", "w"))
print("saved", OUT)
