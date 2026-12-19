"""Optics study, controlled injection into the measured Hu map (protocol Section 7, tests I1 and I2).

    python scripts/optics_inject.py                 # about 13 minutes on two logical cores
    python scripts/optics_inject.py --reps 10       # quick look
    python scripts/optics_inject.py --part 0/5      # ... --part 4/5, then --merge (same numbers, resumable)

The measured map keeps its line shape, backgrounds and pixel noise. Its own cascade modulation (dE of the default
pipeline, gate by gate) is removed by sub-pixel column shifts and a known modulation is injected by column shifts:
one tooth per integer neighbourhood and side, with a jump at |nu| = n + delta_true (delta_true ~ U(-0.2, 0.4),
independent), a linear decay over 0.8 and a Gaussian width w. Truth is the position of the maximum (M) and of the
steepest rise (O) of the injected curve. The full default pipeline is rerun on every map.

Two noise variants. "measured map only": removing the tracked dE also cancels the tracking error of the default
pipeline, so this variant is optimistic. "plus white noise": independent white noise at the measured pixel level is
added to every map, which restores tracking errors of realistic size; this variant is the reference.
I2 re-injects nothing (false-positive rate of the status rules under that noise).
Limit of the construction: spectral structure that is fixed in photon energy moves with the shifted columns.
Writes results/optics/injection.json.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc  # noqa: E402

WIDTHS = (0.03, 0.06, 0.12)
AMPLITUDES = (0.5, 1.0, 2.0)
SEED = 20261902
NS = oc.NEIGHBOURHOODS
_G = {}


def _setup(hu_path):
    hu = oc.load_hu(hu_path)
    E, nu, R = hu["E"], hu["nu"], hu["R"]
    cfg = dict(oc.HU_DEFAULT)
    e_res = oc.hu_track(E, R, cfg)
    dE, _ = oc.hu_shift(nu, e_res, cfg["span"])
    flat = oc.shift_columns(E, R, -1e-3 * np.where(np.isfinite(dE), dE, 0.0))
    sel = (np.abs(nu) >= 0.5) & (np.abs(nu) <= 3.5)
    i0, i1 = np.searchsorted(E, cfg["window"])
    noise_R = float(1.4826 * np.median(np.abs(np.diff(R[i0:i1], axis=1))) / np.sqrt(2.0))
    null = {}
    for side in (+1, -1):                                   # unit-scatter null prominences, scaled per trace later
        x = np.sort(side * nu); x = x[(x >= -0.8) & (x <= 4.9)]
        null[side] = oc.null_prominence(x, 1.0, "value", integers=NS, n_sim=2000, corr_width=cfg["gate_smooth"])
    _G.update(E=E, nu=nu, flat=flat, cfg=cfg, rms=float(np.sqrt(np.nanmean(dE[sel] ** 2))), sel=sel,
              noise_R=noise_R, null=null, scatter=oc.pseudo_sigma(nu, dE))


def _analyse(R):
    """Default pipeline on a map: per side and n, (M position or NaN, O position or NaN, combined-rule flag)."""
    E, nu, cfg = _G["E"], _G["nu"], _G["cfg"]
    e_res = oc.hu_track(E, R, cfg)
    dE, _ = oc.hu_shift(nu, e_res, cfg["span"])
    sig = oc.pseudo_sigma(nu, dE)
    out = {}
    for side in (+1, -1):
        lms, _ = oc.hu_landmarks(nu, dE, side)
        for n in NS:
            M, O = lms[n]["M"], lms[n]["O"]
            ok = oc.usable(M)
            p_null = float(np.mean(_G["null"][side][n] * sig >= M["prominence"])) if M["prominence"] is not None else 1.0
            out[(side, n)] = (M["pos"] if ok else np.nan, O["pos"] if oc.usable(O) else np.nan,
                              bool(ok and p_null < 0.01), M["prominence"] if ok else np.nan)
    return out, float(np.mean(~np.isfinite(e_res)))


def _cell(job):
    w, amp, extra_noise, reps, cell_index = job
    rng = np.random.default_rng([SEED, cell_index])
    E, nu, flat = _G["E"], _G["nu"], _G["flat"]
    rows = []
    untracked = []
    for _ in range(reps):
        d_e, d_h = rng.uniform(-0.2, 0.4, 3), rng.uniform(-0.2, 0.4, 3)
        je, jh = np.array(NS) + d_e, np.array(NS) + d_h
        S = oc.teeth(nu, je, w) + oc.teeth(-nu, jh, w)
        S *= amp * _G["rms"] / np.sqrt(np.mean(S[_G["sel"]] ** 2))
        R = oc.shift_columns(E, flat, 1e-3 * S)
        if extra_noise:
            R = R + _G["noise_R"] * rng.standard_normal(R.shape)
        found, unt = _analyse(R)
        untracked.append(unt)
        for side, jumps in ((+1, je), (-1, jh)):
            truth = oc.teeth_truth(jumps, w)
            for n in NS:
                tM, tO = truth[n]["M"], truth[n]["O"]
                interior = (tM - (n - 0.5) >= oc.EDGE_TOL) and ((n + 0.5) - tM >= oc.EDGE_TOL)
                m, o, strict, _ = found[(side, n)]
                rows.append((interior, m - tM, o - tO, strict, np.isfinite(m)))
    a = np.array(rows, float)
    inside = a[:, 0] > 0
    det = inside & np.isfinite(a[:, 1])
    deto = det & np.isfinite(a[:, 2])

    def stats(err):
        if not len(err):
            return dict(bias=None, rmse=None, median_abs=None, q95_abs=None, gross_rate=None, rmse_without_gross=None)
        core = err[np.abs(err) <= 0.1]
        return dict(bias=float(np.mean(err)), rmse=float(np.sqrt(np.mean(err ** 2))),
                    median_abs=float(np.median(np.abs(err))), q95_abs=float(np.quantile(np.abs(err), 0.95)),
                    gross_rate=float(np.mean(np.abs(err) > 0.1)),
                    rmse_without_gross=float(np.sqrt(np.mean(core ** 2))) if len(core) else None)
    return dict(width=w, amplitude=amp, extra_white_noise=bool(extra_noise), realisations=reps,
                n_landmarks=int(len(a)), n_truth_interior=int(inside.sum()),
                detection_rate=float(det.sum() / max(inside.sum(), 1)),
                detection_rate_combined_rule=float((inside & (a[:, 3] > 0)).sum() / max(inside.sum(), 1)),
                reported_when_truth_at_window_edge=float((~inside & (a[:, 4] > 0)).sum() / max((~inside).sum(), 1)),
                M=stats(a[det, 1]), O=stats(a[deto, 2]), onset_found_rate=float(deto.sum() / max(det.sum(), 1)),
                untracked_fraction_mean=float(np.mean(untracked)))


def _null(job):
    extra_noise, reps = job
    rng = np.random.default_rng([SEED, 999])
    hits_registered = hits_combined = total = 0
    proms = []
    for _ in range(reps):
        R = _G["flat"] + (_G["noise_R"] * rng.standard_normal(_G["flat"].shape) if extra_noise else 0.0)
        found, _ = _analyse(R)
        for v in found.values():
            total += 1
            hits_registered += bool(np.isfinite(v[0])); hits_combined += bool(v[2])
            if np.isfinite(v[3]):
                proms.append(v[3])
    return dict(extra_white_noise=bool(extra_noise), realisations=reps, windows=total,
                registered_rule_rate=hits_registered / total, combined_rule_rate=hits_combined / total,
                max_prominence_meV=float(max(proms)) if proms else None,
                median_prominence_meV=float(np.median(proms)) if proms else None)


def _run(job):
    return _cell(job[1:]) if job[0] == "cell" else _null(job[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hu"); ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--part", help="i/k: run only jobs i, i+k, ... and store them under <out>_parts (resumable)")
    ap.add_argument("--merge", action="store_true", help="assemble <out> from the stored parts")
    ap.add_argument("--out", default=str(oc.OUT / "injection.json"))
    args = ap.parse_args()
    t0 = time.time()
    out_path = Path(args.out)
    parts_dir = out_path.with_name(out_path.stem + "_parts")
    jobs = [("cell", w, a, x, args.reps, i) for i, (x, w, a) in
            enumerate((x, w, a) for x in (0, 1) for w in WIDTHS for a in AMPLITUDES)]
    jobs += [("null", 0, 1), ("null", 1, args.reps)]
    if args.merge:
        got = {}
        for f in sorted(parts_dir.glob("part_*.json")):
            got.update({int(k): v for k, v in json.loads(f.read_text())["results"].items()})
        assert sorted(got) == list(range(len(jobs))), f"missing jobs: {sorted(set(range(len(jobs))) - set(got))}"
        results = [got[i] for i in range(len(jobs))]
        _setup(args.hu)
    else:
        _setup(args.hu)                                      # before the fork: workers inherit the flattened map
        todo = list(range(len(jobs)))
        if args.part:
            i, k = (int(v) for v in args.part.split("/"))
            todo = todo[i::k]
        with Pool(args.workers) as pool:
            res = pool.map(_run, [jobs[j] for j in todo], chunksize=1)
        if args.part:
            parts_dir.mkdir(parents=True, exist_ok=True)
            (parts_dir / f"part_{args.part.replace('/', '_of_')}.json").write_text(
                json.dumps(oc.jsonable(dict(reps=args.reps, results=dict(zip(todo, res)))), indent=1) + "\n")
            print(f"part {args.part}: jobs {todo} stored  ({time.time() - t0:.0f} s)")
            return
        results = res
    cells, nulls = results[:-2], results[-2:]
    ref = next(c for c in cells if c["width"] == 0.06 and c["amplitude"] == 1.0 and c["extra_white_noise"])
    out = dict(seed=SEED, config=_G["cfg"], measured_rms_dE_meV=_G["rms"], measured_track_scatter_meV=_G["scatter"],
               pixel_noise_R=_G["noise_R"], delta_true="U(-0.2, 0.4) per neighbourhood and side",
               cells=cells, null=nulls,
               reference_cell=dict(width=0.06, amplitude=1.0, extra_white_noise=True, rmse_M=ref["M"]["rmse"],
                                   rmse_O=ref["O"]["rmse"], bias_M=ref["M"]["bias"], bias_O=ref["O"]["bias"],
                                   gross_rate_M=ref["M"]["gross_rate"], gross_rate_O=ref["O"]["gross_rate"],
                                   rmse_M_without_gross=ref["M"]["rmse_without_gross"],
                                   rmse_O_without_gross=ref["O"]["rmse_without_gross"]))
    out_path.write_text(json.dumps(oc.jsonable(out), indent=1) + "\n")
    print("w     amp  noise   detect  M bias   M rmse   M med   M gross  O bias   O rmse   O med   O gross")
    for c in cells:
        print(f"{c['width']:.2f}  {c['amplitude']:.1f}  {'+white' if c['extra_white_noise'] else 'map':6s}  "
              f"{c['detection_rate']:.3f}  {c['M']['bias']:+.4f}  {c['M']['rmse']:.4f}  {c['M']['median_abs']:.4f}  "
              f"{c['M']['gross_rate']:.3f}    {c['O']['bias']:+.4f}  {c['O']['rmse']:.4f}  {c['O']['median_abs']:.4f}  "
              f"{c['O']['gross_rate']:.3f}")
    for n in nulls:
        print("null", n)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
