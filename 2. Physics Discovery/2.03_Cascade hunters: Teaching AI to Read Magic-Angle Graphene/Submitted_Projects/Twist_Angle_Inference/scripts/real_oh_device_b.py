"""Same-device test: Oh 2021 Fig. 1f (Device B = Wong 2020 Device A). Lab log entries 26-27.

    python scripts/real_oh_device_b.py ~/ch-data-scout/oh2021_zenodo/fig1f

Fig. 1f is in Oh's Zenodo record 10.5281/zenodo.5722484 (CC BY 4.0, md5 8c3ea5b80f0904d5290dfdad37fe1a39)
but was not converted by the organisers. It is read from a scratch folder and never committed.
The rule (entry 26) was fixed before this script was run: integer comb over the frozen realaxes dips.
"""
import hashlib, sys
from pathlib import Path

import importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location("realaxes", str(Path(__file__).resolve().parents[1] / "src" / "ch_team" / "realaxes.py"))
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)

MD5_DATA = "8c3ea5b80f0904d5290dfdad37fe1a39"
MD5_REALAXES = "290a8480ff83ff0241e8c45d0bdfd8b6"
DV_REF, SIG = 9.400, float(np.hypot(0.225, 0.05 * 9.400))      # entry 18; 5 % spot-to-spot (entry 25)
DV_OH_A = 12.009
MAX_RMS, SEP, NEAR = 0.15, 0.5, 0.05


def load(path):
    raw = Path(path).read_bytes()
    assert hashlib.md5(raw).hexdigest() == MD5_DATA, "fig1f checksum differs from the Zenodo record"
    vs, vg, g = np.loadtxt(path).T
    vs, vg = np.round(vs * 1e3, 4), np.round(vg, 4)                 # V -> mV; strip float noise in the axes
    bias, gate = np.unique(vs), np.unique(vg)                       # sorted increasing
    D = np.full((bias.size, gate.size), np.nan)
    D[np.searchsorted(bias, vs), np.searchsorted(gate, vg)] = g
    bad = np.isnan(D).any(axis=0)                                   # last sweep (-36.6 V) is unfinished in the file
    if bad.any():
        print(f"dropped {bad.sum()} incomplete gate column(s): {', '.join(f'{x:.1f} V' for x in gate[bad])} "
              f"({int(np.isnan(D).sum())} missing points)")
    return bias, gate[~bad], D[:, ~bad]


def comb(v):
    dvs = np.round(np.arange(6.0, 15.0 + 1e-9, 0.01), 2)
    best = []
    for dv in dvs:
        cs = v[0] - np.linspace(0, dv, 400, endpoint=False)          # offset scan over one period
        x = (v[None, :] - cs[:, None]) / dv
        rms = np.sqrt(np.mean((x - np.round(x)) ** 2, axis=1))
        i = int(np.argmin(rms)); best.append((rms[i], cs[i]))
    return dvs, np.array([b[0] for b in best]), np.array([b[1] for b in best])


def main(path):
    assert hashlib.md5(Path(ra.__file__).read_bytes()).hexdigest() == MD5_REALAXES, "realaxes.py changed since entry 26"
    bias, gate, D = load(path)
    print(f"fig1f: bias {bias.min():.1f}..{bias.max():.1f} mV ({bias.size}), gate {gate.min():.1f}..{gate.max():.1f} V ({gate.size})")
    r = ra.zero_bias_ratio(D, bias)
    dips = ra._dips(r, gate)
    print(f"median zero-bias ratio {np.median(r):.2f}; dips (V_g, depth, half-width):")
    for d in dips: print(f"   {d[0]:+7.2f} V   {d[1]:.3f}   {d[2]:.2f} V")
    v = np.array(sorted(d[0] for d in dips))
    if v.size < 3:
        print(f"VERDICT: INCONCLUSIVE ({v.size} dips < 3)"); return
    dvs, rms, cs = comb(v)
    loc = [i for i in range(1, len(dvs) - 1) if rms[i] <= rms[i - 1] and rms[i] <= rms[i + 1] and rms[i] <= MAX_RMS]
    groups = []                                                      # merge minima closer than SEP
    for i in loc:
        if groups and dvs[i] - dvs[groups[-1][-1]] <= SEP: groups[-1].append(i)
        else: groups.append([i])
    sols = [min(g, key=lambda i: rms[i]) for g in groups]
    ib = int(np.argmin(rms)); near = dvs[rms <= rms[ib] + NEAR]
    print(f"best comb: dv {dvs[ib]:.2f} V/nu, offset {cs[ib]:+.2f} V, rms {rms[ib]:.3f} nu; "
          f"dv within +{NEAR} nu of best: {near.min():.2f}..{near.max():.2f}")
    print("qualifying separate minima: " + (", ".join(f"{dvs[i]:.2f} (rms {rms[i]:.3f})" for i in sols) or "none"))
    print("dips in filling units on the best comb: " + ", ".join(f"{(x - cs[ib]) / dvs[ib]:+.2f}" for x in v))
    print(f"reference Wong Device A {DV_REF:.3f} +- {SIG:.2f} V/nu; Oh Device A {DV_OH_A:.3f} V/nu (not a verdict)")
    if rms[ib] > MAX_RMS:
        print(f"VERDICT: INCONCLUSIVE (best rms {rms[ib]:.3f} > {MAX_RMS})"); return
    if len(sols) > 1:
        print(f"VERDICT: INCONCLUSIVE ({len(sols)} separate comb solutions)"); return
    dev = dvs[ib] - DV_REF
    print(f"VERDICT: {'PASS' if abs(dev) <= 2 * SIG else 'FAIL'} (dv_best - ref = {dev:+.2f} V/nu = {dev / SIG:+.1f} sigma)")


if __name__ == "__main__":
    main(sys.argv[1])
