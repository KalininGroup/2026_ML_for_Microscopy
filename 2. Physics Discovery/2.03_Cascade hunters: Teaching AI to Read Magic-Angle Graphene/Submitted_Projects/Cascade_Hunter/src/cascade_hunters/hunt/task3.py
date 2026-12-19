"""Task 3 helpers: the IPT solver bias against the CT-QMC reference, measured with the task-2 engine.

Two complementary checks, both blind to any measured twist angle:

1. Features (`features`): ridge, pinned windows and resets (cascade_hunters.features) of the QMC reference
   cascade (theory/qmc/cascade_plot_2: THF model, no strain, T = 11.6 K, symmetric phase, the same model and
   temperature as the IPT grid) against every IPT node, on the same broadening. Gives, per integer interval of nu,
   the width of the pinned window and the position of the reset, and which IPT eps reproduces them.

2. Blind fit (`blind`): pseudo-experiments drawn from the QMC cascade with the official generator, then fitted by
   the task-2 Hunter on the 86 IPT cascades. The node it returns is "where IPT puts a QMC sample": the solver bias
   in (theta, eps, w0/w1) that a fit of real data inherits.

The parameters of the QMC run are not stated in its README or in for_ai.pdf; the THF set of Rai, Crippa et al.
(PRX 14, 031045, 2024) is theta ~ 1.05 deg, w0/w1 = 0.8. Read the bias as relative, not absolute.

    python -m cascade_hunters.hunt.task3 features --out explore/qmc_features.json
    python -m cascade_hunters.hunt.task3 blind --n 8 --workers 8 --out explore/qmc_blind.json
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .._pseudoexp import TheoryCascade, Grid, make_pseudo
from ..io import data_dir, theory_index, load_theory
from .. import features as F

QMC = "cascade_plot_2"


def load_qmc(folder=QMC):
    """QMC local spectral function as a TheoryCascade (total A in Af, Ac = 0), nu sorted, w uniform."""
    d = data_dir() / "theory/qmc" / folder
    f = next(p for p in d.iterdir() if p.suffix in (".dat",) and p.name.lower().startswith("aw"))
    a = np.loadtxt(f)
    nu = np.round(a[:, 0] - 12.0, 4)
    nus = np.unique(nu)
    w = np.unique(a[:, 1])
    A = np.zeros((len(nus), len(w)))
    iu = np.searchsorted(nus, nu); iw = np.searchsorted(w, a[:, 1])
    A[iu, iw] = a[:, 2]
    return TheoryCascade(w, nus, A, np.zeros_like(A), dict(name=f"qmc/{folder}", solver="DMFT CT-HYB", T=11.6))


def _on_grid(c, nu_grid, w_grid, smear):
    """A(w, nu) of cascade c on common grids, nearest theory filling, Gaussian smear `smear` meV in w."""
    i = np.array([int(np.argmin(np.abs(c.nu - n))) for n in nu_grid])
    L = np.array([np.interp(w_grid, c.w, c.Af[k] + c.Ac[k]) for k in i])        # total (f + c), as the QMC file
    dw = w_grid[1] - w_grid[0]
    return gaussian_filter1d(L, smear / dw, axis=1).T                                    # (n_w, n_nu)


def describe(M, E, nu, tol=4.0, jump=8.0, emax=60.0):
    """Per integer interval [k, k+1) of nu >= 0: width of the pinned window (ridge within tol meV of E_F), the
    resets (ridge jumps > jump meV) and the branch energies: the ridge energy just before and just after the
    largest jump of the interval (the energy the peak leaves E_F from, and the one it lands on)."""
    pin = F.pinned(M, E, tol, emax)
    ridge = F.ridge(M, E, emax)
    res = F.resets(M, E, nu, jump, emax)
    out = {}
    for k in range(4):
        sel = np.where((nu >= k) & (nu < k + 1))[0]
        if len(sel) < 2:
            continue
        step = np.median(np.diff(nu[sel]))
        d = dict(pinned_width=float(pin[sel].sum() * step), n_cols=int(len(sel)),
                 resets=[float(r) for r in res if k <= r < k + 1])
        jumps = np.abs(np.diff(ridge[sel]))
        if len(jumps) and jumps.max() > jump:
            i = int(np.argmax(jumps))
            d.update(branch_before=float(ridge[sel][i]), branch_after=float(ridge[sel][i + 1]),
                     largest_jump_at=float(0.5 * (nu[sel][i] + nu[sel][i + 1])))
        out[k] = d
    return out


def real_features(dataset, panel, channel="didv", nu_window=3.95, emax=60.0, smooth=1.5):
    """Features of a real map with the authors' gate calibration, for nu >= 0 and for nu <= 0 mirrored by
    particle-hole symmetry (nu -> -nu, E -> -E), so both sides compare with the nu >= 0 theory."""
    from ..io import load_experiment, gate_to_nu
    ex = load_experiment(dataset, panel)
    E = np.asarray(ex["bias"], float); y = np.asarray(ex[channel], float)
    nu = gate_to_nu(ex["gate"], ex["panel_meta"])
    keep = np.abs(nu) <= nu_window
    nu, y = nu[keep], y[:, keep]
    o = np.argsort(nu); nu, y = nu[o], y[:, o]
    y = gaussian_filter1d(y, smooth / (E[1] - E[0]), axis=0)
    em = min(emax, np.abs(E).max())
    out = dict(dataset=dataset, panel=panel, channel=channel, emax=em,
               measured_twist_deg=ex["panel_meta"].get("twist_angle_deg"),
               bias_range=[float(E.min()), float(E.max())], nu_range=[float(nu.min()), float(nu.max())])
    pos = nu >= -1e-9
    if pos.sum() > 3:
        out["nu_pos"] = describe(y[:, pos], E, nu[pos], emax=em)
    neg = nu <= 1e-9
    if neg.sum() > 3:
        out["nu_neg_mirrored"] = describe(y[::-1][:, neg][:, ::-1], -E[::-1], -nu[neg][::-1], emax=em)
    return out


REAL_PANELS = (("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("oh2021", "fig1c"), ("oh2021", "fig1d"))


def real(out=None):
    res = [real_features(d, p) for d, p in REAL_PANELS]
    for r in res:
        for side in ("nu_pos", "nu_neg_mirrored"):
            if side in r:
                print(f"{r['dataset']}/{r['panel']} {side:16s} " + _fmt(r[side]))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def _fmt(d):
    tot = sum(v["pinned_width"] for v in d.values())
    return f"pinned {tot:.2f} | " + " | ".join(
        f"[{i},{i + 1}) pin {v['pinned_width']:.2f} resets {','.join(f'{r:.2f}' for r in v['resets']) or '-'}"
        + (f" branch {v['branch_before']:+.0f}->{v['branch_after']:+.0f} meV" if "branch_before" in v else "")
        for i, v in d.items())


def features(smear=2.0, out=None):
    nu = np.round(np.arange(0.0, 3.95, 0.05), 3)
    E = np.arange(-60.0, 60.0001, 0.5)
    q = load_qmc()
    ref = describe(_on_grid(q, nu, E, smear), E, nu)
    rows = []
    for r in theory_index():
        c = load_theory(r["name"])
        d = describe(_on_grid(c, nu, E, smear), E, nu)
        dist = sum(abs(d.get(k, {}).get("pinned_width", 0) - ref[k]["pinned_width"]) for k in ref)
        rows.append(dict(cascade=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], features=d,
                         pinned_distance=dist))
    rows.sort(key=lambda x: x["pinned_distance"])
    res = dict(qmc=ref, smear_meV=smear, closest_ipt=rows[:8],
               ipt_total_pinned={x["cascade"]: sum(v["pinned_width"] for v in x["features"].values()) for x in rows},
               qmc_total_pinned=sum(v["pinned_width"] for v in ref.values()))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ blind fit of QMC pseudo-experiments
_H = None


def _init():
    global _H
    from .pipeline import Hunter
    _H = Hunter(calibration="models/calibration.json")


def load_source(src):
    """'qmc' (the CT-QMC reference) or a tbg-ipt sweep folder of nu_*.npz files (mirrored to nu < 0)."""
    if src == "qmc":
        return load_qmc()
    from .._pseudo_set import mirrored
    c = TheoryCascade.load(src)
    return mirrored(c) if c.nu.min() >= 0 else c


def _blind_one(job):
    seed, prof, level, src = job
    from ..forward import params_for, PROFILES, LEVELS
    c = load_source(src)
    r = np.random.default_rng(seed)
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    if src == "qmc":
        p["r_cf"] = 0.0                               # QMC gives the total A only
    pe = make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    a = _H.predict(pe["current"].astype(np.float32).astype(float), pe["gate"])
    mis = a["misfit"]
    top = sorted(mis, key=mis.get)[:5]
    return dict(source=src, seed=seed, profile=prof, level=level, answer=dict(theta=a["theta"], eps=a["eps"], w0w1=a["w0w1"]),
                best_misfit=mis[top[0]], top5=[(n, mis[n]) for n in top], fitted_params=a["fitted_params"])


def blind(n=8, workers=1, seed=7, out=None, source="qmc"):
    profs = ["noisy-tip", "warm-broad", "miscalibrated", "mixed"]
    jobs = [(seed + k, profs[k % 4], "easy" if k < n // 2 else "medium", source) for k in range(n)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init) as pool:
            res = pool.map(_blind_one, jobs, chunksize=1)
    else:
        _init(); res = [_blind_one(j) for j in jobs]
    for r in res:
        print(f"{r['profile']:13s} {r['level']:6s} -> theta {r['answer']['theta']:.2f} eps {r['answer']['eps']:.0f} "
              f"w0w1 {r['answer']['w0w1']:.1f}  best misfit {r['best_misfit']:.1e}  top {r['top5'][:3]}", flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1, default=float))
    return res


def compare(sources, smear=2.0, nodes=("th1.04_xi10_eps6", "th1.06_xi10_eps6"), out=None):
    """Pinned windows and resets of the QMC reference, of tbg-ipt runs (e.g. the IPT twin of the QMC point) and of
    grid nodes, on the same grids and broadening."""
    nu = np.round(np.arange(0.0, 3.95, 0.05), 3)
    E = np.arange(-60.0, 60.0001, 0.5)
    cs = {"qmc": load_qmc()}
    cs.update({s: load_source(s) for s in sources})
    cs.update({n: load_theory(n) for n in nodes})
    res = {k: describe(_on_grid(c, nu, E, smear), E, nu) for k, c in cs.items()}
    for k, d in res.items():
        tot = sum(v["pinned_width"] for v in d.values())
        print(f"{k:28s} " + _fmt(d))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(dict(smear_meV=smear, cascades=res), indent=1))
    return res


# ------------------------------------------------------------------ robust signatures (task 1 on real maps)
SIG_PANELS = REAL_PANELS[:3] + (("data_local/oh2021_deviceB", "fig1f"),)


def signatures(sources=(), nodes=("th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps10"), smear=2.0,
               emax=40.0, explore_dir="explore", out=None):
    """signatures.extract on (1) the real maps under the authors' calibration, (2) the theory as computed (QMC,
    tbg-ipt runs, grid nodes; Gaussian smear `smear` meV), (3) every finished fit with models.npz: data and model
    maps of the fit on the fitted nu axis (data space). Same code, same window |E| <= emax, for all."""
    from . import signatures as S
    from .explore import load_panel
    from ..io import gate_to_nu
    res = dict(emax=emax, smear_meV=smear, real={}, theory={}, fits={})
    for d, pnl in SIG_PANELS:
        if not Path(d).is_dir() and d.startswith("data_local"):
            continue
        ex = load_panel(d, pnl)
        nu = gate_to_nu(ex["gate"], ex["panel_meta"])
        k = np.abs(nu) <= 3.95
        s = S.extract(ex["bias"], nu[k], np.asarray(ex["didv"], float)[:, k], min(emax, np.abs(ex["bias"]).max()))
        res["real"][f"{Path(d).name}/{pnl}"] = s
        print(f"== {Path(d).name}/{pnl} (authors' calibration)  pinned {s['pinned_total']:.2f}  E_F-weight minima "
              f"{[round(x, 2) for x in s['W_minima']]}\n" + S.fmt(s), flush=True)
    nu = np.round(np.arange(-3.95, 3.951, 0.02), 3)
    E = np.arange(-emax, emax + 1e-4, 0.25)
    cs = {"qmc": load_qmc()}
    cs.update({str(x): load_source(x) for x in sources})
    cs.update({n: load_theory(n) for n in nodes})
    for name, c in cs.items():
        s = S.extract(E, nu, _on_grid(c, nu, E, smear), emax)
        res["theory"][name] = s
        print(f"== theory {name}  pinned {s['pinned_total']:.2f}  E_F-weight minima "
              f"{[round(x, 2) for x in s['W_minima']]}\n" + S.fmt(s), flush=True)
    for f in sorted(Path(explore_dir).glob("*/models.npz")):
        cmp = S.compare_models(f, emax)
        res["fits"][f.parent.name] = cmp
        print(f"== fit {f.parent.name} (data space, fitted nu): RMS data - model")
        for c in cmp:
            dd = c["distance"]
            print(f"  {c['model']:28s} W {dd['W']:.2f}  E_c {dd['Ec']:.1f} meV  dip {dd['dip']:.2f}")
        b = cmp[0]
        for side, s in (("data", b["data"]), (b["model"], b["model_sig"])):
            print(f"  {side}: pinned {s['pinned_total']:.2f}\n" + S.fmt(s))
    if out:
        S.save(res, out)
    return res


# ------------------------------------------------------------------ chemical potential: Zhang 2026 vs the grid
def _sawtooth(nu, mu, lo=0.0, hi=4.0):
    """Per interval [k, k+1): detrended peak-to-peak amplitude of mu and the filling of its minimum (the reset:
    mu drops, or stops rising, where the next flat-band level starts to fill)."""
    out = []
    for k in range(int(lo), int(hi)):
        s = (nu >= k - 0.45) & (nu <= k + 1 - 0.05)
        if s.sum() < 4:
            continue
        x, v = nu[s], mu[s]
        r = v - np.polyval(np.polyfit(x, v, 1), x)
        near = (x >= k - 0.45) & (x <= k + 0.45)
        out.append(dict(interval=[k, k + 1], amplitude=float(r.max() - r.min()),
                        reset=float(x[near][np.argmin(r[near])]) if near.any() else None))
    return out


def mu_compare(T_target=11.46, out=None):
    """Zhang 2026 (planar tunnelling, 1.06 deg) mu(nu) at T_target against the 11.6 K IPT grid. The theory mu holds
    the uniform Hartree shift (~200 meV over nu = 0..4) that the measurement does not show (~35 meV): only the
    sawtooth is compared, after a linear detrend per interval. The jump at integer nu, not the total, carries the
    correlation physics."""
    from ..io import load_experiment
    e = load_experiment("zhang2026", "fig2c_mu")
    i = int(np.argmin(np.abs(e["T_K"] - T_target)))
    data = _sawtooth(np.asarray(e["nu"], float), np.asarray(e["mu_meV"][i], float), 0, 4)
    rows = []
    for r in theory_index():
        z = np.load(data_dir() / f"theory/ipt/{r['name']}.npz")
        th = _sawtooth(np.round(z["nu"], 3), z["mu"], 0, 4)
        amp = {t["interval"][0]: t["amplitude"] for t in th}
        rows.append(dict(cascade=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], sawtooth=th,
                         amp_ratio=float(np.mean([amp[d["interval"][0]] / max(d["amplitude"], 1e-9)
                                                  for d in data if d["interval"][0] in amp and d["interval"][0] > 0]))))
    rows.sort(key=lambda r: r["amp_ratio"])
    print(f"Zhang 2026 at {e['T_K'][i]} K: " + " | ".join(
        f"[{d['interval'][0]},{d['interval'][1]}) amplitude {d['amplitude']:.1f} meV reset {d['reset']:.2f}"
        for d in data))
    print("theory / data sawtooth amplitude (intervals 1..3), lowest 5 and highest 3 nodes:")
    for r in rows[:5] + rows[-3:]:
        print(f"  {r['cascade']:26s} ratio {r['amp_ratio']:.1f}  resets "
              + ", ".join(f"{t['reset']:.2f}" for t in r["sawtooth"] if t["reset"] is not None))
    res = dict(T_K=float(e["T_K"][i]), data=data, theory=rows)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["features", "blind", "compare", "real", "signatures", "mu"])
    ap.add_argument("--source", nargs="*", default=None,
                    help="blind: 'qmc' or a tbg-ipt sweep folder; compare: tbg-ipt sweep folders to add")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smear", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.what == "features":
        r = features(a.smear, a.out)
        print("QMC:", json.dumps(r["qmc"]))
        for x in r["closest_ipt"]:
            print(f"{x['cascade']:24s} pinned distance {x['pinned_distance']:.2f}  " + json.dumps(x["features"]))
    elif a.what == "real":
        real(a.out)
    elif a.what == "signatures":
        signatures(a.source or [], smear=a.smear, out=a.out)
    elif a.what == "mu":
        mu_compare(out=a.out)
    elif a.what == "compare":
        compare(a.source or [], a.smear, out=a.out)
    else:
        blind(a.n, a.workers, out=a.out, source=(a.source or ["qmc"])[0])


if __name__ == "__main__":
    main()
