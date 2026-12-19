"""B: pinned-window centres in GATE VOLTS, for A's same-device test (Ask 1, option 1; log B-26).

    python scripts/b_window_centres.py --selftest
    python scripts/b_window_centres.py --wong fig1c_high_res --v-cnp 1.36 --dv-per-nu 9.400
    python scripts/b_window_centres.py --fig1f ~/ch-data-scout/oh2021_zenodo/fig1f --v-cnp 1.36 --dv-per-nu 9.400

A's pre-registration (A's log entry 44) uses V_cnp = 1.36 V, 9.400 V/nu for all maps, so the
|nu| <= 3.8 crop cuts every map at the same gate voltage (-34.36 V).

Wong fig1c (2020) and Oh fig1f (2021) are the same device on the same gate, so the gate spacing
between the same two pinned windows should agree. This script only EXTRACTS: it prints window
centres and consecutive spacings in V. The PASS / FAIL / INCONCLUSIVE rule is A's and is written
into A's log before this is run on real data.

Frozen settings, nothing tuned for this test: prepare_real (B-11, crop |bias| <= 40 mV,
|nu| <= numax) and find_pinned_windows (B-6: band within +-5 mV of 0 for >= 2 columns, never
across a reset). Centre = midpoint of first and last pinned column (A: centres, not edges, are
robust to the symmetric widening B-19 found).

The detection itself works in columns and mV, so the gate centres do not depend on the gate->nu
map; nu is used only for the |nu| <= numax crop (checked in --selftest). Wong defaults to the authors'
nominal axis from docs/c_real_matches_40mV.csv (as in B-17) unless --v-cnp/--dv-per-nu are given. fig1f is read with A's loader in
scripts/real_oh_device_b.py (md5-checked); its nu map must be given explicitly.
"""
import argparse, csv, importlib.util
from pathlib import Path
import numpy as np
from ch_team.features import prepare_real, find_pinned_windows

ROOT = Path(__file__).resolve().parents[1]


def window_centres(didv, bias, gate, nu, numax=3.8):
    """Pinned windows of one map, mapped back to gate. Returns a list sorted by gate centre."""
    gate, nu = np.asarray(gate, float), np.asarray(nu, float)
    o = np.argsort(nu)
    to_gate = lambda v: float(np.interp(v, nu[o], gate[o]))      # exact at column positions
    d, b, n = prepare_real(didv, bias, nu, numax=numax)
    out = []
    for w in find_pinned_windows(d, b, n):
        g0, g1 = sorted([to_gate(w["start_nu"]), to_gate(w["end_nu"])])
        out.append(dict(gate_centre_V=(g0 + g1) / 2, gate_start_V=g0, gate_end_V=g1,
                        nu_centre=w["center_nu"], width_nu=w["width"], n_cols=w["n_cols"]))
    return sorted(out, key=lambda r: r["gate_centre_V"])


def report(label, ws):
    print(f"{label}: {len(ws)} window(s)")
    for i, w in enumerate(ws):
        print(f"  W{i}: centre {w['gate_centre_V']:+8.3f} V  (edges {w['gate_start_V']:+.3f}..{w['gate_end_V']:+.3f} V, "
              f"{w['n_cols']} cols, nu_centre {w['nu_centre']:+.2f}, width {w['width_nu']:.2f} nu)")
    c = [w["gate_centre_V"] for w in ws]
    if len(c) > 1:
        print("  consecutive centre spacings: " + ", ".join(f"{b - a:.3f} V" for a, b in zip(c, c[1:])))


# --- synthetic self-test (no real data) -----------------------------------------------------
def _render(gate, bias, windows, dv=9.4, v_cnp=0.0, top=30.0, rate=25.0, sigma=1.5, noise=0.0, seed=0):
    """Sawtooth in gate units: slide down at `rate` mV/nu, pinned at 0 inside each (lo, hi) gate
    window, reset to `top` right after it."""
    nu = (gate - v_cnp) / dv
    e, cur, last = np.empty_like(nu), top, nu[0]
    for j, (g, x) in enumerate(zip(gate, nu)):
        inside = any(lo <= g <= hi for lo, hi in windows)
        just_after = j > 0 and any(lo <= gate[j - 1] <= hi for lo, hi in windows) and not inside
        cur = top if just_after else (0.0 if inside else max(cur - rate * (x - last), 0.0))
        e[j], last = cur, x
    d = np.exp(-0.5 * ((bias[:, None] - e[None, :]) / sigma) ** 2)
    return d + noise * np.random.default_rng(seed).standard_normal(d.shape)


def selftest():
    bias = np.linspace(-60, 60, 241)
    gate = np.round(np.arange(-37.6, -12.0, 0.2), 4)              # ~nu -4..-1.3 at 9.4 V/nu, like fig1f
    truth = [(-33.0, -31.0), (-23.6, -21.2)]                       # two windows, centres -32.0 / -22.4 V
    true_c = [(a + b) / 2 for a, b in truth]
    ok = True
    wide = [(a - 0.6, b + 0.6) for a, b in truth]                    # symmetric widening, same centres
    for label, kw, dv, flip in [("clean, nominal axis", {}, 9.4, False),
                                ("windows widened by 0.6 V each side", dict(windows=wide), 9.4, False),
                                ("noisy (0.1)", dict(noise=0.1), 9.4, False),
                                ("other lever arm 10.5 V/nu", {}, 10.5, False),
                                ("descending gate order", {}, 9.4, True)]:
        d = _render(gate, bias, **{"windows": truth, **kw})
        g = gate[::-1] if flip else gate
        d = d[:, ::-1] if flip else d
        ws = window_centres(d, bias, g, (g - 0.0) / dv, numax=np.inf)
        got = [w["gate_centre_V"] for w in ws]
        good = len(got) == 2 and np.allclose(got, true_c, atol=0.2 + 1e-9)   # within one column
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] {label}: centres {', '.join(f'{x:+.2f}' for x in got)} V "
              f"(truth {true_c[0]:+.2f}, {true_c[1]:+.2f}); spacing "
              f"{(got[1] - got[0]) if len(got) == 2 else float('nan'):.2f} V (truth {true_c[1] - true_c[0]:.2f})")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--wong", help="wong2020 panel, e.g. fig1c_low_res")
    ap.add_argument("--fig1f", help="path to Oh 2021 Fig. 1f (Zenodo 5722484)")
    ap.add_argument("--v-cnp", type=float, help="gate at nu=0, V (only used for the nu crop); required for fig1f, "
                                                "overrides the authors' nominal axis for --wong")
    ap.add_argument("--dv-per-nu", type=float, help="V per unit nu (only used for the nu crop); as --v-cnp")
    ap.add_argument("--numax", type=float, default=3.8)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.wong:
        import cascade_hunters as ch
        from cascade_hunters.io import gate_to_nu
        row = next(r for r in csv.DictReader(open(ROOT / "docs" / "c_real_matches_40mV.csv"))
                   if r["dataset"] == "wong2020" and r["panel"] == a.wong)
        x = ch.load_experiment("wong2020", a.wong)
        gate = np.asarray(x["gate"], float)
        v_cnp = float(row["v_cnp_nom"]) if a.v_cnp is None else a.v_cnp         # A's entry 44: 1.36 V
        dv = float(row["dv_per_nu_nom"]) if a.dv_per_nu is None else a.dv_per_nu  # A's entry 44: 9.400 V/nu
        nu = gate_to_nu(gate, V_cnp=v_cnp, dV_per_nu=dv)
        report(f"wong2020/{a.wong}", window_centres(x["didv"], x["bias"], gate, nu, a.numax))
    if a.fig1f:
        if a.v_cnp is None or a.dv_per_nu is None:
            ap.error("--fig1f needs --v-cnp and --dv-per-nu (from A's rule)")
        spec = importlib.util.spec_from_file_location("real_oh_device_b", ROOT / "scripts" / "real_oh_device_b.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        bias, gate, D = m.load(a.fig1f)
        report("oh2021/fig1f", window_centres(D, bias, gate, (gate - a.v_cnp) / a.dv_per_nu, a.numax))


if __name__ == "__main__":
    main()
