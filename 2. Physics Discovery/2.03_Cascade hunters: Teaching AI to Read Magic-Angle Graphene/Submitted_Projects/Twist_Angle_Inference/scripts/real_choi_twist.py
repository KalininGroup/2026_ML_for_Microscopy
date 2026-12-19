"""Lever arm vs twist angle on one device and one gate (Choi et al. 2021). Lab log entry 22.

    PYTHONPATH=src python scripts/real_choi_twist.py --zip ~/ch-data-scout/choi2021/data.zip \
        --work ~/ch-data-scout/choi2021/extracted

Choi et al., Nat. Phys. 17, 1375 (2021), Zenodo 5173159 (CC BY 4.0, data.zip md5
c218a01a2dda111eefca3947bbaa5b9e) release raw Nanonis point spectra: one bias sweep per file at a
fixed gate ('Output 2 (V)'). dI/dV is the lock-in magnitude R = hypot(X, Y): the organisers' Fig4a
uses the Y channel (correlation 1.000000 with our Y), but the lock-in phase can differ between
sessions recorded on different dates, and R is phase-independent (0.99976 against their Fig4a). This
choice was fixed after seeing Fig4a only. The organisers converted only Fig. 4a
(theta = 1.06 deg). The same device (graphite back gate, one hBN thickness) is also measured at
other local twist angles (captions, arXiv:2102.02209):

    Fig4f/g/h/i  1.07 deg, B = 0, T = 2 / 7 / 9.5 / 20 K
    Fig2f/g/h    1.23 / 1.17 / 1.15 deg, B = 8 T
    Fig1c        1.32 deg, B = 7 T, AB site

On one gate the lever arm scales as theta^2 (n_s = 4 / A_moire), so each folder has a prediction from
the organisers' 1.06 deg calibration (1.287 V/nu): 1.287 * (theta / 1.06)^2.

Protocol fixed before any of these folders was opened: `realaxes.py` frozen (unchanged since
672533d), each folder run once, pass = within 5 % of the prediction, a refusal is not a pass. The
loader is first checked against the organisers' own conversion of Fig4a.
"""
import argparse, hashlib, zipfile
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from ch_team.realaxes import fit_gate_axis, fit_tip_gating

ZIP_MD5 = "c218a01a2dda111eefca3947bbaa5b9e"
DV_106 = 1.287
CASES = [("Fig4/Fig4f", 1.07, "0 T, 2 K"), ("Fig4/Fig4g", 1.07, "0 T, 7 K"), ("Fig4/Fig4h", 1.07, "0 T, 9.5 K"),
         ("Fig4/Fig4i", 1.07, "0 T, 20 K"), ("Fig2/Fig2f", 1.23, "8 T"), ("Fig2/Fig2g", 1.17, "8 T"),
         ("Fig2/Fig2h", 1.15, "8 T"), ("Fig1/Fig1c", 1.32, "7 T, AB site")]


def read_sweep(path):
    """One Nanonis .dat: (bias mV, gate V, |lock-in| pA). Gate is the median of 'Output 2 (V)'."""
    lines = Path(path).read_text(errors="replace").splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "[DATA]")
    cols = lines[i + 1].split("\t")
    arr = np.array([[float(x) for x in l.split("\t")] for l in lines[i + 2:] if l.strip()])
    c = {name: arr[:, j] for j, name in enumerate(cols)}
    return (1000 * c["Bias calc (V)"], float(np.median(c["Output 2 (V)"])),
            1e12 * np.hypot(c["LI Demod 1 X (A)"], c["LI Demod 1 Y (A)"]))


def load_folder(d):
    """Assemble a (n_bias, n_gate) map, gate ascending; every sweep must share the bias grid."""
    sweeps = [read_sweep(p) for p in sorted(Path(d).glob("*.dat"))]
    bias = sweeps[0][0]
    assert all(np.allclose(s[0], bias) for s in sweeps), f"{d}: bias grids differ"
    gate = np.array([s[1] for s in sweeps]); D = np.stack([s[2] for s in sweeps], axis=1)
    o = np.argsort(gate, kind="stable")
    return dict(bias=bias, gate=gate[o], didv=D[:, o])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    a = ap.parse_args()
    z, work = a.zip.expanduser(), a.work.expanduser()
    assert hashlib.md5(z.read_bytes()).hexdigest() == ZIP_MD5, "data.zip md5 mismatch"
    with zipfile.ZipFile(z) as zf:
        want = [n for n in zf.namelist() if any(n.startswith(c[0] + "/") for c in CASES + [("Fig4/Fig4a",)])
                and n.endswith(".dat")]
        assert all(not n.startswith("/") and ".." not in n for n in want)
        zf.extractall(work, members=want)

    # loader check against the organisers' conversion of the same folder
    mine = load_folder(work / "Fig4/Fig4a")
    ref = ch.load_experiment("choi2021natphys", "fig4a")
    same_shape = mine["didv"].shape == np.asarray(ref["didv"]).shape
    print(f"loader check, Fig4a vs organisers' npz: shape {mine['didv'].shape} vs {np.asarray(ref['didv']).shape}; "
          f"max|gate diff| {np.max(np.abs(mine['gate'] - ref['gate'])) if same_shape else float('nan'):.2e} V; "
          f"max|bias diff| {np.max(np.abs(mine['bias'] - ref['bias'])) if same_shape else float('nan'):.2e} mV; "
          f"didv corr {np.corrcoef(mine['didv'].ravel(), np.asarray(ref['didv']).ravel())[0, 1] if same_shape else float('nan'):.6f}")
    corr = np.corrcoef(mine["didv"].ravel(), np.asarray(ref["didv"]).ravel())[0, 1]
    assert same_shape and corr > 0.999, "loader does not reproduce the organisers' Fig4a; stop"
    a106 = fit_gate_axis(mine)
    print(f"Fig4a through our loader: dv {a106.dv_per_nu:.3f} (organisers' map gave 1.283; paper 1.287)\n")

    print(f"{'folder':<12} {'theta':>6} {'conditions':<14} {'pred':>6} {'fit':>14} {'err':>7}  verdict")
    for folder, th, cond in CASES:
        pe = load_folder(work / folder)
        pred = DV_106 * (th / 1.06) ** 2
        g = fit_gate_axis(pe)
        if g.dv_per_nu:
            err = g.dv_per_nu / pred - 1
            t = fit_tip_gating(pe, g)
            print(f"{folder:<12} {th:>6.2f} {cond:<14} {pred:6.3f} {g.dv_per_nu:7.3f}±{g.sigma['dv_per_nu']:.3f} "
                  f"{100 * err:+6.1f}%  {'PASS' if abs(err) <= 0.05 else 'FAIL'} ({g.verdict}; gate {pe['gate'][0]:.2f}.."
                  f"{pe['gate'][-1]:.2f} V; tip {t.kappa:+.3f} {t.verdict})")
        else:
            print(f"{folder:<12} {th:>6.2f} {cond:<14} {pred:6.3f} {'-':>14} {'-':>7}  refused: {g.reason} "
                  f"(gate {pe['gate'][0]:.2f}..{pe['gate'][-1]:.2f} V)")


if __name__ == "__main__":
    main()
