"""Lever arm at a second twist angle in the same device, against a theta^2 prediction. Log entry 21.

    PYTHONPATH=src python scripts/real_twist_scaling.py --data ~/ch-data-scout/wong2020

Full filling nu = 4 is one electron per spin/valley per moire cell, n_s = 4 / A_moire, and
A_moire scales as 1/theta^2. On the same gate the lever arm dV_g per nu = e n_s / (4 C_g) therefore
scales as theta^2. Wong et al. 2020 (Zenodo 10.5281/zenodo.3653524, CC BY 4.0) release Extended
Data Fig. 4 maps from the same two devices at other twist angles:

    ext_fig_4a  Device B, 0.85 deg (0.3 % strain), AA site   -> 9.79 * (0.85/1.05)^2 = 6.42 V/nu
    ext_fig_4b  Device A, 1.21 deg (0.2 % strain), AA site   -> 9.48 * (1.21/1.06)^2 = 12.35 V/nu

(file -> caption panel mapping inferred from bias range and setpoint: 4a is panel a, 4b is panel c).
The reference is the authors' topographic twist angle, not a gate tick-label reading, so this is
independent of the calibrations used in entries 18-20. The organisers did not convert these maps.

Pass criterion, fixed before the single run: |dv_fit / dv_pred - 1| <= 5 % (twist angles quoted to
0.01 deg give ~2 %, the base calibration ~2 %, strain differs). A refusal is not a pass.

Downloads are plain numeric text, read with numpy only, into --data (create it empty); md5s are
checked against the values recorded at first download.
"""
import argparse, hashlib, urllib.request
from pathlib import Path
import numpy as np
from ch_team.realaxes import fit_gate_axis, fit_tip_gating

URL = "https://zenodo.org/records/3653524/files/{}?download=1"
MD5 = {"ext_fig_4a_bias": "64ab6b327d7835c7ad2cd6d2fcc31afd", "ext_fig_4a_didv": "1be16ea84a5090e050b8e4fea6bc9b30",
       "ext_fig_4a_gate": "bba26fa1725e078a4a27e8ec5d6c96d6", "ext_fig_4b_bias": "f1c92ccab881036cbe31cc096203736f",
       "ext_fig_4b_didv": "4884285d6cc0b3680f7d64958f5204be", "ext_fig_4b_gate": "11a1fc645dcb786fa64bcb351af6565f"}
CASES = {"4a": ("Device B, 0.85 deg", 9.79 * (0.85 / 1.05) ** 2),
         "4b": ("Device A, 1.21 deg", 9.48 * (1.21 / 1.06) ** 2)}


def fetch(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for name, want in MD5.items():
        p = d / name
        if not p.exists():
            urllib.request.urlretrieve(URL.format(name), p)
        got = hashlib.md5(p.read_bytes()).hexdigest()
        assert got == want, f"{name}: md5 {got} != recorded {want}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    d = ap.parse_args().data.expanduser()
    fetch(d)
    for s, (label, dvp) in CASES.items():
        pe = dict(bias=1000 * np.loadtxt(d / f"ext_fig_{s}_bias"),      # V -> mV
                  gate=np.loadtxt(d / f"ext_fig_{s}_gate"), didv=np.loadtxt(d / f"ext_fig_{s}_didv"))
        a = fit_gate_axis(pe)
        line = f"ext_fig_{s} ({label}): predicted {dvp:.3f} V/nu; {a.verdict} ({a.reason})"
        if a.dv_per_nu:
            err = a.dv_per_nu / dvp - 1
            t = fit_tip_gating(pe, a)
            line += (f"\n    fit {a.dv_per_nu:.3f} +- {a.sigma['dv_per_nu']:.3f} -> {100 * err:+.1f} %  "
                     f"{'PASS' if abs(err) <= 0.05 else 'FAIL'}; edges {a.v_minus4:.2f} / {a.v_plus4:.2f} V; "
                     f"tip gating {t.kappa:+.3f} V/mV ({t.verdict})")
        print(line)


if __name__ == "__main__":
    main()
