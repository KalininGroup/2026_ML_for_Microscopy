"""Oh et al. 2021, Fig. 1f: Device B, which is Device A of Wong et al. 2020 (Oh 2021, Methods: "As Device B is
Device A from Ref. 20"; Ref. 20 = Wong et al., Nature 582, 198 (2020)). 1.06 deg, 0.1 % heterostrain, ~200 mK.

The hackathon dataset ships only Oh's Fig. 1c,d, which come from Oh's *Device A* (1.13 deg, 0.4 % strain): a different
sample from Wong 2020. Fig. 1f is the only public map of the Wong device in Oh 2021, so it is the one that gives the
"same device, two measurements" consistency test. This script downloads it from the authors' Zenodo record
(10.5281/zenodo.5722484, the same record the official converter uses for Fig. 1c,d), applies the official converter's
format conversion (triplets -> complete grid, V_s V -> mV, no other processing), and writes a local dataset folder
that `explore.py` reads like an official one:

    python scripts/fetch_oh_deviceB.py --out data_local/oh2021_deviceB
    python -m cascade_hunters.hunt.explore data_local/oh2021_deviceB fig1f --channel didv --out explore/oh2021_deviceB_fig1f

Gate calibration: Oh 2021 gives none for Device B; Wong 2020's (same device, same Si back gate) is used as the prior
centre, and the fit refines it (explore.priors: V_cnp +-0.5 V, lever +-5 %). The zero-bias minima at nu = -2, -3 are
printed as a check of that calibration.
"""
import argparse, json, urllib.request
from pathlib import Path
import numpy as np

URL = "https://zenodo.org/records/5722484/files/{}?download=1"
WONG_CAL = {"source": "Wong 2020 Fig. 1d calibration (same device, same Si back gate; Oh 2021 gives none for Device B)",
            "V_g_nu_minus4": -37.2, "V_g_nu_plus4": 38.6, "V_g_cnp": 0.7, "V_per_nu": 9.48}


def load_triplets(path):
    """(V_s [V], V_g [V], dI/dV) rows -> complete regular grid, asserted (as tbg-ipt scripts/convert_experiments.py)."""
    a = np.loadtxt(path)
    b = np.unique(np.round(a[:, 0] * 1e3, 4)); g = np.unique(np.round(a[:, 1], 4))
    assert a.shape[0] == b.size * g.size, "grid not complete"
    M = np.full((b.size, g.size), np.nan)
    filled = np.zeros(M.shape, bool)
    i, j = np.searchsorted(b, np.round(a[:, 0] * 1e3, 4)), np.searchsorted(g, np.round(a[:, 1], 4))
    M[i, j] = a[:, 2]; filled[i, j] = True
    assert filled.all(), "grid point missing"
    # the record itself has NaN values (Fig. 1f: 161 of them, all in the first gate column V_g = -36.6 V): drop
    # every gate column that holds one, and say so
    bad = np.isnan(M).any(0)
    if bad.any():
        print(f"dropped {bad.sum()} gate column(s) with NaN values in the record: V_g = {g[bad].tolist()}")
    return b, g[~bad], M[:, ~bad]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_local/oh2021_deviceB")
    ap.add_argument("--raw", default=None, help="already downloaded Zenodo file 'fig1f' (skips the download)")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = Path(a.raw) if a.raw else out / "fig1f.zenodo.txt"
    if not raw.exists():
        urllib.request.urlretrieve(URL.format("fig1f"), raw)
    b, g, M = load_triplets(raw)
    np.savez_compressed(out / "fig1f.npz", bias=b, gate=g, didv=M)
    pm = {"description": "Oh 2021 Fig. 1f: dI/dV(V_s, V_g) at an AA site, Device B (= Wong 2020 Device A), "
                         "V_g -36.6..-10 V (nu ~ -3.9..-1.1)",
          "source_files": ["fig1f"], "temperature_K": 0.2, "twist_angle_deg": 1.06, "heterostrain_percent": 0.1,
          "site": "AA", "field_T": 0, "gate_to_filling": WONG_CAL,
          "units": {"bias": "mV", "gate": "V", "didv": "arbitrary (as stored)"},
          "note": "setpoint and lock-in of Device B not in the record; no lock-in prior is used. The record's "
                  "first gate column (V_g = -36.6 V) holds NaN values and is dropped."}
    meta = {"id": "oh2021_deviceB", "paper": "M. Oh et al., Nature 600, 240-245 (2021)",
            "doi": "10.1038/s41586-021-04121-x", "data_doi": "10.5281/zenodo.5722484",
            "changes": "triplets -> complete grid, V_s V -> mV, axes sorted, gate columns with NaN dropped; no other processing",
            "panels": {"fig1f": pm}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    # check of the borrowed calibration: zero-bias conductance minima vs the integers it predicts
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    z = M[np.abs(b) <= 1.5].mean(0) / np.median(M, 0)
    zs = gaussian_filter1d(z, 2)
    mins, pr = find_peaks(-zs, prominence=0.05)
    nu = (g - WONG_CAL["V_g_cnp"]) / WONG_CAL["V_per_nu"]
    print(f"wrote {out}: {M.shape} (bias {b.min():g}..{b.max():g} mV, gate {g.min():g}..{g.max():g} V)")
    print("zero-bias minima: " + ", ".join(f"V_g {g[i]:.1f} V -> nu {nu[i]:+.2f} (prominence {p:.2f})"
                                           for i, p in zip(mins, pr["prominences"])))


if __name__ == "__main__":
    main()
