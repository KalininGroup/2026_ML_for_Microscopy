"""Were the SE and BSE images of each region taken in one scan or in separate scans?

Indirect check from the acquisition metadata only (no images, no labels, no model):
if two images come from the same scan, the logged chamber pressure should be identical.
For each of the 12 challenge regions (Helios NanoLab, 10 kV) compare the pressure of
SE and BSE at the same dwell, and of the two SE images (high and low dwell) as a reference.

Writes results/data_checks/scan_pressure_check.csv and .md.
Usage: python scripts/scan_pressure_check.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "raw" / "Metadata_All_Samples.xlsx"
OUT = ROOT / "results" / "data_checks"


def main() -> None:
    df = pd.read_excel(META)
    df = df[df["SEM"].str.contains("NanoLab", case=False) & (df["Voltage"] == 10000)]
    df = df[df["Detector"].isin(["SE", "BSE"])]
    rows = []
    for (sample, kind, etch), g in df.groupby(["Sample", "Kind", "Etching"]):
        p = {(r["Detector"], r["Dwell Time cat"]): r["Chamber Pressure"] for _, r in g.iterrows()}
        f = {(r["Detector"], r["Dwell Time cat"]): int(r["File Name"]) for _, r in g.iterrows()}
        if len(p) != 4:
            raise SystemExit(f"{sample} {kind} {etch}: expected 4 SE/BSE images, found {sorted(p)}")
        rows.append({
            "region": f"{sample}_{kind}_{etch}",
            "files_se_high_se_low_bse_high_bse_low": " / ".join(str(f[k]) for k in [("SE", "high"), ("SE", "low"), ("BSE", "high"), ("BSE", "low")]),
            "p_se_high": p[("SE", "high")], "p_se_low": p[("SE", "low")],
            "p_bse_high": p[("BSE", "high")], "p_bse_low": p[("BSE", "low")],
            "se_high_eq_se_low": p[("SE", "high")] == p[("SE", "low")],
            "se_low_eq_bse_low": p[("SE", "low")] == p[("BSE", "low")],
            "se_high_eq_bse_high": p[("SE", "high")] == p[("BSE", "high")],
        })
    t = pd.DataFrame(rows).sort_values("region")
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "scan_pressure_check.csv", index=False)

    n = len(t)
    differ_any = int((~t["se_low_eq_bse_low"] | ~t["se_high_eq_bse_high"]).sum())
    lines = [
        "# SE and BSE: one scan or separate scans? (metadata only)",
        "",
        "Logged chamber pressure (Pa, as in `data/raw/Metadata_All_Samples.xlsx`) of the four challenge views, Helios NanoLab, 10 kV.",
        "Identical pressure is necessary, not sufficient, for two images to come from one scan.",
        "",
        "| Region | Files (SE-h / SE-l / BSE-h / BSE-l) | SE-h | SE-l | BSE-h | BSE-l | SE-h = SE-l | SE-l = BSE-l | SE-h = BSE-h |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"| {r.region} | {r.files_se_high_se_low_bse_high_bse_low} | {r.p_se_high:.4g} | {r.p_se_low:.4g} | "
            f"{r.p_bse_high:.4g} | {r.p_bse_low:.4g} | {'yes' if r.se_high_eq_se_low else 'no'} | "
            f"{'yes' if r.se_low_eq_bse_low else 'no'} | {'yes' if r.se_high_eq_bse_high else 'no'} |"
        )
    lines += [
        "",
        f"- SE high and SE low have the same pressure in {int(t['se_high_eq_se_low'].sum())} of {n} regions.",
        f"- SE and BSE at the same dwell differ in at least one dwell in {differ_any} of {n} regions "
        f"(low dwell differs in {int((~t['se_low_eq_bse_low']).sum())}, high dwell in {int((~t['se_high_eq_bse_high']).sum())}).",
        "- Reading: if the logged pressure is a snapshot taken at acquisition, SE and BSE images with different pressures were not recorded in one scan. Matching pressures say nothing: SE high and SE low are certainly separate scans, yet match in 11 of 12 regions.",
    ]
    (OUT / "scan_pressure_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
