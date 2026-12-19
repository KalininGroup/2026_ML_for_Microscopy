"""Recompute every number the write-up quotes, from the files under results/, and save them with their sources.

    python scripts/claims.py          # prints the table and writes results/claims.json

Nothing here is typed in by hand except the wording of each claim. Where the README or the summary rounds a number, the
check below compares the rounded text with the recomputed value, and the script exits with an error if one disagrees.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TOL = {"CsUnc": 0.05, "Cc": 0.15, "dE": 0.08, "convTEM": 0.015, "magCal": 0.005, "camLCal": 0.005, "scanAspect": 0.005,
       "ellip": 0.003, "ellipAng": 5.0, "sourceSize": 0.1, "scanShear": 0.3}
IDENT = ["CsUnc", "convTEM", "magCal", "camLCal", "ellip", "ellipAng", "sourceSize", "scanAspect", "scanShear"]
CLAIMS = []


def add(key, claim, value, source):
    CLAIMS.append(dict(key=key, claim=claim, value=value, source=source))


def load(name):
    return json.loads((RES / name).read_text())


def main():
    prof, fit, chk = load("mystery-A.profile.json"), load("mystery-A.fit.json"), load("checks.json")
    sd = fit["sd"]
    add("trackA", "mystery-A: value and 1 sd of each parameter",
        {k: [prof[k], sd.get(k)] for k in TOL} | {"focal_spread_A": [fit["tem"]["focal_spread_A"], sd["focal_spread_A"]]},
        "results/mystery-A.profile.json, mystery-A.fit.json")
    add("deviance", "mystery-A: Poisson deviance per pixel, TEM / STEM / diffraction",
        [round(fit[k]["deviance_per_px"], 4) for k in ("tem", "stem", "diffraction")], "results/mystery-A.fit.json")
    sp = fit["focal_spread_split"]
    add("split", "Cc and dE submitted, and the 68 % interval of Cc and dE on the curve",
        dict(Cc=sp["Cc"], dE=sp["dE"], Cc_68=[sp["Cc_posterior_16_50_84"][0], sp["Cc_posterior_16_50_84"][2]],
             dE_68=[sp["dE_posterior_16_50_84"][0], sp["dE_posterior_16_50_84"][2]],
             expected_mean_score_of_pair=sp["expected_mean_score_of_pair"]), "results/mystery-A.fit.json")
    ridge = [r["deviance"] for r in chk["cc_de"]["ridge"]]
    across = {a["Cc_factor"]: a["deviance"] - [b for b in chk["cc_de"]["across"] if b["Cc_factor"] == 1.0][0]["deviance"]
              for a in chk["cc_de"]["across"]}
    add("ridge", "deviance at five points along the curve of constant D (all equal?), largest image difference, cost of moving Cc by 5 %",
        dict(equal=len(set(ridge)) == 1, value=ridge[0], max_image_difference=chk["cc_de"]["max_abs_image_difference_same_D"],
             cost_minus_5=across[0.95], cost_plus_5=across[1.05], cos_Cc_dE=chk["visibility"]["cos_tem_change_Cc_vs_dE"]),
        "results/checks.json")
    m = chk["magcal_from_tem"]
    add("magcal", "magCal from the focal series alone, its sd, the final answer, and the first STEM-only estimate",
        dict(tem_only=m["magCal_tem"], sd=m["sd"], final=fit["stem"]["magCal"], stem_first=m["magCal_stem_first"]), "results/checks.json")
    add("thickness", "HAADF image change between 5 and 40 nm (relative)", chk["haadf_thickness"]["max_rel_difference_5_vs_40nm"],
        "results/checks.json")

    # the cache trap
    c = load("cache_demo.json")
    one, fresh, off = np.array(c["one_process"]), np.array(c["fresh_process"]), np.array(c["offsets"])
    i0 = int(np.argmin(fresh))
    floor = off[one <= one.min() + 0.5]
    add("cache", "cache demonstration: minimum of the fresh sweep (offset), its rise for 2e-5, largest difference at the same "
        "settings, width of the floor in one process, jumps",
        dict(fresh_minimum_offset=float(off[i0]), rise_2e5=float(fresh[i0 + 1] - fresh[i0]), max_difference=float(np.abs(one - fresh).max()),
             floor=[float(floor.min()), float(floor.max())], jumps=int(sum(abs(a - b) > 0.5 for a, b in zip(one[1:], one[:-1])))),
        "results/cache_demo.json")

    # synthetic instruments, paired
    v1 = load("synthetic_v1_c.json")[:3] + load("synthetic_v1_d.json")[:3]
    v2 = load("synthetic_c2.json") + load("synthetic_d2.json")
    assert all(abs(a["truth"]["Cc"] - b["truth"]["Cc"]) < 1e-12 for a, b in zip(v1, v2)), "the pairs must be the same instruments"
    per = lambda rows, k: [r["score"]["per_parameter"][k] for r in rows]
    mean9 = lambda rows: float(np.mean([np.mean([r["score"]["per_parameter"][k] for k in IDENT]) for r in rows]))
    med9 = lambda rows: float(np.median([r["score"]["per_parameter"][k] for r in rows for k in IDENT]))
    err = lambda rows, k: [r["fit"][k] - r["truth"][k] for r in rows]
    z = []
    for r in v2:
        for k in ("CsUnc", "convTEM", "magCal", "camLCal", "ellip", "sourceSize", "scanAspect", "scanShear"):
            z.append((r["fit"][k] - r["truth"][k]) / r["sd"][k])
        z.append((r["D_fit"] - r["D_true"]) / r["sd"]["focal_spread_A"])
    z = np.array(z)
    add("synthetic", "six paired synthetic instruments: the nine identifiable parameters (mean, median), before and after",
        dict(n=len(v2), mean9_v1=mean9(v1), mean9_v2=mean9(v2), median9_v1=med9(v1), median9_v2=med9(v2)),
        "results/synthetic_v1_c.json, _v1_d (first 3), synthetic_c2.json, _d2")
    add("synthetic_errors", "largest |error| of magCal and scanAspect, before and after",
        dict(magCal_v1=[float(min(map(abs, err(v1, "magCal")))), float(max(map(abs, err(v1, "magCal"))))],
             magCal_v2=float(max(map(abs, err(v2, "magCal")))), scanAspect_v1=float(max(map(abs, err(v1, "scanAspect")))),
             scanAspect_v2=float(max(map(abs, err(v2, "scanAspect"))))), "same")
    add("synthetic_conv", "convTEM: median and lowest score, and the range of its reported sd",
        dict(median=float(np.median(per(v2, "convTEM"))), lowest=float(min(per(v2, "convTEM"))),
             sd_range=[float(min(r["sd"]["convTEM"] for r in v2)), float(max(r["sd"]["convTEM"] for r in v2))]), "same")
    add("synthetic_z", "error / reported sd over the identifiable values (and D): n, rms, within 1, within 2",
        dict(n=int(z.size), rms=float(np.sqrt(np.mean(z ** 2))), within1=int((abs(z) < 1).sum()), within2=int((abs(z) < 2).sum())), "same")
    add("synthetic_ccde", "median scores of Cc and dE, and totals",
        dict(Cc=float(np.median(per(v2, "Cc"))), dE=float(np.median(per(v2, "dE"))),
             totals=[r["score"]["total"] for r in v2], totals_v1=[r["score"]["total"] for r in v1]), "same")
    exp = (mean9(v2) * 9 + 2 * sp["expected_mean_score_of_pair"]) / 11
    add("expected", "expected mystery-A total: synthetic mean on the nine and the expected score of the Cc/dE pair", exp, "derived")

    # cross-examination
    for tag in ("crossexam", "crossexam_fix01", "crossexam_fix04", "crossexam_fix05"):
        r = load(f"{tag}.json")
        w = r["rows"]
        add(tag, f"{tag}: focal spread (truth, fitted, ratio), convTEM, sourceSize, CsUnc, geometry shift / tolerance, deviance",
            dict(D=[w["focal_spread_A"]["truth"], w["focal_spread_A"]["fitted"], w["focal_spread_A"]["fitted"] / w["focal_spread_A"]["truth"]],
                 convTEM=[w["convTEM"]["truth"], w["convTEM"]["fitted"]], sourceSize=[w["sourceSize"]["truth"], w["sourceSize"]["fitted"]],
                 CsUnc=[w["CsUnc"]["truth"], w["CsUnc"]["fitted"], abs(w["CsUnc"]["shift"]) / TOL["CsUnc"]],
                 geometry_max_fraction_of_tolerance=max(abs(w[k]["shift"]) / TOL[k] for k in ("magCal", "camLCal", "scanAspect", "ellip", "scanShear")),
                 deviance=[round(r["deviance_per_px"][k], 3) for k in ("tem", "stem", "diffraction")]), f"results/{tag}.json")

    # track B
    tb, tw = load("trackb.json"), load("trackb_twin.json")
    g = tb["geometry"]
    smallest = min(r["sourceSize"] for r in tw["twin"])
    add("trackb", "real graphene: pixel, field, aspect, shear, frames used, column FWHM, Z exponents, Si atoms",
        dict(pixel_A=tw["pixel_A_real"], field_nm=g["fov_nm"]["mean"], aspect=[g["scanAspect"]["mean"], g["scanAspect"]["sd"]],
             shear=[g["scanShear"]["mean"], g["scanShear"]["sd"]], frames_used=tb["geometry_frames_used"],
             fwhm=[tw["real_fwhm_A"]["mean"], tw["real_fwhm_A"]["sd"]], z_integrated=[tw["real_z_exponent_integrated"]["mean"],
             tw["real_z_exponent_integrated"]["sd"]], z_peak=[tw["real_z_exponent"]["mean"], tw["real_z_exponent"]["sd"]],
             n_si=tw["real_z_exponent"]["n_si"], si_over_c=2 ** 0 * (14 / 6) ** tw["real_z_exponent_integrated"]["mean"]),
        "results/trackb.json, trackb_twin.json")
    add("trackb_twin", "TEM-view graphene: sharpest column FWHM, Z exponent and Si/C at the smallest source size",
        dict(sharpest=tw["sharpest_twin_fwhm_A"], z_smallest=[r["z_exponent_integrated"] for r in tw["twin"] if r["sourceSize"] == smallest],
             si_c_smallest=[r["si_c_ratio"] for r in tw["twin"] if r["sourceSize"] == smallest],
             z_all=[min(r["z_exponent_integrated"] for r in tw["twin"]), max(r["z_exponent_integrated"] for r in tw["twin"])]),
        "results/trackb_twin.json")

    if (RES / "sources_check.json").exists():
        sc = load("sources_check.json")
        add("sources", "live literature check through Valency MCP Bond: sources, resolve, DOI matches, our authors on record, found again, problems",
            dict(checked=sc["checked"], sources=sc["sources"], resolve=sc["resolve"], doi_matches=sc["doi_matches"],
                 our_authors=sc["our_authors_all_on_record"], found_again=sc["found_again_by_stored_search"],
                 ranks=[r["rank_in_search"] for r in sc["rows"]], problems=sc["attribution_problems"], log_intact=sc["log_intact"]),
            "results/sources_check.json, results/sources_ledger.jsonl")
    out = {c["key"]: c for c in CLAIMS}
    (RES / "claims.json").write_text(json.dumps(out, indent=1) + "\n")
    for c in CLAIMS:
        print(f"[{c['key']}] {c['claim']}\n      {json.dumps(c['value'])[:600]}\n      <- {c['source']}")
    return out


def check_text(out):
    """The numbers as the README and the summary print them, against the recomputed values."""
    text = (ROOT / "README.md").read_text() + (ROOT / "docs" / "summary.md").read_text()
    v = lambda k: out[k]["value"]
    s = v("synthetic")
    expect = {
        f"{s['mean9_v2']:.1f}": "mean of the nine, final", f"{s['mean9_v1']:.1f}": "mean of the nine, first version",
        f"{s['median9_v2']:.1f}": "median of the nine", f"{v('synthetic_z')['rms']:.2f}": "rms of error / sd",
        f"{v('synthetic_z')['within1']} of the 54": "within one sd", f"{v('trackb')['pixel_A']:.4f}": "graphene pixel",
        f"{v('trackb')['fwhm'][0]:.3f}": "real column width", f"{v('crossexam')['D'][1]:.1f}": "cross-examined focal spread",
        f"{v('crossexam')['deviance'][0]:.2f}": "cross-examined TEM deviance", f"{v('magcal')['stem_first']:.6f}": "first STEM-only magCal",
        f"{v('magcal')['tem_only']:.6f}": "magCal from TEM alone",
    }
    missing = [f"{t} ({why})" for t, why in expect.items() if t not in text]
    bad = []
    if not re.search(r"Totals\*\* run from %.1f to %.1f" % (min(s_ := v("synthetic_ccde")["totals"]), max(s_)), text):
        bad.append("totals range")
    return missing + bad


if __name__ == "__main__":
    out = main()
    problems = check_text(out)
    if problems:
        print("\nNOT FOUND IN THE TEXT:", problems)
        sys.exit(1)
    print("\nEvery checked number in README.md and docs/summary.md matches the recomputed value.")
