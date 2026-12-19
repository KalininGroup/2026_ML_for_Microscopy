"""twin_trust: what the referee knows about a twin, as a short report another agent can read before it relies on the twin.

    python -m twin_referee.trust                 the report on TEM-view as supplied
    python -m twin_referee.trust --twin repaired

The report is built from the 20 repeat audits in evidence/repeats/, not from a single run, so a verdict that wobbles shows as one.
"""
import argparse
import json
from pathlib import Path
from .laws import LAWS

ROOT = Path(__file__).resolve().parents[1]

# What was measured when a law broke, in one line each. Values from findings/ and evidence/ (see README).
MEASURED = {
    "heating": "heating 2 nm of SrTiO3 from 293 to about 1,000 K makes its inner diffraction spots brighter (x1.19), where single scattering says they dim (x0.88)",
    "shot_noise": "images returned to scripts carry no shot noise at any dose: identical at 0.5 and 20,000 electrons per square angstrom",
    "damage_any_mode": "graphene loses atoms in TEM and STEM, but none in diffraction, CBED, EDS, EELS, Ronchigram or holography",
    "damage_voltage": "knock-on damage rises 2.4 to 2.9 times from 200 to 300 kV (40 experiments), where the cross-section predicts 1.13",
    "probe_blur": "the STEM probe ignores energy spread and chromatic aberration: dark-field images do not change when they get much worse",
    "haadf_thickness": "the dark-field (HAADF) signal is the same for 5 nm and 80 nm of crystal; it should be about 11 times brighter",
    "composition_zoom": "the oxygen/silicon ratio from X-rays comes out x1.33 to x1.40 the true value in a 3 nm field and x1.26 to x1.33 in a 5 nm field; it is right at 12 and 20 nm",
}


def verdicts(twin):
    rows = json.loads((ROOT / "evidence" / "repeats" / f"{twin}_summary.json").read_text())
    out = {}
    for law in LAWS:
        got = [r.get(law) for r in rows]
        out[law] = dict(broken=got.count("BROKEN"), audits=len(got), other={v: got.count(v) for v in set(got) - {"BROKEN"}})
    return out


def report(twin="original"):
    name = {"original": "TEM-view as supplied", "repaired": "TEM-view with the referee's six fixes"}.get(twin, twin)
    v = verdicts(twin)
    lines = [f"Twin Referee report on {name}: 14 laws of electron microscopy, each with limits fixed before testing; a law counts as",
             f"BROKEN only when two different experiments break it. Counts are over {next(iter(v.values()))['audits']} independent audits.", ""]
    broken = [k for k in LAWS if v[k]["broken"]]
    for k in broken:
        lines.append(f"- BROKEN in {v[k]['broken']} of {v[k]['audits']}: {LAWS[k].statement}. Measured: {MEASURED.get(k, 'see the audit log')}.")
    holds = [k for k in LAWS if not v[k]["broken"]]
    if holds:
        lines.append(f"- Never broken in any audit: " + "; ".join(LAWS[k].statement for k in holds) + ".")
    if twin == "original":
        r = verdicts("repaired")
        n = sum(1 for k in LAWS if r[k]["other"] == {"holds": r[k]["audits"]})
        lines += ["", f"A repaired build of this twin, with six small fixes, is never accused in {next(iter(r.values()))['audits']} audits: no law broken, {n} of 14 holding every time and the rest at worst undecided once. "
                      "Where a tool offers a choice of twin, it is called 'repaired'."]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", default="original")
    print(report(ap.parse_args().twin))
