"""Write docs/defence.md: for each law TEM-view breaks, the law, its limits and their source, where it is applied, what the twin gave
in 20 repeat audits, and what TEM-view's own documentation says.

    python scripts/claims.py && python scripts/defence_sheet.py

Laws, limits and sources come from twin_referee/laws.py, values from evidence/claims.json, searches from evidence/valency/provenance.json.
Only the documentation notes are written by hand: they were checked against TEM-view's README at commit 54f8bba.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from twin_referee.laws import LAWS  # noqa: E402

SPECIMEN = {"sto": "SrTiO3", "si": "Si", "au": "gold on carbon"}
MODE = {"tem": "TEM", "stem": "STEM", "diff": "diffraction", "eds": "EDS", "eels": "EELS", "cbed": "CBED", "oah": "off-axis holography"}

FINDINGS = [  # finding, law, claim ids from evidence/claims.json, documentation status, documentation note
    ("1. Heated atoms gain weight", "heating", ["heating", "heating_sto_80", "heating_si_300"], "Contradicts its documentation",
     "README line 24 says the atomic-vibration model (Einstein model, rms amplitude from 0.047 A at zero point to 0.15 A at 1,000 K) "
     "gives atom width and Debye-Waller damping in images, diffraction and CBED."),
    ("1, same cause. Composition changes with zoom", "composition_zoom", ["composition_3nm", "composition_5nm", "composition_12nm"],
     "Not documented", "Nothing found."),
    ("2. No shot noise for scripts", "shot_noise", ["noise_tem_20", "noise_tem_400", "noise_stem_100", "images_identical"],
     "Contradicts its documentation, for scripted images",
     "README line 92 says the realistic view has Poisson shot noise, grayscale detectors and accumulating counts. A script that asks for "
     "realistic mode gets identical images at 0.5 and 20,000 e/A2, and the autofocus scorer's \"dose used\" reads 0 in all 360 scored runs "
     "(evidence/m1/dose_tables.json)."),
    ("3. Damage stops outside imaging", "damage_any_mode", ["damage_diff", "damage_eels", "damage_stem", "damage_modes_zero"],
     "Partly documented",
     "README line 14 says that above about 86 kV the beam knocks carbon atoms out of graphene in TEM/STEM. Nothing says the other modes "
     "are free of damage, so the finding is about what an agent or a student learns from them."),
    ("4. The probe stays sharp", "probe_blur", ["probe_80kV", "probe_200kV"], "Partly documented",
     "README line 48: the calibration table lists energy spread, Cc and focal spread under TEM and in-line holography only."),
    ("5. Thickness vanishes", "haadf_thickness", ["haadf_5_20", "haadf_10_40", "haadf_20_80", "haadf_5_80"], "Not documented",
     "Nothing found in the README. The exported arrays are labelled in arbitrary units in js/export.js; nothing says that each dark-field "
     "image is scaled to its own maximum."),
    ("6. Damage rises too fast", "damage_voltage", ["damage_voltage_tem", "damage_voltage_stem"], "Not documented",
     "README line 14 gives the threshold, about 86 kV; nothing describes how fast damage grows above it. Fix 06 uses the same "
     "McKinley-Feshbach formula as the law, so a pass after the fix shows consistency, not independent proof."),
]


VALUE = {
    "heating": "the dimming on heating over the dimming single scattering predicts",
    "composition_zoom": "the O/Si ratio in the small field over the ratio in a 20 nm field",
    "shot_noise": "the image noise over Poisson noise for the same number of electrons",
    "damage_any_mode": "the atoms lost over the atoms lost in TEM with the same beam",
    "probe_blur": "the fall in lattice contrast over the fall that wave optics predicts",
    "haadf_thickness": "the thick-over-thin dark-field ratio over the multislice ratio",
    "damage_voltage": "the rise in damage from 200 to 300 kV over the rise the cross-sections predict",
}


def rng(v):
    return f"{v[0]:g} to {v[1]:g}" if isinstance(v, tuple) else ", ".join(f"{x:g}" for x in v[:-1]) + f" and {v[-1]:g}" if len(v) > 1 else f"{v[0]:g}"


def scope(s):
    out = []
    for k, v in s.items():
        if k == "specimen":
            out.append(" and ".join(SPECIMEN.get(x, x) for x in v))
        elif k == "mode":
            out.append(", ".join(MODE.get(x, x) for x in v))
        elif k == "thickness_nm":
            out.append(f"{rng(v)} nm thick")
        elif k == "kV":
            out.append(f"{rng(v)} kV")
        elif k == "T_hot":
            out.append(f"heated to {rng(v)} K")
        elif k == "dose":
            out.append(f"{rng(v)} e/A2")
        elif k == "convergence_mrad":
            out.append(f"convergence {rng(v)} mrad")
        elif k == "Cc_mm":
            out.append(f"Cc {rng(v)} mm")
        elif k == "dE_eV":
            out.append(f"energy spread {rng(v)} eV")
        elif k == "t1_nm":
            out.append(f"a thin crystal of {rng(v)} nm")
        elif k == "t2_nm":
            out.append(f"against a thick one of {rng(v)} nm")
        elif k == "fov_nm":
            out.append(f"fields of view {rng(v)} nm, against 20 nm")
        else:
            out.append(f"{k} {v}")
    return "; ".join(out)


def main():
    claims = {c["id"]: c for c in json.loads((ROOT / "evidence" / "claims.json").read_text())}
    prov = json.loads((ROOT / "evidence" / "valency" / "provenance.json").read_text())["rows"]
    lines = ["# Physics defence sheet", "",
             "For each law that TEM-view breaks: the law, the allowed range and what it rests on, where the referee applies it, what TEM-view",
             "gave in 20 repeat audits, and what TEM-view's own documentation says. Written by `scripts/defence_sheet.py` from",
             "`twin_referee/laws.py`, `evidence/claims.json` and `evidence/valency/provenance.json`. Only the documentation notes are written by",
             "hand; they were checked against TEM-view's README at commit 54f8bba, and the line numbers refer to it.", ""]
    for title, law, ids, status, note in FINDINGS:
        x = LAWS[law]
        lo, hi = x.band
        src = "; ".join(f"[{c['text']}]({c['url']})" for c in x.cites)
        lines += [f"## {title}: {status.lower()}", "",
                  f"- **Law:** {x.statement}. Allowed: {VALUE[law]}, between {lo:.2g} and {hi:.2g}.",
                  f"- **Why that range:** {x.why_band} Sources: {src}.",
                  f"- **Applied to:** {scope(x.scope)}. Outside this the referee refuses the experiment.",
                  "- **TEM-view, 20 repeat audits:**"]
        for i in ids:
            c = claims[i]
            v = c["value"] if isinstance(c["value"], str) else json.dumps(c["value"])
            lines.append(f"  - {c['claim']}: {v} (`{c['evidence'].split(' ...')[0].replace('original_01', 'original_*').replace(' (reproduction output)', '')}`)")
        lines += [f"- **TEM-view's own documentation:** {note}", ""]
    lines += ["## Where every limit comes from", "",
              "Valency MCP found each reference with the search stored beside its law in `twin_referee/laws.py`. All 14 searches were run again",
              "on 17 December 2026 to record a request id for each; every cited paper is in the top five of its own search.", "",
              "| Laws | Reference | Rank in its search | Valency request id |", "| --- | --- | --- | --- |"]
    seen = {}
    for r in prov:
        seen.setdefault(r["reference"], dict(r, laws=[]))["laws"].append(r["law"])
    for v in seen.values():
        lines.append(f"| {', '.join(v['laws'])} | [{v['reference']}]({v['url']}) | {v['rank_in_top5']} of 5 | `{v['valency_request_id']}` |")
    (ROOT / "docs" / "defence.md").write_text("\n".join(lines) + "\n")
    print("docs/defence.md", sum(len(l.split()) for l in lines), "words")


if __name__ == "__main__":
    main()
