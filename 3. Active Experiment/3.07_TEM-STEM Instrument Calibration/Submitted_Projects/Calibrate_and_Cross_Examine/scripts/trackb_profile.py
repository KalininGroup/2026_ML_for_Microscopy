"""Writes trackb-graphene.profile.json: what the real graphene microscope of challenge 2.2 tells a TEM-view profile.

Only the scan geometry and the scale can be read from these frames (there is no focal series). The source size is set
to the smallest TEM-view allows, because even there its columns are wider than the real ones; the notes say what no
profile can hold.

    python scripts/trackb_profile.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calib37 import twin as T  # noqa: E402

RES = ROOT / "results"


def main():
    tb = json.loads((RES / "trackb.json").read_text())
    tw = json.loads((RES / "trackb_twin.json").read_text())
    g = tb["geometry"]
    field_nm, label_nm = g["fov_nm"]["mean"], 16.0
    prof = dict(T.base_profile())
    prof.update(name="Nion UltraSTEM 200 of the challenge 2.2 graphene video (Twin Referee, track B)",
                magCal=round(field_nm / label_nm, 4), scanAspect=round(g["scanAspect"]["mean"], 4),
                scanShear=round(g["scanShear"]["mean"], 2), sourceSize=0.05)
    prof["calibrated"] = {"lattice": {
        "magCal": prof["magCal"], "scanAspect": prof["scanAspect"], "scanShear": prof["scanShear"], "d": 1.42,
        "source": f"{tb['source']}; graphene C-C bonds as the ruler, {g['scanAspect']['n']} frames"}}
    prof["notes"] = {
        "magCal": f"true field {field_nm:.2f} nm over the 16 nm the challenge notebook states (pixel {tw['pixel_A_real']:.4f} A)",
        "scanAspect": f"mean over frames; frame-to-frame sd {g['scanAspect']['sd']:.4f}, larger than the challenge tolerance",
        "scanShear": f"mean over frames; frame-to-frame sd {g['scanShear']['sd']:.2f} deg",
        "sourceSize": (f"the smallest TEM-view allows: even there its carbon columns are {min(tw['sharpest_twin_fwhm_A'].values()):.3f} A "
                       f"wide, the real ones {tw['real_fwhm_A']['mean']:.3f} A"),
        "not representable": ("100 kV (TEM-view offers 80, 200, 300); a HAADF inner angle other than 3x the convergence angle; "
                              f"the real Si/C contrast (Z exponent {tw['real_z_exponent_integrated']['mean']:.2f}, TEM-view about 1.7); "
                              "scan distortion that changes from frame to frame"),
        "not measured": "Cs, Cc, dE, convTEM, camLCal and ellipticity: these frames hold no focal series or diffraction"}
    (ROOT / "trackb-graphene.profile.json").write_text(json.dumps(prof, indent=1) + "\n")
    print({k: prof[k] for k in ("magCal", "scanAspect", "scanShear", "sourceSize")})


if __name__ == "__main__":
    main()
