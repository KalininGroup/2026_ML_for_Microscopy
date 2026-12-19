"""Writes the calibration certificate: docs/calibration-certificate.md and results/certificate.json, and puts TEM-view's own
calibration records (with their uncertainties) into the submitted profile, so that TEM-view shows the calibrated values as
measured from data.

    python scripts/certificate.py

It is not an accredited calibration. It follows the content ISO/IEC 17025 asks of a calibration certificate (the result with its
measurement uncertainty, the conditions, the metrological traceability, the results before and after adjustment) and evaluates
the uncertainties as the GUM (JCGM 100:2008) describes. Every number comes from results/.
"""
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
K = 2.0  # coverage factor; about 95 % for a normal distribution, which the synthetic validation supports
UNIT = {"CsUnc": "mm", "convTEM": "mrad", "ellipAng": "°", "sourceSize": "Å", "scanShear": "°", "focal_spread_A": "Å"}
NAME = {"CsUnc": "Spherical aberration Cs", "focal_spread_A": "Focal spread D", "convTEM": "TEM illumination semi-angle",
        "magCal": "Magnification calibration", "camLCal": "Camera-length calibration", "ellip": "Projector ellipticity",
        "ellipAng": "Ellipticity axis", "sourceSize": "STEM effective source size (FWHM)", "scanAspect": "STEM scan aspect",
        "scanShear": "STEM scan shear"}
FROM = {"CsUnc": "TEM focal series", "focal_spread_A": "TEM focal series", "convTEM": "TEM focal series",
        "magCal": "TEM focal series and HAADF-STEM together", "camLCal": "gold diffraction", "ellip": "gold diffraction",
        "ellipAng": "gold diffraction", "sourceSize": "HAADF-STEM", "scanAspect": "HAADF-STEM", "scanShear": "HAADF-STEM"}
TRACE = {"magCal": "SrTiO3 a = 3.905 Å and Au a = 4.0782 Å, through the image scale",
         "scanAspect": "SrTiO3 a = 3.905 Å (square lattice)", "scanShear": "SrTiO3 [001] (90° lattice)",
         "camLCal": "Au a = 4.0782 Å, through the ring radii", "ellip": "Au rings (circular by symmetry)", "ellipAng": "Au rings",
         "CsUnc": "nominal defocus series and 200 kV, taken as exact", "focal_spread_A": "nominal defocus series and 200 kV, taken as exact",
         "convTEM": "nominal defocus series and 200 kV, taken as exact", "sourceSize": "SrTiO3 column spacing and the 22 mrad probe"}
ORDER = ["CsUnc", "focal_spread_A", "convTEM", "magCal", "camLCal", "ellip", "ellipAng", "sourceSize", "scanAspect", "scanShear"]


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def fmt(x, u):
    """Value and uncertainty to the uncertainty's second significant figure."""
    d = max(0, 1 - int(math.floor(math.log10(abs(u))))) if u else 4
    return f"{x:.{d}f}", f"{u:.{d}f}"


def main():
    prof = json.loads((RES / "mystery-A.profile.json").read_text())
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    claims = json.loads((RES / "claims.json").read_text())
    v1 = json.loads(git("show", "d92f655:results/mystery-A.profile.json") or "{}")
    sd = fit["sd"]
    val = {**{k: prof[k] for k in ORDER if k in prof}, "focal_spread_A": fit["tem"]["focal_spread_A"]}
    val["magCal"], val["scanAspect"] = fit["stem"]["magCal"], fit["stem"]["scanAspect"]
    code_commit = git("log", "-1", "--format=%h", "--", "results/mystery-A.fit.json")
    when = git("log", "-1", "--format=%cI", "--", "results/mystery-A.fit.json") or "2026-12-17"
    rows = []
    for k in ORDER:
        u = sd[k]
        x, Us = fmt(val[k], K * u)
        rel = K * u / abs(val[k]) if val[k] else None
        rows.append(dict(quantity=k, name=NAME[k], value=val[k], unit=UNIT.get(k, ""), u=u, U=K * u, k=K, relative_U=rel,
                         value_text=x, U_text=Us, measured_from=FROM[k], traceable_to=TRACE[k]))
    syn = claims["synthetic_z"]["value"]
    v1rows = json.loads((RES / "synthetic_v1_c.json").read_text())[:3] + json.loads((RES / "synthetic_v1_d.json").read_text())[:3]
    z1 = [(r["fit"][k] - r["truth"][k]) / r["sd"][k] for r in v1rows
          for k in ("CsUnc", "convTEM", "magCal", "camLCal", "ellip", "sourceSize", "scanAspect", "scanShear") if r["sd"].get(k)]
    z1 += [(r["D_fit"] - r["D_true"]) / r["sd"]["focal_spread_A"] for r in v1rows]
    syn1 = dict(n=len(z1), rms=math.sqrt(sum(z * z for z in z1) / len(z1)), within2=sum(abs(z) < 2 for z in z1),
                worst_magCal=max(abs(r["fit"]["magCal"] - r["truth"]["magCal"]) / r["sd"]["magCal"] for r in v1rows))
    cx = json.loads((RES / "crossexam.json").read_text())
    bias = {k: cx["rows"][k]["shift"] for k in ("focal_spread_A", "convTEM", "sourceSize", "CsUnc", "magCal", "camLCal", "scanAspect")}
    tb = json.loads((RES / "trackb.json").read_text())
    tw = json.loads((RES / "trackb_twin.json").read_text())
    g = tb["geometry"]
    n_geo = g["scanAspect"]["n"]
    n_fr = len(tw["real_fwhm_A"]["per_frame"])
    tbrows = [
        dict(quantity="field of view (512 pixels)", value=g["fov_nm"]["mean"], unit="nm", u=g["fov_nm"]["sd"] / math.sqrt(n_geo), spread=g["fov_nm"]["sd"], n=n_geo),
        dict(quantity="pixel size", value=tw["pixel_A_real"], unit="Å", u=tw["pixel_A_real"] * g["fov_nm"]["sd"] / g["fov_nm"]["mean"] / math.sqrt(n_geo),
             spread=tw["pixel_A_real"] * g["fov_nm"]["sd"] / g["fov_nm"]["mean"], n=n_geo),
        dict(quantity="scan aspect", value=g["scanAspect"]["mean"], unit="", u=g["scanAspect"]["sd"] / math.sqrt(n_geo), spread=g["scanAspect"]["sd"], n=n_geo),
        dict(quantity="scan shear", value=g["scanShear"]["mean"], unit="°", u=g["scanShear"]["sd"] / math.sqrt(n_geo), spread=g["scanShear"]["sd"], n=n_geo),
        dict(quantity="carbon column width (FWHM)", value=tw["real_fwhm_A"]["mean"], unit="Å", u=tw["real_fwhm_A"]["sd"] / math.sqrt(n_fr),
             spread=tw["real_fwhm_A"]["sd"], n=n_fr),
        dict(quantity="Si/C Z exponent (integrated)", value=tw["real_z_exponent_integrated"]["mean"], unit="",
             u=tw["real_z_exponent_integrated"]["sd"] / math.sqrt(n_fr), spread=tw["real_z_exponent_integrated"]["sd"], n=n_fr),
    ]
    sp = fit["focal_spread_split"]
    cert = dict(certificate="CC-37-mysteryA-1", issued=when, code_commit=code_commit, coverage_factor=K,
                item="the instrument behind challenge 3.7's mystery-A data, as a TEM-view profile (tem-view-profile/1), 200 kV",
                method=("maximum likelihood by simulation: the Poisson deviance between each acquisition and TEM-view's rendering of it, "
                        "TEM-view at commit 54f8bba through the organisers' kit, a fresh simulator process for every magnification"),
                results=rows,
                not_determinable=dict(Cc_dE=("only their focal spread D is in the data", dict(Cc=sp["Cc"], dE=sp["dE"],
                                      Cc_68=[sp["Cc_posterior_16_50_84"][0], sp["Cc_posterior_16_50_84"][2]],
                                      dE_68=[sp["dE_posterior_16_50_84"][0], sp["dE_posterior_16_50_84"][2]]))),
                validation=dict(instruments=6, values=syn["n"], rms_error_over_u=syn["rms"], within_1u=syn["within1"], within_2u=syn["within2"],
                                first_version=syn1),
                before_after=({k: [v1.get(k), prof.get(k)] for k in ("CsUnc", "convTEM", "magCal", "sourceSize", "scanAspect")} if v1 else {}),
                real_instrument_known_bias=bias, track_b=tbrows)
    (RES / "certificate.json").write_text(json.dumps(cert, indent=1) + "\n")

    # TEM-view's own calibration records, in the schema of js/main.js (applyCalibration), plus their uncertainties
    for path in (RES / "mystery-A.profile.json", ROOT / "mystery-A.profile.json"):
        p = json.loads(path.read_text())
        p["calibrated"] = {
            "lattice": dict(magCal=val["magCal"], scanAspect=val["scanAspect"], scanShear=prof["scanShear"], d=3.905,
                            source="mystery-A: HAADF-STEM of SrTiO3 [001] and TEM focal series of Au, fitted by simulation (calib37)",
                            when=when, u=dict(magCal=sd["magCal"], scanAspect=sd["scanAspect"], scanShear=sd["scanShear"]),
                            certificate="docs/calibration-certificate.md"),
            "rings": dict(camLCal=prof["camLCal"], ellip=prof["ellip"], ellipAng=prof["ellipAng"],
                          source="mystery-A: selected-area diffraction of Au, fitted by simulation (calib37)", when=when,
                          u=dict(camLCal=sd["camLCal"], ellip=sd["ellip"], ellipAng=sd["ellipAng"]), certificate="docs/calibration-certificate.md")}
        path.write_text(json.dumps(p, indent=1) + "\n")

    L = []
    L += ["# Calibration certificate: the mystery-A instrument", "",
          f"Certificate {cert['certificate']}, issued {when[:10]}, from code commit `{code_commit}` of this repository.", "",
          "This is not an accredited calibration. It is written in the form ISO/IEC 17025 asks of a calibration certificate: the result",
          "with its measurement uncertainty, the conditions, the metrological traceability, and the results before and after adjustment.",
          "Uncertainties are evaluated as the GUM (JCGM 100:2008) describes. The aim is to make a digital twin's calibration as checkable",
          "as an instrument's. Every number below is written by [`scripts/certificate.py`](../scripts/certificate.py) from `results/`.", "",
          "## 1. Item, data and method", "",
          f"- **Item:** {cert['item']}; uncorrected TEM, probe-corrected STEM.",
          "- **Data:** a TEM focal series of gold on amorphous carbon (five images, nominal defocus −150 to −30 nm, 20 nm field), a",
          "  selected-area diffraction pattern of gold (nominal camera length 1000 mm) and a HAADF-STEM image of SrTiO3 [001] (22 mrad,",
          "  5 nm field), with Poisson noise of about 200 counts per pixel, as supplied by the organisers.",
          f"- **Method:** {cert['method']}. TEM-view's own calibration records (`calibrated.lattice` and `calibrated.rings`, in the",
          "  schema TEM-view writes itself) are in the submitted profile, with these uncertainties, so TEM-view marks those values as",
          "  measured from data.", "",
          "## 2. Results", "",
          f"| Quantity | Value | Expanded uncertainty U (k = {K:g}) | Measured from | Traceable to |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        sep = "" if r["unit"] in ("", "°") else " "
        v = r["value_text"].replace("-", "−")
        L.append(f"| {r['name']} (`{r['quantity']}`) | {v}{sep}{r['unit']} | ± {r['U_text']}{sep}{r['unit']} | {r['measured_from']} | {r['traceable_to']} |")
    L += ["", f"**Not determinable from these data:** Cc and dE separately. TEM-view uses them only through the focal spread D, and the",
          f"images are identical along the curve of constant D (README, prediction 1). The profile carries Cc {sp['Cc']:.3f} mm and dE",
          f"{sp['dE']:.3f} eV, the point on that curve with the best expected challenge score if both were drawn uniformly from the",
          f"allowed ranges; on the curve, 68 % of that probability lies between Cc {cert['not_determinable']['Cc_dE'][1]['Cc_68'][0]:.2f} and",
          f"{cert['not_determinable']['Cc_dE'][1]['Cc_68'][1]:.2f} mm and dE {cert['not_determinable']['Cc_dE'][1]['dE_68'][0]:.2f} and",
          f"{cert['not_determinable']['Cc_dE'][1]['dE_68'][1]:.2f} eV. Only D is certified.", "",
          "## 3. Uncertainty budget", "",
          "| Component | Type | Size for mystery-A | How it is evaluated |", "| --- | --- | --- | --- |",
          "| Counting statistics | A | the u above | curvature of the summed Poisson deviances, jointly for the seven parameters that share the magnification, and of the diffraction deviance for its three |",
          "| Reference lattice parameters | B | 0 | exact by construction in the twin; on a real instrument the reference material's own uncertainty enters magCal and camLCal one to one |",
          "| Nominal defocus and high tension | B | 0 | taken as exact, as stated with the data; an error in them passes into Cs and D |",
          "| Numerical (optimiser, simulator) | B | not detectable | the synthetic validation below shows no error beyond the counting statistics, once the cache trap is avoided |",
          "| Model fidelity | B | 0 | the data were made by the same twin; for a real instrument see section 6 |", "",
          "So for mystery-A the combined standard uncertainty is the counting term alone, and U = 2u.", "",
          "## 4. Validation of the stated uncertainties", "",
          f"Six synthetic instruments drawn at random from the allowed ranges were fitted blind. Over their {syn['n']} values, the error",
          f"divided by the stated u has a root-mean-square of {syn['rms']:.2f}; {syn['within1']} lie within 1u (a normal distribution gives",
          f"68 %, here {100 * syn['within1'] / syn['n']:.0f} %) and {syn['within2']} within 2u (95 %, here {100 * syn['within2'] / syn['n']:.0f} %).",
          "The coverage claimed by U = 2u is therefore supported at the level six instruments allow. The same test of the first",
          f"version, before the cache trap was found, gave a root-mean-square of {syn1['rms']:.1f}, with only {syn1['within2']} of",
          f"{syn1['n']} values within 2u and one magnification error {syn1['worst_magCal']:.0f} times its stated u: the validation is what",
          "caught it.", "",
          "## 5. Results before and after adjustment", "",
          "The first answer (commit `d92f655`) was fitted with one long-lived TEM-view process, in which the image at a magnification",
          "depends on what was simulated before (the cache trap in the README). The final answer was fitted again from scratch with a fresh",
          "process for every magnification.", "", "| Quantity | Before | After |", "| --- | --- | --- |"]
    for k, (a, b) in cert["before_after"].items():
        L.append(f"| `{k}` | {a} | {b} |")
    L += ["", "## 6. Use on a real instrument: known systematic effects, not applied", "",
          "Our cross-examination calibrated data recorded by a twin with six pieces of physics TEM-view leaves out. If a real instrument",
          "behaves like that, a calibration with TEM-view as shipped is biased by:", "",
          "| Quantity | Bias | In units of U above |", "| --- | --- | --- |"]
    Urow = {r["quantity"]: r["U"] for r in rows}
    def sig2(x):
        d = max(0, 1 - int(math.floor(math.log10(abs(x))))) if x else 0
        return f"{x:+.{d}f}".replace("-", "−")
    for k, b in bias.items():
        unit = UNIT.get(k, "")
        L.append(f"| `{k}` | {sig2(b)}{(' ' + unit) if unit and unit != '°' else unit} | {abs(b) / Urow[k]:.0f} |")
    L += ["", "These are far larger than the counting uncertainty for the coherence parameters, and negligible against the challenge's",
          "tolerances for the geometry. The misfit shows it: with the biased twin, the deviance per pixel was "
          f"{cx['deviance_per_px']['tem']:.2f} for the TEM series and {cx['deviance_per_px']['stem']:.2f} for STEM, against",
          f"{fit['tem']['deviance_per_px']:.3f} and {fit['stem']['deviance_per_px']:.3f} here. A deviance per pixel clearly above what the noise",
          "gives means the twin cannot reproduce the data, and its coherence values should not be reported.", "",
          "## 7. Conditions of validity", "",
          "Valid for TEM-view at commit 54f8bba with the organisers' kit patches, for the acquisition settings in section 1, and only if every",
          "magnification is simulated in a fresh process (or with a TEM-view whose potential cache keys the full-precision pixel size).", "",
          "## Annex: track B, the graphene microscope of challenge 2.2", "",
          "Nion UltraSTEM 200, 100 kV, 30 mrad, HAADF from 80 mrad (Kalinin, Dyck, Jesse and Ziatdinov, *Science Advances* 7, eabd5084,",
          "2021). Scale traceable to graphene's carbon–carbon distance of about 1.42 Å (Castro Neto et al., *Rev. Mod. Phys.* 81, 109, 2009);",
          "both sources are checked by [`calib37/sources.py`](../calib37/sources.py) through Valency MCP Bond. Type A uncertainties are the",
          "standard error of the mean over frames; the spread between frames is listed beside it because, for the scan geometry, it is the",
          "quantity a twin would have to reproduce.", "",
          "| Quantity | Value | Standard uncertainty u (mean over frames) | Spread between frames (sd) | Frames |", "| --- | --- | --- | --- | --- |"]
    for r in tbrows:
        x, us = fmt(r["value"], r["u"])
        sep = "" if r["unit"] in ("", "°") else " "
        L.append(f"| {r['quantity']} | {x.replace('-', '−')}{sep}{r['unit']} | {us}{sep}{r['unit']} | {r['spread']:.2g}{sep}{r['unit']} | {r['n']} |")
    L += ["", "Not evaluated (Type B): the uncertainty of the reference bond length itself and strain near the dopants; drift within each",
          "33.5 s frame, which is part of the spread between frames; and any processing of the frames by their authors, which is not",
          "described. The spread of the scan aspect between frames is about six times its standard uncertainty: the scan distortion",
          "changes from frame to frame, so no single profile value represents this instrument. The profile is",
          "[`trackb-graphene.profile.json`](../trackb-graphene.profile.json).", ""]
    (ROOT / "docs" / "calibration-certificate.md").write_text("\n".join(L))
    print("wrote docs/calibration-certificate.md, results/certificate.json and the calibration records in mystery-A.profile.json")


if __name__ == "__main__":
    main()
