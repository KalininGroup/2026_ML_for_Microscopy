import json
import numpy as np
import temview_kit
import optics
import pilot
import stem
from refine37 import refine
from decision37 import choices


def run(out):
    tem = temview_kit.connect()
    try:
        default = tem.profile()
        diff = np.load(stem.DATA / "diffraction_au.npz")["pattern"]
        scan = np.load(stem.DATA / "stem_haadf_sto.npz")["image"]
        frames = optics.measured()
        print("Calibrating diffraction geometry", flush=True)
        geom = dict(zip(pilot.names, pilot.fit(tem, diff)))
        print("Calibrating the STEM scan", flush=True)
        fields = stem.fit(tem, scan, geom["camLCal"])["params"]
        print("Fitting the TEM focal series", flush=True)
        initial = optics.Optics(fields["magCal"]).fit(frames, default)
        params = [
            initial["CsUnc"],
            initial["spread_A"],
            initial["convTEM"],
            fields["magCal"],
        ]
        fit = refine(frames, params, default)
        cs, width, conv, mag = fit["values"]
        pair = choices(width, default)[0]["uniform"]
        profile = {
            **default,
            **geom,
            **fields,
            **pair,
            "CsUnc": cs,
            "convTEM": conv,
            "magCal": mag,
        }
        tem.set_profile(profile)
        loaded = tem.profile()
        for key, meta in optics.LIMITS.items():
            low, high = meta["allowed"]
            if not low <= profile[key] <= high or loaded[key] != profile[key]:
                raise ValueError(f"Invalid fitted parameter: {key}")
        predicted = optics.acquire(tem, profile)
        curve = optics.compatible(width, profile)
        deltas = [
            float(np.max(abs(predicted - optics.acquire(tem, {**profile, **p}))))
            for p in curve[::2]
        ]
        if max(deltas) > 1e-6:
            raise ValueError("Equivalent endpoint replay failed")
        tem.set_profile(profile)
        pred_scan = stem.simulate(
            tem, [profile[k] for k in stem.FIELDS], profile["camLCal"]
        )
        pred_diff = pilot.simulate(tem, [profile[k] for k in pilot.names])
        fit.update(
            curve=curve, endpoint_max_delta=deltas, choice="uniform", spread_A=width
        )
        (out / "mystery-A.profile.json").write_text(
            json.dumps(profile, indent=2, allow_nan=False)
        )
        (out / "diagnostics.json").write_text(
            json.dumps(fit, indent=2, allow_nan=False)
        )
        from viewer import build

        build(
            out,
            profile,
            fit,
            [
                (f"TEM · {z} nm", a, b)
                for z, a, b in zip(optics.FOCUS, frames, predicted)
            ]
            + [
                ("HAADF-STEM · SrTiO₃", scan, pred_scan),
                ("Diffraction · Au", diff, pred_diff),
            ],
        )
    finally:
        tem.close()
