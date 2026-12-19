"""Task 3 (first half) and task 4: answer requests such as "Cu-rich regions with notable relief".

For every field the request is parsed into channel criteria, regions that meet all of them are
ranked, and each region comes with the evidence per channel and with what limits the conclusion
(``corrscope.features``). "Relief" is the local roughness of the AFM height (RMS of the height
after a high-pass); where the request is run "fast", relief comes from the BSD quadrants alone
and the slow channels (AFM, FIRE) are used only afterwards, to judge the regions they cover.

Supporting channels are not chosen by hand: a channel supports a criterion when it follows the
criterion's channel over the whole field (|r| >= 0.15), with the sign of that correlation. A
region where it does not follow is reported as "disagrees".

Run:  PYTHONPATH=src python scripts/find_features.py [--stacks data/derived/stacks] [--out outputs/find_features.json]
One question:  PYTHONPATH=src python scripts/find_features.py --field wire20 --request "Sn-rich regions with notable relief"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from corrscope import features, provenance

HIGHPASS_PX, WINDOW_PX = 8.0, 2.0
REQUESTS = {
    "brass": ["Cu-rich regions with notable relief", "Zn-rich regions with notable relief", "Zn-rich and flat regions"],
    "wire20": ["Cu-rich regions with notable relief", "Nb-rich regions with notable relief", "Sn-rich regions", "Ta-rich regions"],
    "polymer_fine": ["stiff regions with notable relief", "soft regions with notable relief"],
    "polymer_broad": ["stiff regions with notable relief", "soft regions with notable relief"],
}
FAST_REQUESTS = {"brass": "Cu-rich regions with notable relief", "polymer_fine": "low bsd_sum regions with notable relief",
                 "polymer_broad": "low bsd_sum regions with notable relief"}
JUDGES = {"brass": {"relief": 1}, "polymer_fine": {"relief": 1, "fire_stiffness": -1}, "polymer_broad": {"relief": 1, "fire_stiffness": -1}}
SECOND_AFM = {"brass": "afm_retrace", "wire20": "afm_repeat", "polymer_fine": "afm_retrace", "polymer_broad": "afm_retrace"}
SUPPORT_CANDIDATES = ("se", "bsd_sum", "bsd_relief", "bsd_height_saved", "afm_phase")


def roughness(height: np.ndarray) -> np.ndarray:
    """Local RMS of the height after a Gaussian high-pass (NaN outside the field)."""
    high = height - features.smooth_nan(height, HIGHPASS_PX)
    return np.sqrt(features.smooth_nan(high**2, WINDOW_PX))


def view(name: str, stacks: Path) -> tuple[dict, dict]:
    ch = dict(np.load(stacks / f"{name}.npz"))
    meta = json.loads((stacks / f"{name}.json").read_text())
    v = {k: a for k, a in ch.items() if k.startswith(("eds_", "fire_")) and not k.endswith(("_retrace", "_sigma", "_total"))}
    frame = {k: meta["frame"][k] for k in v}
    if name == "brass":  # counts follow relief (explain_contrast.py); only the share is a composition signal
        v = {"eds_zn_share": ch["eds_zn_share"], "eds_cu_share": 1.0 - ch["eds_zn_share"], "eds_zn_share_sigma": ch["eds_zn_share_sigma"]}
        frame = dict.fromkeys(v, "eds")
    v["relief"], v["relief_repeat"] = roughness(ch["afm"]), roughness(ch[SECOND_AFM[name]])
    frame.update({"relief": "afm", "relief_repeat": "afm"})
    v["se"] = ch["se"]
    if "bsd_sum" in ch:
        v.update({"bsd_sum": ch["bsd_sum"], "bsd_relief": ch["bsd_slope_abs"], "bsd_height_saved": ch["bsd_height_saved"]})
    if "afm_phase" in ch:
        v["afm_phase"] = ch["afm_phase"]
        frame["afm_phase"] = "afm"
    return v, {"pixel_um": meta["pixel_um"], "frame": frame, "registration_px": meta["registration_px"]}


def supporting(v: dict, criteria: list[features.Criterion]) -> dict:
    out = {}
    for c in criteria:
        for name in SUPPORT_CANDIDATES:
            if name not in v or name == c.channel or any(name == k.channel for k in criteria):
                continue
            ok = np.isfinite(v[name]) & np.isfinite(v[c.channel])
            r = float(np.corrcoef(v[name][ok], v[c.channel][ok])[0, 1])
            if abs(r) >= 0.15 and name not in out:
                out[name] = (c.channel, int(np.sign(r)), round(r, 2))
    return out


def summarise(regions: list[dict]) -> dict:
    conf = [r["confidence"] for r in regions]
    reasons: dict[str, int] = {}
    for r in regions:
        for why in r["why_not_high"]:
            reasons[why] = reasons.get(why, 0) + 1
    return {"regions": len(regions), "high": conf.count("high"), "medium": conf.count("medium"), "low": conf.count("low"), "reasons": reasons}


def run(name: str, stacks: Path, requests: list[str] | None = None) -> dict:
    v, info = view(name, stacks)
    noise = {"eds_zn_share": "eds_zn_share_sigma", "eds_cu_share": "eds_zn_share_sigma"} if name == "brass" else None
    out = {}
    for request in requests or REQUESTS[name]:
        criteria = features.parse_request(request, list(v))
        support = supporting(v, criteria)
        regions = features.find_regions(v, criteria, pixel_um=info["pixel_um"], frame=info["frame"], registration_px=info["registration_px"],
                                        supporting={k: (target, sign) for k, (target, sign, _) in support.items()},
                                        repeats={"relief": "relief_repeat"}, noise=noise, noise_block_px=4.0, max_regions=50)
        out[request] = {"understood_as": [f"{c.channel} {'high' if c.direction > 0 else 'low'}" for c in criteria],
                        "supporting_channels_r_over_field": {k: {"follows": t, "r": r} for k, (t, _, r) in support.items()},
                        "summary": summarise(regions), "regions": regions[:10]}
    # The fast version: only channels of the SEM and EDS frames; the slow channels judge the regions afterwards.
    if name in FAST_REQUESTS and requests is None:
        request = FAST_REQUESTS[name]
        fast = {k: a for k, a in v.items() if info["frame"].get(k, "sem") != "afm" and k != "bsd_relief"}
        fast["relief"] = v["bsd_relief"]
        fast_frame = {k: f for k, f in info["frame"].items() if f != "afm"} | {"relief": "sem"}
        criteria = features.parse_request(request, list(fast))
        regions = features.find_regions(fast, criteria, pixel_um=info["pixel_um"], frame=fast_frame, registration_px=info["registration_px"],
                                        noise=noise, noise_block_px=4.0, max_regions=200)
        res = {"understood_as": [f"{c.channel} {'high' if c.direction > 0 else 'low'}" for c in criteria], "summary": summarise(regions), "judged_by_slow_channels": {}}
        for judge, sign in JUDGES[name].items():
            z = sign * features.smooth_nan(features.robust_z(v[judge]), 1.5)
            scores = []
            for r in regions:
                cy, cx = (int(round(c)) for c in r["centre_row_col"])
                half = max(1, int(round(r["diameter_um"] / info["pixel_um"] / 2)))
                patch = z[max(0, cy - half): cy + half + 1, max(0, cx - half): cx + half + 1]
                if np.isfinite(patch).mean() > 0.8:
                    scores.append(float(np.nanmean(patch)))
            res["judged_by_slow_channels"][f"{judge} {'high' if sign > 0 else 'low'}"] = {
                "regions_inside_its_field": len(scores), "of_those_z_above_1": int(np.sum(np.array(scores) > 1.0)),
                "of_those_z_above_0": int(np.sum(np.array(scores) > 0.0)),
                "share_of_its_field_with_z_above_1": round(float(np.mean(z[np.isfinite(z)] > 1.0)), 4),
                "share_of_its_field_with_z_above_0": round(float(np.mean(z[np.isfinite(z)] > 0.0)), 4)}
        res["regions"] = regions[:5]
        out[f"FAST (SEM and EDS frames only): {request}"] = res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("data/derived/stacks"))
    parser.add_argument("--out", type=Path, default=Path("outputs/find_features.json"))
    parser.add_argument("--field", choices=list(REQUESTS), help="with --request: ask one field one question")
    parser.add_argument("--request", help='e.g. "Sn-rich regions with notable relief"')
    args = parser.parse_args()
    if args.field and args.request:
        print(json.dumps(run(args.field, args.stacks, [args.request]), indent=1))
        return
    result = {name: run(name, args.stacks) for name in REQUESTS}
    result["provenance"] = provenance.collect({"script": "scripts/find_features.py", "highpass_px": HIGHPASS_PX, "window_px": WINDOW_PX})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for name in REQUESTS:
        for request, res in result[name].items():
            print(f"\n[{name}] {request}  ->  {res['understood_as']}")
            print("   summary:", json.dumps(res["summary"]))
            if "judged_by_slow_channels" in res:
                print("   judged by slow channels:", json.dumps(res["judged_by_slow_channels"]))
            for i, r in enumerate(res["regions"][:3], 1):
                ev = {k: f"{e['verdict']} (z {e['z']})" for k, e in r["evidence"].items()}
                print(f"   #{i} at {r['centre_um']} um, diameter {r['diameter_um']} um, strength {r['strength']}, confidence {r['confidence']}")
                print("      evidence:", ev)
                print("      limits:", json.dumps(r["limits"]))


if __name__ == "__main__":
    main()
