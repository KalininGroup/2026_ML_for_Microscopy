"""Find regions that match a request and say what each channel has to say about them.

A request is a list of criteria, each "this channel is high" or "this channel is low". Channels
are turned into robust z-scores, the criteria are combined with a minimum (a region must meet
all of them), and connected regions above a threshold are ranked. For each region the result
holds the evidence of every channel (supports / neutral / disagrees / missing) and what limits the
conclusion: the registration error against the region's size, how the score changes when the
channels of another instrument frame are moved by that error, whether a repeat scan agrees, and
the counting noise of the region's mean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Criterion:
    channel: str
    direction: int = 1  # +1: high values wanted, -1: low values wanted


def parse_request(text: str, channels: list[str], relief: str = "relief") -> list[Criterion]:
    """Turn a plain request into criteria by keyword, e.g. "Cu-rich regions with notable relief".

    Recognised: "<element>-rich" / "<element>-poor" for any channel named ``eds_<element>``,
    "high <channel>" / "low <channel>", relief / rough / topography (high), flat / smooth (low),
    stiff / soft, sticky or adhesive. Words that are not recognised are ignored; the caller sees
    what was understood in the returned list.
    """
    low = text.lower()
    found: list[Criterion] = []
    for name in channels:
        if name.startswith("eds_"):
            element = re.escape(name[4:].replace("_share", ""))
            if re.search(rf"\b{element}[- ]rich\b", low):
                found.append(Criterion(name, 1))
            if re.search(rf"\b{element}[- ]poor\b", low):
                found.append(Criterion(name, -1))
        if re.search(rf"\bhigh {re.escape(name)}\b", low):
            found.append(Criterion(name, 1))
        if re.search(rf"\blow {re.escape(name)}\b", low):
            found.append(Criterion(name, -1))
    words = {r"\b(notable |strong |high )?(relief|rough\w*|topograph\w*)": (relief, 1), r"\b(flat|smooth)\b": (relief, -1),
             r"\bstiff\w*": ("fire_stiffness", 1), r"\bsoft\w*": ("fire_stiffness", -1), r"\b(sticky|adhesi\w*)": ("fire_adhesion", 1)}
    for pattern, (name, direction) in words.items():
        if re.search(pattern, low) and name in channels and Criterion(name, direction) not in found:
            found.append(Criterion(name, direction))
    return found


def robust_z(a: np.ndarray) -> np.ndarray:
    """(a - median) / (1.4826 * MAD); NaN stays NaN."""
    mid = np.nanmedian(a)
    mad = 1.4826 * np.nanmedian(np.abs(a - mid))
    if mad < 1e-12 * max(1.0, abs(float(mid))):  # a sparse map (more than half the pixels equal): fall back to the standard deviation
        mad = float(np.nanstd(a))
    return (a - mid) / max(mad, 1e-30)


def smooth_nan(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean over the finite pixels only (NaN stays NaN)."""
    if sigma <= 0:
        return a
    ok = np.isfinite(a)
    weight = ndimage.gaussian_filter(ok.astype(float), sigma)
    out = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma) / np.maximum(weight, 1e-6)
    return np.where(ok, out, np.nan)


def shifted(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    rows, cols = a.shape
    out[max(0, dy): rows - max(0, -dy), max(0, dx): cols - max(0, -dx)] = a[max(0, -dy): rows - max(0, dy), max(0, -dx): cols - max(0, dx)]
    return out


def verdict(signed_z: float, coverage: float, threshold: float) -> str:
    if coverage < 0.5 or not np.isfinite(signed_z):
        return "missing"
    if signed_z >= threshold:
        return "supports"
    return "disagrees" if signed_z <= -threshold else "neutral"


def find_regions(channels: dict[str, np.ndarray], criteria: list[Criterion], *, pixel_um: float, threshold: float = 1.0,
                 sigma: float = 1.5, min_area: int = 12, max_regions: int = 10, frame: dict[str, str] | None = None,
                 registration_px: dict[str, float] | None = None, supporting: dict[str, tuple[str, int]] | None = None,
                 repeats: dict[str, str] | None = None, noise: dict[str, str] | None = None,
                 noise_block_px: float = 1.0) -> list[dict]:
    """Ranked regions that meet all ``criteria``, each with per-channel evidence and its uncertainty.

    Confidence is "high" when every criterion holds, at least one independent channel supports it and
    nothing limits it; "medium" when nothing speaks against it but no independent channel confirms
    it; "low" when a channel disagrees or is missing, the region does not survive the registration
    error, a repeat scan does not show it, or the counting noise is too large.

    Parameters
    ----------
    channels : maps on one grid, NaN where a channel has no data.
    criteria : what is asked for. A pixel where a criterion's channel has no data cannot qualify.
    threshold : robust z a (smoothed) channel must exceed in the wanted direction.
    frame, registration_px : instrument frame of each channel and the registration error (in
        pixels of this grid) of each frame against the grid. Criteria channels from a frame with
        an error are moved by that error in eight directions and the region is scored again.
    supporting : other channels that should agree, ``{channel: (criterion channel, sign)}``,
        e.g. the BSD sum for an element map. They are reported, never used for the selection.
    repeats : ``{channel: repeat channel}``, a second acquisition of the same quantity.
    noise : ``{channel: sigma channel}``, the per-pixel standard error (e.g. counting noise);
        ``noise_block_px`` is the side of the block of pixels that share one measured value.
    """
    frame, registration_px = frame or {}, registration_px or {}
    z = {name: smooth_nan(robust_z(a), sigma) for name, a in channels.items()}
    if not criteria:
        return []
    signed = [c.direction * z[c.channel] for c in criteria]
    score = np.min(signed, axis=0)  # NaN wherever any criterion's channel is missing
    labels, count = ndimage.label(np.nan_to_num(score, nan=-np.inf) > threshold)
    regions = []
    for index in range(1, count + 1):
        mask = labels == index
        area = int(mask.sum())
        if area < min_area:
            continue
        diameter_px = 2.0 * np.sqrt(area / np.pi)
        cy, cx = ndimage.center_of_mass(mask)
        strength = float(score[mask].mean())
        evidence = {}
        for c in criteria:
            value = float(np.nanmean(signed[criteria.index(c)][mask]))
            evidence[c.channel] = {"role": "criterion", "wanted": "high" if c.direction > 0 else "low", "z": round(c.direction * value, 2),
                                   "verdict": verdict(value, float(np.isfinite(z[c.channel][mask]).mean()), threshold)}
        for name, (target, sign) in (supporting or {}).items():
            wanted = [c.direction for c in criteria if c.channel == target]
            if name not in z or not wanted:
                continue
            coverage = float(np.isfinite(z[name][mask]).mean())
            value = float(np.nanmean(z[name][mask])) if coverage > 0 else float("nan")
            evidence[name] = {"role": f"should agree with {target}", "z": None if np.isnan(value) else round(value, 2),
                              "verdict": verdict(sign * wanted[0] * value, coverage, threshold)}
        limits: dict = {}
        worst = 0.0
        for c in criteria:
            error = registration_px.get(frame.get(c.channel, ""), 0.0)
            worst = max(worst, error)
            if error > 0:
                step = max(1, int(round(error)))
                moved = []
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    other = [shifted(s, dy * step, dx * step) if k.channel == c.channel else s for k, s in zip(criteria, signed, strict=True)]
                    moved.append(float(np.nanmean(np.min(other, axis=0)[mask])) if np.isfinite(np.min(other, axis=0)[mask]).any() else float("nan"))
                limits[f"score_when_{c.channel}_moves_by_{step}px"] = {"lowest": round(float(np.nanmin(moved)), 2),
                                                                      "still_above_threshold": int(np.sum(np.array(moved) > threshold)), "of": 8}
        limits["registration_error_over_diameter"] = round(worst / diameter_px, 3)
        for name, repeat in (repeats or {}).items():
            wanted = [c.direction for c in criteria if c.channel == name]
            if wanted and repeat in z:
                value = float(np.nanmean(z[repeat][mask])) * wanted[0]
                limits[f"repeat_{repeat}"] = {"z": round(value, 2), "verdict": verdict(value, float(np.isfinite(z[repeat][mask]).mean()), threshold)}
        for name, sigma_name in (noise or {}).items():
            if any(c.channel == name for c in criteria) and sigma_name in channels:
                independent = max(1.0, area / noise_block_px**2)
                error = float(np.sqrt(np.nanmean(channels[sigma_name][mask] ** 2) / independent))
                contrast = float(np.nanmean(channels[name][mask]) - np.nanmedian(channels[name]))
                limits[f"counting_noise_{name}"] = {"region_minus_field_median": float(f"{contrast:.3g}"), "standard_error": float(f"{error:.2g}"),
                                                    "signal_to_noise": round(abs(contrast) / max(error, 1e-30), 1)}
        problems = [name for name, e in evidence.items() if e["verdict"] in ("disagrees", "missing")]
        problems += [k for k, v in limits.items() if isinstance(v, dict) and (v.get("verdict") in ("disagrees", "missing")
                                                                              or v.get("still_above_threshold", 8) < 6 or v.get("signal_to_noise", 9) < 3)]
        if limits["registration_error_over_diameter"] > 0.5:
            problems.append("registration error is more than half the region's diameter")
        others = [e["verdict"] for e in evidence.values() if e["role"] != "criterion"]
        if not problems and "supports" not in others:
            unconfirmed = ["no independent channel confirms it" if others else "no independent channel available"]
        else:
            unconfirmed = []
        regions.append({"centre_row_col": [round(float(cy), 1), round(float(cx), 1)],
                        "centre_um": [round(float(cy) * pixel_um, 2), round(float(cx) * pixel_um, 2)],
                        "area_px": area, "area_um2": round(area * pixel_um**2, 3), "diameter_um": round(diameter_px * pixel_um, 2),
                        "strength": round(strength, 2), "rank_score": round(strength * np.sqrt(area), 2), "evidence": evidence, "limits": limits,
                        "confidence": "low" if problems else ("medium" if unconfirmed else "high"), "why_not_high": problems + unconfirmed})
    regions.sort(key=lambda r: -r["rank_score"])
    return regions[:max_regions]
