"""Per-module metrics and the run summary (calibration + expected score)."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import pairwise

import numpy as np

from microscopy import config, scoring
from microscopy.challenges import spec
from microscopy.imaging import sharpness
from microscopy.instrument import Instrument
from microscopy.instrument.panel import parse_panel

NAN = float("nan")


def est_live_s(calls: dict[str, int]) -> float:
    """Live wall time for these request counts per call kind (config.LIVE_S_PER_CALL; an unknown kind costs a read)."""
    lat = config.LIVE_S_PER_CALL
    return float(sum(lat.get(kind, lat["readouts"]) * n for kind, n in calls.items()))


def est_scored_s(client_s: float, requests: int) -> float:
    """Time the server would count: our side between requests (measured) + the non-engine part of each request."""
    return client_s + requests * config.SCORED_S_PER_REQUEST


def cost(inst: Instrument, live: bool) -> dict:
    """Cost row. `t_s` is the time the score uses: live, the server's run clock (else our wall clock); offline,
    est_scored_s. est_live_s estimates our wall clock (it includes engine waits, which the server does not count)."""
    led = inst.ledger
    est = led.elapsed_s if live else est_live_s(led.calls)
    t_s = led.run_s if live else est_scored_s(led.client_s, led.requests)
    return {"wall_s": round(led.elapsed_s, 3), "est_live_s": round(est, 2), "t_s": round(t_s, 2),
            "client_s": round(led.client_s, 3), "call_s": round(led.call_s, 3), "requests": led.requests,
            "writes": led.writes, "images": led.images, "calls": dict(led.calls), "dose_C": led.dose_est_C,
            "touch_alarms": led.touch_alarms}


def align_metrics(inst: Instrument, errors: dict) -> dict:
    img, ro = inst.acquire()
    p = parse_panel(ro)
    return {"final_sharpness": sharpness(img), "focus_err_m": abs(errors.get("focus", NAN)),
            "stig_err": math.hypot(errors.get("stigX", NAN), errors.get("stigY", NAN)),
            "gun_pct": p["gun_pct"], "wobble_px": p["wobble_px"], "stig_shift_px": p["stig_shift_px"]}


def locate_metrics(answer: dict, truth: dict) -> dict:
    err = math.hypot(answer.get("x", NAN) - truth["x"], answer.get("y", NAN) - truth["y"])
    return {"pos_err_m": err}


def measure_metrics(challenge_id: str, answer: dict, truth: dict, t_s: float, alarms: int) -> dict:
    v, tv = answer.get("value", NAN), truth["value"]
    rel = (v - tv) / tv if tv and math.isfinite(tv) else NAN
    tol = spec(challenge_id).tolerance
    q = scoring.quality(rel, tol) if math.isfinite(rel) else NAN
    correct = bool(math.isfinite(rel) and abs(rel) <= tol)
    score = scoring.score(challenge_id, q, t_s, alarms) if correct else (0.0 if math.isfinite(rel) else NAN)
    return {"rel_err": rel, "abs_rel_err": abs(rel), "tolerance": tol, "correct": correct if math.isfinite(rel) else None,
            "q": q, "score_if_submitted": score}


def calibration(rows: list[dict], bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)) -> dict:
    """Confidence vs actually-correct, for rows with known truth."""
    pts = [(r["confidence"], 1.0 if r["correct"] else 0.0) for r in rows if r.get("correct") is not None]
    if not pts:
        return {"n": 0}
    c, y = np.array(pts).T
    table = []
    for lo, hi in pairwise(bins):
        m = (c >= lo) & (c < hi)
        if m.any():
            table.append({"bin": f"{lo:.1f}-{min(hi, 1):.1f}", "n": int(m.sum()), "mean_conf": float(c[m].mean()),
                          "accuracy": float(y[m].mean())})
    return {"n": len(pts), "brier": float(np.mean((c - y) ** 2)), "accuracy": float(y.mean()),
            "mean_conf": float(c.mean()), "bins": table}


def summarize(rows: list[dict]) -> dict:
    """Per module and per challenge means, plus the expected team score (sum over challenges)."""
    out: dict = {"modules": {}}
    by_mod = defaultdict(list)
    for r in rows:
        by_mod[r["module"]].append(r)
    for mod, rs in by_mod.items():
        keys = sorted({k for r in rs for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                       and k not in ("seed",)})
        mean = {k: _nanmean([r.get(k) for r in rs]) for k in keys}
        per_ch = defaultdict(list)
        for r in rs:
            per_ch[r["challenge_id"]].append(r)
        entry = {"n": len(rs), "errors": sum(1 for r in rs if r.get("error")), "mean": mean}
        if mod in ("measure", "all"):
            entry["pass_rate"] = _nanmean([None if r.get("correct") is None else float(r["correct"]) for r in rs])
            entry["expected_score_per_challenge"] = {c: _nanmean([r.get("score_if_submitted") for r in v])
                                                     for c, v in per_ch.items()}
            entry["expected_total_score"] = float(np.nansum(list(entry["expected_score_per_challenge"].values())))
            entry["signed_error_per_challenge"] = {c: signed_error(v) for c, v in per_ch.items()}
            entry["calibration"] = calibration(rs)
        out["modules"][mod] = entry
    return out


def signed_error(rows: list[dict]) -> dict:
    """(measured - true) / true over the rows with a known truth: n, mean, min, max. A mean far from 0 with a small
    min-max range is a bias (e.g. the fake scene drawing features too wide), not noise."""
    e = [float(r["rel_err"]) for r in rows if isinstance(r.get("rel_err"), (int, float)) and math.isfinite(r["rel_err"])]
    if not e:
        return {"n": 0, "mean": NAN, "min": NAN, "max": NAN}
    return {"n": len(e), "mean": float(np.mean(e)), "min": min(e), "max": max(e)}


def _nanmean(xs) -> float:
    v = [float(x) for x in xs if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else NAN
