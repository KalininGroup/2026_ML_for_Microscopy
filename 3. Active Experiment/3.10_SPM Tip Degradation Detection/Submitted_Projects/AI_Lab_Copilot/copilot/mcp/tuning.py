"""The agent's tuning step before a scan: track Q's optimisation loop on a test patch of the same kind of sample.

    result = tune(header, target_nm=None)        # what the agent gets
    runs = read_runs(session_folder)             # what the viewer shows: every trial scan of every call

The patch is another piece of the same sample class (own random stream), scanned with a fresh tip. The surface of the real scan and
its truth file are never read. The limits are those of the command `act`, with one exception: at most MAX_RATE_HZ, because above it the
tip tracker rejects lines on a blunt tip (`results/track_b/tuned_chain_check.txt`).

    conda run -n microhack python -m copilot.mcp.tuning          (self-check, repo root)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from copilot import contracts as c

__all__ = ["tune", "read_runs", "TUNING_FILE", "MAX_RATE_HZ"]

TUNING_FILE = "tuning.json"
MAX_RATE_HZ = 11.0
TARGET_NM = (0.03, 1.0)                 # what may be asked for
_PATCH = 3                              # random stream of the test patch; the scan uses 1, the references 2
_PATCH_PX = 256


def read_runs(folder) -> list[dict]:
    try:
        return json.loads((Path(folder) / TUNING_FILE).read_text(encoding="utf-8"))["runs"]
    except (OSError, ValueError, KeyError):
        return []


def _clean(settings: dict) -> dict:
    """Rounded for people; the speed is rounded down, so that the error cannot rise."""
    return {"line_rate_hz": math.floor(settings["line_rate_hz"] * 100) / 100, "Ki": round(settings["Ki"]), "Kp": round(settings["Kp"], 3),
            "setpoint_nm": round(settings["setpoint_nm"], 2)}


def tune(header: c.ScanHeader, target_nm: float | None = None, folder=None) -> dict:
    """Search the fastest settings that keep the image error at or below target_nm (None: the error of the present settings).
    Appends the whole search to `tuning.json` in `folder`; returns the short answer for the agent."""
    import copilot.official.scoring  # noqa: F401  (sets the BLAS DLL folder on Windows)
    from copilot.mcp.real import spike_surface
    from copilot.quality.tune_settings import PARAMS, Param, optimise
    from copilot.sim.afm_sim import LoopParams

    if target_nm is not None and not (isinstance(target_nm, (int, float)) and TARGET_NM[0] <= target_nm <= TARGET_NM[1]):
        raise ValueError(f"target_nm must be a number from {TARGET_NM[0]:g} to {TARGET_NM[1]:g} nm, or left out")
    if header.meta.get("sample") != "spikes":
        raise ValueError(f"there is no test patch for this kind of sample ({header.meta.get('sample')})")
    now = header.meta["loop"]
    limits = {**PARAMS, "Ki": Param(500.0, 10000.0), "line_rate_hz": Param(0.5, MAX_RATE_HZ), "Kp": Param(0.0, 0.2, 0.1, log=False)}
    t = time.monotonic()
    out = optimise(spike_surface((_PATCH_PX, _PATCH_PX), header.pixel_size_nm, 0, _PATCH), header.nominal_tip, pixel_size_nm=header.pixel_size_nm,
                   loop=LoopParams(**{k: now[k] for k in ("Ki", "Kp", "setpoint_nm")}), line_rate_hz=header.line_rate_hz, params=limits, target_nm=target_nm)

    def short(m: dict) -> dict:
        return {"settings": _clean(m["settings"]), "image_error_nm": round(m["error_nm"], 3), "whole_scan_s": round(header.n_lines * m["s_per_line"])}

    best, met = short(out["best"]), bool(out["met"])
    if folder is not None:
        keep = ("settings", "error_nm", "s_per_line", "lost", "rejected")
        run = {"asked_nm": target_nm, "target_nm": out["target_nm"], "met": met, "n_lines": header.n_lines, "start": short(out["start"]), "best": best,
               "best_index": next(i for i, m in enumerate(out["tried"]) if m is out["best"]),
               "tried": [{k: m[k] for k in keep} for m in out["tried"]]}
        path = Path(folder) / TUNING_FILE
        path.write_text(json.dumps({"runs": [*read_runs(folder), run]}, allow_nan=True), encoding="utf-8")
    s = best["settings"]
    return {"target_nm": round(out["target_nm"], 3), "met": met, "trial_scans": len(out["tried"]), "computed_in_s": round(time.monotonic() - t, 1),
            "present": short(out["start"]),
            **({"found": best, "times_faster": round(out["start"]["s_per_line"] / out["best"]["s_per_line"], 1),
                "to_apply": [{"kind": "set_speed", "args": {"line_rate_hz": s["line_rate_hz"]}},
                             {"kind": "set_gains", "args": {k: s[k] for k in ("Ki", "Kp", "setpoint_nm")}}]} if met else
               {"nearest": best, "note": "no trial scan reached the target; do not use the nearest one as if it had"})}


def _self_check() -> int:
    import tempfile

    from copilot.mcp.runner import check_command

    header = c.ScanHeader("check", 512, 512, 1.0, line_rate_hz=3.0, source="afm_sim",
                          meta={"sample": "spikes", "loop": {"Ki": 4000.0, "Kp": 0.0, "setpoint_nm": 5.0}})
    with tempfile.TemporaryDirectory() as tmp:
        same, fine = tune(header, None, tmp), tune(header, 0.06, tmp)
        runs = read_runs(tmp)
        for r in (same, fine):
            assert r["met"] and r["found"]["image_error_nm"] <= r["target_nm"], r
            for cmd in r["to_apply"]:
                check_command(cmd["kind"], cmd["args"], header)
        assert same["times_faster"] > 1.5 and same["found"]["settings"]["line_rate_hz"] <= MAX_RATE_HZ, same
        assert fine["found"]["whole_scan_s"] > same["found"]["whole_scan_s"]
        assert len(runs) == 2 and [len(x["tried"]) for x in runs] == [same["trial_scans"], fine["trial_scans"]]
        out = tune(header, 0.03, tmp)
        assert out["met"] or "to_apply" not in out, out
    for bad in (lambda: tune(header, 5.0), lambda: tune(c.ScanHeader("x", 8, 8, 1.0, meta={"sample": "silicon", "loop": {}}))):
        try:
            bad()
        except ValueError as err:
            print(f"refused: {err}")
        else:
            raise AssertionError("should have been refused")
    print(json.dumps(same))
    print(json.dumps(fine))
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
