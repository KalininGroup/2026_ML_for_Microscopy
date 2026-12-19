"""MCP server: the five AC-mode challenge algorithms as tools.

Run (stdio):  py -3.14 -m afmac.mcp_server          (from the ac_challenges folder)
Claude Code:  claude mcp add afm-ac -- py -3.14 -m afmac.mcp_server

Every tool works on the account's *present* sample and scan settings (set them in the web
app or with the twin's own MCP/API first) and changes only scan, tune and force settings.
Results are JSON: the chosen settings, what the controller did, and scores computed from
the twin's model-only channels (Truth, MaxForce), which the controllers do not use.
"""
from __future__ import annotations

import threading
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import challenges as ch, core, tipest
from .client import SmartAFM

INSTRUCTIONS = """AC-mode (tapping) imaging algorithms for the smartafm.com AFM digital twin.
Five challenges: best_image_under_force (peak force limit in nN), lowest_force_repulsive,
fastest_attractive, self_tuning_feedback, estimate_tip. Each tunes on a short held image
and then scans the final image with the present scan settings; expect 2-6 minutes. One run
per account at a time."""

mcp = MCPServer(name="afm-ac-challenges", instructions=INSTRUCTIONS, version="1.0.0")
_lock = threading.Lock()
_state: dict[str, Any] = {"twin": None, "last": {}}
NM = 1e-9


def _twin() -> SmartAFM:
    if _state["twin"] is None:
        _state["twin"] = SmartAFM()
    return _state["twin"]


def _report(res: dict, force_limit=None) -> dict:
    sc = core.image_score(res, force_limit=force_limit)
    choice = {k: v for k, v in (res.get("choice") or {}).items() if k != "candidates"}
    for k in ("A0", "relief"):
        if k in choice and isinstance(choice[k], float):
            choice[k + "_nm"] = round(choice.pop(k) / NM, 2)
    _state["last"][res["run"]] = res
    return {"final_run": res["run"], "challenge": res.get("challenge"), "choice": choice,
            "final_rate_Hz": res.get("final_rate", res["scan"].get("scan_rate")),
            "tuning_lines": len(res.get("tuning_lines", [])), "total_seconds": round(res.get("total_seconds", 0), 1),
            "score": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items()}}


@mcp.tool()
def best_image_under_force(f_max_nN: float) -> dict:
    """Challenge 1: the best image whose peak tip-sample force stays below f_max_nN."""
    with _lock:
        return _report(ch.best_image_under_force(_twin(), f_max_nN * NM, log=lambda *a: None), f_max_nN * NM)


@mcp.tool()
def lowest_force_repulsive() -> dict:
    """Challenge 2: stable repulsive-regime imaging (phase < 90 everywhere) at the lowest peak force."""
    with _lock:
        return _report(ch.lowest_force_repulsive(_twin(), log=lambda *a: None))


@mcp.tool()
def fastest_attractive() -> dict:
    """Challenge 3: the fastest scan rate that stays attractive (phase > 90) and keeps the relief."""
    with _lock:
        return _report(ch.fastest_attractive(_twin(), log=lambda *a: None))


@mcp.tool()
def self_tuning_feedback(force_budget_nN: float = 5.0) -> dict:
    """Challenge 4: free amplitude, setpoint and integral gain set automatically, gain adapted per line."""
    with _lock:
        return _report(ch.self_tuning_feedback(_twin(), f_budget=force_budget_nN * NM, log=lambda *a: None))


@mcp.tool()
def estimate_tip() -> dict:
    """Challenge 5: tip radius from the tip's adhesion (MinForce) at a fixed gentle operating
    point, independent of the sample; plus a blind-reconstruction bound from the same image."""
    with _lock:
        r = tipest.estimate_tip(_twin(), log=lambda *a: None)
    g = r.get("geometry", {})
    return {"radius_nm": round(r["radius"] / NM, 2),
            "radius_range_nm": [round(v / NM, 2) for v in r["radius_range"]],
            "minforce_nN": round(r["minforce"] / NM, 4), "probe": r["probe"],
            "geometric_bound_nm": round(g["R"] / NM, 2) if g.get("R") == g.get("R") and "R" in g else None,
            "seconds": round(r["seconds"], 1)}


@mcp.tool()
def guard_log(run_id: str) -> dict:
    """The per-line decisions of the final-image controller for a run made in this session."""
    res = _state["last"].get(run_id)
    if res is None:
        return {"error": "unknown run (only runs from this session)", "known": list(_state["last"])}
    return {"run": run_id, "lines": res.get("guard") or res.get("adaptive") or []}


@mcp.tool()
def stop_run(run_id: str = "") -> dict:
    """Stop a queued or running run (default: the one in progress)."""
    t = _twin()
    if not run_id:
        live = [r for r in t.runs() if r.get("status") in ("queued", "running")]
        if not live:
            return {"stopped": None}
        run_id = live[0]["id"]
    return t.stop(run_id)


def main():
    mcp.run("stdio")


if __name__ == "__main__":
    main()
