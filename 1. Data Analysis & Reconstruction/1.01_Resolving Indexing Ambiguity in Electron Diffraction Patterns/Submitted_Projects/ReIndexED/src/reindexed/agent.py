"""Claude Agent: reviews a finished run, re-runs weak frames, writes the review.

The pipeline runs first (deterministic, no LLM). Claude then reads the quality
report through tools, decides which frames deserve another indexing attempt
with different parameters or should be left out, re-merges, and writes a
Markdown review of the run. With a Valency MCP server URL it can also look up
and cite literature.

Requires ``pip install -e ".[agent]"`` and Anthropic credentials
(``ant auth login`` or ``ANTHROPIC_API_KEY``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import pipeline

MODEL = "claude-opus-5-5"

SYSTEM = """You review a serial electron diffraction processing run for a crystallography team.
The crystal is monoclinic with a ≈ c, so every frame can be indexed as h or as P h (P from the
pseudo-symmetry detector); the pipeline chose between them from intensities, then merged the data.

Your job:
1. Read the run summary and the flagged frames.
2. For frames that failed indexing or index poorly, you may re-run indexing with other parameters
   (nstrong 10-24, rtol 0.015-0.05, atol_deg 1.5-4, tol_px 2-4). Keep a re-run only if it indexes
   more spots at similar or lower rms.
3. Leave out frames whose data are clearly unreliable (for example unstable A/B choice together
   with weak indexing). Do not leave out frames only because they are near a zone axis; those are
   already down-weighted.
4. Call finalize_and_report once at the end if you changed anything.
5. Reply with a concise Markdown review: what was done, key numbers (copied from tool results,
   never invented), what you changed and why, and remaining risks.
6. End with "Advice for the microscope operator", built from `acquisition_feedback` in the
   summary: signal and dose gain, calibration, beam position, ellipticity, zone axes, preferred
   orientation, precession angle and frames needed. Only give advice its numbers support
   (respect the significance and frame-count caveats), and say which numbers are not yet
   significant.

Rules: only the unit-cell metric may be used (no atomic positions, no space-group information).
Never invent numbers. Stay within 25 tool calls."""

TOOLS = [
    {"name": "get_summary", "description": "Run summary: frames, indexing, ambiguity, merging statistics.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "list_flagged_frames",
     "description": "Frames with quality flags or excluded from the merge, with their key numbers.",
     "input_schema": {"type": "object", "properties": {
         "limit": {"type": "integer", "description": "Maximum frames to return (default 50)."}},
         "additionalProperties": False}},
    {"name": "get_frame", "description": "All numbers for one frame.",
     "input_schema": {"type": "object", "properties": {"frame": {"type": "string"}},
                      "required": ["frame"], "additionalProperties": False}},
    {"name": "rerun_frame",
     "description": "Re-index and re-integrate one frame with other parameters. Keeps the new result "
                    "only if it indexes more spots without a worse rms, unless force is true.",
     "input_schema": {"type": "object", "properties": {
         "frame": {"type": "string"},
         "nstrong": {"type": "integer"}, "rtol": {"type": "number"},
         "atol_deg": {"type": "number"}, "tol_px": {"type": "number"},
         "force": {"type": "boolean"}},
         "required": ["frame"], "additionalProperties": False}},
    {"name": "exclude_frame", "description": "Leave a frame out of the merge, with a reason.",
     "input_schema": {"type": "object", "properties": {
         "frame": {"type": "string"}, "reason": {"type": "string"}},
         "required": ["frame", "reason"], "additionalProperties": False}},
    {"name": "include_frame", "description": "Undo exclude_frame.",
     "input_schema": {"type": "object", "properties": {"frame": {"type": "string"}},
                      "required": ["frame"], "additionalProperties": False}},
    {"name": "finalize_and_report",
     "description": "Re-run ambiguity resolution, merging and validation, rewrite the hkl file and "
                    "report, and return the new summary.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


class Tools:
    def __init__(self, session: pipeline.Session, hkl_path, report_dir):
        self.s, self.hkl, self.report = session, hkl_path, report_dir
        self.log: list[str] = []

    def _rows(self):
        return {r["frame"]: r for r in pipeline.frame_rows(self.s)}

    def get_summary(self):
        return pipeline.summary(self.s)

    def list_flagged_frames(self, limit: int = 50):
        keys = ["frame", "quality", "n_spots", "n_indexed", "rms_px", "chance_corrected",
                "zone_angle_deg", "ab_choice", "ab_margin", "ab_stability", "ab_overlap", "flags", "excluded"]
        rows = [r for r in self._rows().values()
                if r.get("flags") or r.get("excluded") or (r["keep"] and not r.get("indexed_ok"))]
        return pipeline._clean([{k: r.get(k) for k in keys} for r in rows[: max(1, int(limit))]])

    def get_frame(self, frame: str):
        r = self._rows().get(frame)
        return pipeline._clean(r) if r else {"error": f"unknown frame {frame}"}

    def rerun_frame(self, frame: str, force: bool = False, **params):
        if frame not in self.s.results:
            return {"error": f"unknown frame {frame}"}
        allowed = {"nstrong": int, "rtol": float, "atol_deg": float, "tol_px": float}
        over = {k: allowed[k](v) for k, v in params.items() if k in allowed and v is not None}
        old = self.s.results[frame]
        new = pipeline.rerun_frame(self.s, frame, **over)
        oi, ni = old.indexing, new.indexing
        o_n = oi.n_indexed if oi is not None and oi.ok else 0
        n_n = ni.n_indexed if ni is not None and ni.ok else 0
        better = n_n > o_n and (o_n == 0 or ni.rms_px <= oi.rms_px * 1.1)
        if not (better or force):
            self.s.results[frame] = old
        kept = "new" if (better or force) else "old"
        self.log.append(f"rerun {frame} {over}: {o_n} -> {n_n} indexed, kept {kept}")
        return pipeline._clean({"frame": frame, "params": over, "old_indexed": o_n, "new_indexed": n_n,
                                "old_rms_px": oi.rms_px if oi is not None else None,
                                "new_rms_px": ni.rms_px if ni is not None else None, "kept": kept})

    def exclude_frame(self, frame: str, reason: str):
        self.s.manual_excluded[frame] = f"agent: {reason}"
        self.log.append(f"exclude {frame}: {reason}")
        return {"frame": frame, "excluded": True}

    def include_frame(self, frame: str):
        self.s.manual_excluded.pop(frame, None)
        self.log.append(f"include {frame}")
        return {"frame": frame, "excluded": False}

    def finalize_and_report(self):
        pipeline.finalize(self.s, log=lambda m: self.log.append(m))
        return pipeline.write_outputs(self.s, self.hkl, self.report)

    def call(self, name: str, args: dict):
        if name not in {t["name"] for t in TOOLS} or not isinstance(args, dict):
            raise ValueError(f"unknown tool or bad input: {name}")
        return getattr(self, name)(**args)


def supervise(session: pipeline.Session, hkl_path, report_dir, model: str = MODEL,
              max_turns: int = 20, valency_url: str | None = None) -> str:
    import anthropic

    client = anthropic.Anthropic()
    tools = Tools(session, hkl_path, report_dir)
    betas = ["server-side-fallback-2026-07-01"]
    extra = {}
    api_tools = list(TOOLS)
    valency_url = valency_url or os.environ.get("VALENCY_MCP_URL")
    prompt = ("Review this run. Start with get_summary and list_flagged_frames.")
    if valency_url:
        server = {"type": "url", "url": valency_url, "name": "valency"}
        if os.environ.get("VALENCY_TOKEN"):
            server["authorization_token"] = os.environ["VALENCY_TOKEN"]
        extra["mcp_servers"] = [server]
        api_tools.append({"type": "mcp_toolset", "mcp_server_name": "valency"})
        betas.append("mcp-client-2025-11-20")
        prompt += (" Use the Valency tools to find and cite 2-4 papers relevant to indexing "
                   "ambiguity in serial crystallography and intensity corrections for precession "
                   "electron diffraction; list them under References.")
    messages = [{"role": "user", "content": prompt}]
    text = ""
    for _ in range(max_turns):
        resp = client.beta.messages.create(
            model=model, max_tokens=16000, system=SYSTEM, tools=api_tools, messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": "high"},
            betas=betas, fallbacks="default", **extra)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            text = "The model declined this request; the pipeline outputs are unchanged."
            break
        if resp.stop_reason == "pause_turn":
            continue
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            text = "\n".join(b.text for b in resp.content if b.type == "text")
            break
        results = []
        for b in calls:
            try:
                out = tools.call(b.name, b.input)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, default=str)[:60000]})
            except Exception as e:      # report the failure to the model, keep going
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})
    else:
        text = "Stopped after the maximum number of turns."
    review = text + "\n\n---\nActions taken by the agent:\n" + \
        ("\n".join(f"- {a}" for a in tools.log) or "- none")
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    (Path(report_dir) / "agent_review.md").write_text(review, encoding="utf-8")
    return review
