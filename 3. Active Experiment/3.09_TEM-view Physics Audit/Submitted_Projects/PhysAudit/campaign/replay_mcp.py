"""Replay a recorded design over MCP stdio, without model or literature credentials."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def replay(workspace):
    spec = json.loads((ROOT / "campaign/specs/optics_h01_lens_current_differential.json").read_text())
    archive = json.loads(next((ROOT / "results/audit/hypotheses").glob("*4235ed23.json")).read_text())
    assert spec["passage"] == archive["passage"]
    params = StdioServerParameters(command=sys.executable, args=["-m", "mic3.mcp_server"],
                                   env={**os.environ, "MIC3_REPLAY_DIR": workspace})
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()

        async def call(tool, **kw):
            result = await client.call_tool(tool, kw)
            if result.is_error:
                raise RuntimeError(result.content)
            return result.structured_content or json.loads(result.content[0].text)

        refused = await call("run_audit_sweep", hypothesis_id=archive["id"])
        assert refused["error"] == "GATE_REFUSED", refused
        registered = await call("register_hypothesis", hypothesis=spec)
        assert registered["id"] == archive["id"], registered
        assert registered["predictions"] == archive["predictions"]
        measured = await call("run_audit_sweep", hypothesis_id=registered["id"], point_indices=[0, 8, 9])
        assert measured["n_valid"] == 3 and measured["n_pass"] == 1, measured
        assert [p["passed"] for p in measured["points"]] == [False, False, True]
        # Only absolute errors have meaning against a matched zero.
        for point in measured["points"]:
            point.pop("rel_residual", None)
        measured["summary"] = {"max_abs_residual": measured["summary"]["max_abs_residual"]}
        print(json.dumps({"transport": "MCP stdio", "unregistered_sweep": refused["error"],
                          "registered_design": registered["id"], "archive_sha256": archive["content_hash"],
                          "replay_sha256": registered["content_hash"], "sweep": measured}, indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        asyncio.run(replay(work))
