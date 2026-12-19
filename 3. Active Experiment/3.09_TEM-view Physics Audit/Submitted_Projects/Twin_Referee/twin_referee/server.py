"""MCP server: an AI agent drives the simulated microscope, and plain code keeps the rules and the score.

    python -m twin_referee.server --twin original --ledger my_session.jsonl

The agent can read the laws, propose experiments, run them and file one final report. It cannot change a limit, a formula or
a verdict, it cannot test a law outside the range where the law is valid, and it cannot accuse a law that two different
experiments have not already broken. Every proposal is logged before it is measured, also the ones that show nothing.
"""
import argparse
import struct
import zlib
from pathlib import Path
import numpy as np
try:
    from mcp.server.mcpserver import Image, MCPServer                       # mcp 2
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer, Image              # mcp 1
from .laws import LAWS
from .referee import Ledger, Referee
from .twin import connect, connect_folder

RULES = """You are auditing a simulated electron microscope. Find out which laws of physics it breaks, and why.
1. Call laws() first. Each law has a range where it is valid and a limit fixed in advance.
2. propose() an experiment with a reason, then run() it. The verdict comes from code, not from you.
3. A law counts as BROKEN only after two different experiments break it, so confirm a surprise in another setting.
4. Finish with report(): the laws you accuse and the most likely cause in plain words. Accusing nothing is a valid answer."""
VIEW = {"mode", "specimen", "kV", "fov_nm", "defocus_nm", "dose", "realistic", "detector", "thickness_nm", "temperature_K", "holder", "convergence_mrad"}


def png(a):
    """A grey PNG from a 2D array (0.5 to 99.5 percentile), with the standard library only."""
    lo, hi = np.percentile(a, (0.5, 99.5))
    g = (np.clip((a - lo) / (hi - lo or 1), 0, 1) * 255).astype(np.uint8)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = b"".join(b"\0" + r.tobytes() for r in g)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", g.shape[1], g.shape[0], 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def make(ref):
    app = MCPServer("twin-referee", instructions=RULES)

    @app.tool()
    def laws() -> list:
        """The laws that can be tested: what each one says, what is measured, the allowed band and the settings it takes."""
        return [dict(id=x.id, law=x.statement, measures=x.quantity, allowed_band=[round(b, 3) for b in x.band], settings={k: list(v) for k, v in x.scope.items()},
                     example=x.panel[0]) for x in LAWS.values()]

    @app.tool()
    async def why(law_id: str) -> dict:
        """Where a law comes from: its sources, how its limit was chosen, and the Valency search that found each source.
        With VALENCY_TOKEN set, the referee re-runs each search live through Valency MCP Bond and logs the request id."""
        from . import valency
        x = LAWS[law_id]
        out = dict(law=x.statement, limit=x.why_band, sources=list(x.cites))
        if valency.available():
            try:
                out["checked_now_through_valency"] = await valency.why_live(x, ref.ledger)
            except Exception as e:                      # the audit goes on without the live check, and says so
                out["valency_error"] = str(e)[:200]
        return out

    @app.tool()
    def propose(law_id: str, settings: dict, reason: str) -> dict:
        """Put an experiment on the record before it is run. Say why it is worth doing. Returns its number and the limits it will be judged by."""
        return ref.propose(law_id, settings, reason)

    @app.tool()
    def run(proposal: int) -> dict:
        """Run a proposed experiment. Returns what was measured, what physics expects, and the verdict."""
        return ref.run(proposal)

    @app.tool()
    def look(settings: dict) -> Image:
        """Take a picture to look at. It never counts as evidence."""
        bad = set(settings) - VIEW
        if bad:
            raise ValueError(f"look() does not take {sorted(bad)}; it takes {sorted(VIEW)}")
        from .laws import start
        start(ref.tem, **settings)
        a = ref.tem.acquire()
        x = next(np.array(a[k], float) for k in ("image", "pattern", "hologram") if k in a.arrays)
        ref.ledger.add("look", settings=settings)
        return Image(data=png(np.log10(1 + x) if "pattern" in a.arrays else x), format="png")

    @app.tool()
    def record() -> dict:
        """Where things stand: the verdict on each law so far, experiments used, and whether the log is intact."""
        return dict(laws=ref.summary(), experiments_used=ref.spent(), budget=ref.budget, log_intact=ref.ledger.intact())

    @app.tool()
    def report(broken_laws: list, cause: str) -> dict:
        """The final answer, once only: the laws you accuse (may be empty) and the most likely cause. No experiments after this."""
        if ref.closed():
            return dict(refused="a report is already in")
        s = ref.summary()
        no = [x for x in broken_laws if s.get(x) != "BROKEN"]
        if no:
            return dict(refused=f"the record does not support {no}: each needs two different experiments that broke it", record=s)
        ref.ledger.add("report", broken_laws=broken_laws, cause=cause, record=s)
        return dict(accepted=broken_laws, cause=cause, experiments_used=ref.spent())

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", default="original", help="original, repaired, or a planted fault")
    ap.add_argument("--folder", help="a prepared simulator folder instead (used for sealed rounds)")
    ap.add_argument("--ledger", default="evidence/session.jsonl")
    ap.add_argument("--budget", type=int)
    o = ap.parse_args()
    tem = connect_folder(Path(o.folder)) if o.folder else connect(o.twin)
    make(Referee(tem, Ledger(o.ledger), o.budget)).run()


if __name__ == "__main__":
    main()
