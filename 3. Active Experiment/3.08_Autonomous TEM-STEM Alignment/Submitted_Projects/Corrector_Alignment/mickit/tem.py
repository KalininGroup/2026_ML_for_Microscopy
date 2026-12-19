# TEM-view (Northwestern) twin: python package for scripts, MCP server for agents.
# needs Node.js 20+ on PATH and $env:PYTHONUTF8 = "1" (temview reads node's output in the
# windows codepage otherwise and crashes on the first non-ASCII character)
import os
from pathlib import Path
from fastmcp.client.transports import StdioTransport
from mickit import mcp

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "vendor/TEM-view/tools/temview-mcp/server.mjs"
OUT = ROOT / "runs/temview"
# exhibit_* tools need a browser tab connected; headless runs only use these
HEADLESS = ["simulate", "footprint"]


def transport():
    # a fresh node process per connection, so nothing carries over between tool calls
    return StdioTransport("node", [str(SERVER)], env={**os.environ, "TEMVIEW_OUT": str(OUT)})


def tools(only=HEADLESS):
    return mcp.tools(transport(), only=only)


if __name__ == "__main__":
    import sys
    if not sys.flags.utf8_mode:
        print("set $env:PYTHONUTF8 = '1' first")
    for t in mcp.list_tools(transport()):
        print(t.name)
