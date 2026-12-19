"""The scan co-pilot as an MCP server for a lab agent (work package M1): see README.md in this folder.

`runner`: the scan process (no language model). `server`: the MCP server, seven tools. `demo`: demo and self-check.
All three share one session folder: `scan_000.jsonl`, `scan_001.jsonl`, ... (logs) and `commands.jsonl`.
Inside this package `import mcp` still means the installed `mcp` package (absolute imports); start the modules
with `python -m copilot.mcp.<name>`, never as a file.
"""
