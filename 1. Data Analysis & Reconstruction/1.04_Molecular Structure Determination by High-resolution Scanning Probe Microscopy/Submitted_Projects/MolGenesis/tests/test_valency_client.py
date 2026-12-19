"""The MCP client is tested against a local stand-in server, so no token or network is needed."""
import importlib.util, json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

spec = importlib.util.spec_from_file_location("valency_literature", Path(__file__).resolve().parents[1] / "scripts" / "valency_literature.py")
vl = importlib.util.module_from_spec(spec); spec.loader.exec_module(vl)
SEEN = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((msg.get("method"), self.headers.get("Authorization"), self.headers.get("Mcp-Session-Id")))
        if "id" not in msg:
            self.send_response(202); self.end_headers(); return
        if msg["method"] == "initialize": result = dict(protocolVersion="2025-11-25", capabilities={}, serverInfo=dict(name="fake"))
        elif msg["method"] == "tools/list":
            result = dict(tools=[dict(name="semantic_search_papers", inputSchema=dict(properties=dict(limit=dict(type="integer"), query=dict(type="string")), required=["query"])), dict(name="list_sources", inputSchema={})])
        elif msg["params"]["name"] == "list_sources": result = dict(structuredContent=dict(sources=["arxiv"]))
        else: result = dict(content=[dict(type="text", text=json.dumps(dict(results=[dict(id="1706.03762", title="A paper", abstract="long text", year=2017)], asked=msg["params"]["arguments"])))])
        payload = json.dumps(dict(jsonrpc="2.0", id=msg["id"], result=result))
        sse = msg["method"] == "tools/call"                      # answer tool calls as an event stream, the rest as JSON
        body = ("event: message\ndata: " + payload + "\n\n").encode() if sse else payload.encode()
        self.send_response(200); self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
        self.send_header("Mcp-Session-Id", "s1"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


def test_handshake_search_and_no_abstracts_kept():
    srv = HTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        bond = vl.Bond(url=f"http://127.0.0.1:{srv.server_port}/", token="test-token")
        tools = bond.tools()
        assert bond.call("list_sources") == {"sources": ["arxiv"]}
        ps, raw = vl.search(bond, tools, "open-set rejection")
        assert raw["asked"] == {"query": "open-set rejection"}           # argument name read from the tool's schema
        assert ps == [{"id": "1706.03762", "title": "A paper", "year": 2017}]   # abstract dropped
        assert [m for m, _, _ in SEEN][:2] == ["initialize", "notifications/initialized"]
        assert all(a == "Bearer test-token" for _, a, _ in SEEN) and SEEN[-1][2] == "s1"
    finally:
        srv.shutdown()
