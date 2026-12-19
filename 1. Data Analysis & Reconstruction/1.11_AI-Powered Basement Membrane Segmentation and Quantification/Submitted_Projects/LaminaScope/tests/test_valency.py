"""A stand-in for the Valency MCP server, for offline tests. It speaks the same protocol steps the real
server announced when probed (401 with resource metadata, OAuth discovery, dynamic registration, PKCE,
bearer tokens, JSON-RPC over HTTP with JSON or event-stream answers) and returns canned papers."""
import base64
import hashlib
import http.server
import json
import threading
import urllib.parse

PAPERS = [
    {"paper_id": "pm:1", "title": "Multilayering of the capillary basement membrane in chronic rejection",
     "authors": ["A. Author", "B. Writer"], "publication_date": "2019-04-02", "journal": "J Test Pathol",
     "doi": "10.1000/test.1", "abstract": "Background text here. Multilayering of the basement membrane was seen "
     "in capillaries of grafts with chronic antibody-mediated rejection. Other findings were unremarkable."},
    {"paper_id": "pm:2", "title": "Alveolar basement membrane thickness in the human lung",
     "authors": "C. Third; D. Fourth", "year": 2001, "venue": "Lung Morphometry", "doi": "10.1000/test.2",
     "abstract": "We measured the thickness of the alveolar basement membrane by electron microscopy."},
]
TOOLS = [
    {"name": "semantic_search_papers", "inputSchema": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer"}, "start_date": {"type": "string"}}}},
    {"name": "find_similar_papers", "inputSchema": {"type": "object", "required": ["paper_id"], "properties": {
        "paper_id": {"type": "string"}, "limit": {"type": "integer"}}}},
    {"name": "get_citing_papers", "inputSchema": {"type": "object", "required": ["paper_id"], "properties": {
        "paper_id": {"type": "string"}}}},
    {"name": "get_paper_by_id", "inputSchema": {"type": "object", "required": ["paper_id"], "properties": {
        "paper_id": {"type": "string"}}}},
]


class Fake:
    def __init__(self):
        self.calls, self.codes, self.tokens, self.refresh, self.clients = [], {}, set(), {}, {}
        self.expire_next = False
        self.issued = 0
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def _send(self, code, obj=None, headers=None, raw=None, ctype="application/json"):
                body = raw if raw is not None else json.dumps(obj).encode() if obj is not None else b""
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

            def do_GET(self):                                      # noqa: N802
                u = urllib.parse.urlsplit(self.path)
                base = fake.url.rstrip("/")
                if u.path == "/.well-known/oauth-protected-resource":
                    return self._send(200, {"resource": base, "authorization_servers": [base], "scopes_supported": ["email"]})
                if u.path == "/.well-known/oauth-authorization-server":
                    return self._send(200, {"issuer": base, "authorization_endpoint": base + "/authorize",
                                            "token_endpoint": base + "/token", "registration_endpoint": base + "/register",
                                            "code_challenge_methods_supported": ["S256"]})
                if u.path == "/authorize":
                    q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
                    if q.get("client_id") not in fake.clients or q["redirect_uri"] not in fake.clients[q["client_id"]]:
                        return self._send(400, {"error": "invalid_client"})
                    code = "code%d" % len(fake.codes)
                    fake.codes[code] = q
                    loc = q["redirect_uri"] + "?" + urllib.parse.urlencode({"code": code, "state": q["state"]})
                    return self._send(302, headers={"Location": loc})
                self._send(404, {"error": "not found"})

            def do_POST(self):                                     # noqa: N802
                u = urllib.parse.urlsplit(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if u.path == "/register":
                    d = json.loads(body)
                    cid = "client%d" % len(fake.clients)
                    fake.clients[cid] = d["redirect_uris"]
                    return self._send(201, {"client_id": cid, **d})
                if u.path == "/token":
                    f = {k: v[0] for k, v in urllib.parse.parse_qs(body.decode()).items()}
                    if f.get("grant_type") == "authorization_code":
                        q = fake.codes.pop(f.get("code"), None)
                        want = base64.urlsafe_b64encode(hashlib.sha256(f.get("code_verifier", "").encode()).digest()).rstrip(b"=").decode()
                        if not q or q["code_challenge"] != want or q["redirect_uri"] != f.get("redirect_uri"):
                            return self._send(400, {"error": "invalid_grant"})
                    elif f.get("grant_type") == "refresh_token":
                        if f.get("refresh_token") not in fake.refresh:
                            return self._send(400, {"error": "invalid_grant"})
                    else:
                        return self._send(400, {"error": "unsupported_grant_type"})
                    fake.issued += 1
                    tok, ref = "tok%d" % fake.issued, "ref%d" % fake.issued
                    fake.tokens.add(tok)
                    fake.refresh[ref] = True
                    return self._send(200, {"access_token": tok, "refresh_token": ref, "expires_in": 3600, "token_type": "Bearer"})
                # the MCP endpoint itself
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer ") or auth[7:] not in fake.tokens:
                    return self._send(401, {"jsonrpc": "2.0", "error": {"code": -32001, "message": "Missing Authorization header"}, "id": None},
                                      headers={"WWW-Authenticate": 'Bearer resource_metadata="%s/.well-known/oauth-protected-resource"' % fake.url.rstrip("/")})
                if fake.expire_next:
                    fake.expire_next = False
                    fake.tokens.discard(auth[7:])
                    return self._send(401, {"error": "expired"})
                m = json.loads(body)
                if "id" not in m:
                    return self._send(202)
                method, p = m["method"], m.get("params") or {}
                if method == "initialize":
                    return self._send(200, {"jsonrpc": "2.0", "id": m["id"], "result": {
                        "protocolVersion": p["protocolVersion"], "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-valency", "version": "0"}}}, headers={"Mcp-Session-Id": "s1"})
                if method == "tools/list":
                    return self._send(200, {"jsonrpc": "2.0", "id": m["id"], "result": {"tools": TOOLS}})
                if method == "tools/call":
                    fake.calls.append((p["name"], p["arguments"]))
                    a = p["arguments"]
                    if p["name"] == "semantic_search_papers":
                        hits = [x for x in PAPERS if any(w in (x["title"] + x["abstract"]).lower() for w in a["query"].lower().split())]
                        res = {"content": [{"type": "text", "text": json.dumps({"count": len(hits), "papers": hits[:a.get("limit", 10)]})}]}
                    elif p["name"] == "find_similar_papers":
                        res = {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"results": [x for x in PAPERS if x["paper_id"] != a["paper_id"]]}}
                    elif p["name"] == "get_citing_papers":
                        res = {"content": [{"type": "text", "text": "No citing papers were found for " + a["paper_id"]}]}
                    elif p["name"] == "get_paper_by_id":
                        hit = [x for x in PAPERS if a["paper_id"] in (x["paper_id"], x["doi"])]
                        res = {"content": [{"type": "text", "text": json.dumps(hit[0])}]} if hit else \
                            {"isError": True, "content": [{"type": "text", "text": "paper not found"}]}
                    else:
                        return self._send(200, {"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32602, "message": "unknown tool"}})
                    # answer as an event stream, with an unrelated notification first
                    sse = ("event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}) +
                           "\n\nevent: message\ndata: " + json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}) + "\n\n").encode()
                    return self._send(200, raw=sse, ctype="text/event-stream")
                self._send(200, {"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32601, "message": "method not found"}})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d/" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def follow_redirect_like_a_browser(url):
    """Stands in for the user finishing the sign-in in a browser: fetch the page and follow the redirect."""
    import urllib.request
    threading.Thread(target=lambda: urllib.request.urlopen(url, timeout=10).read(), daemon=True).start()


if __name__ == "__main__":
    import time
    f = Fake()
    print(f.url, flush=True)
    while True:
        time.sleep(3600)
