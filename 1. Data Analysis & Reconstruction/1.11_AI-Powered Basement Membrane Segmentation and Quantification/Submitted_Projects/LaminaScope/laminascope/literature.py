"""Literature search through the Valency MCP server (https://mcp.valency.io/).

This is a small MCP client: JSON-RPC over HTTP with an OAuth sign-in in the browser, as the server asks for.
Only search text is ever sent. No image and no measurement table leaves the computer.

Nothing here writes prose. A search returns the papers the server returned, with their own titles and
abstracts, so a citation shown in the app is always one the server actually gave.
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field

DEFAULT_URL = "https://mcp.valency.io/"
PROTOCOL = "2025-06-18"
CLIENT_NAME = "LaminaScope"


def server_url() -> str:
    return os.environ.get("LAMINASCOPE_VALENCY_URL", DEFAULT_URL)


def store_path() -> str:
    return os.environ.get("LAMINASCOPE_VALENCY_STORE", os.path.join(os.path.expanduser("~"), ".laminascope", "valency.json"))


class McpError(Exception):
    pass


class NeedsSignIn(McpError):
    pass


# ----------------------------------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------------------------------
def _http(url, data=None, headers=None, timeout=40, method=None):
    """Returns (status, headers, body bytes). HTTP errors are returned, not raised."""
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()
    except (urllib.error.URLError, OSError) as e:
        raise McpError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {getattr(e, 'reason', e)}")


def _json(body: bytes):
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------
# OAuth (authorization code with PKCE, dynamic client registration, loopback redirect)
# ----------------------------------------------------------------------------------------------
class OAuth:
    def __init__(self, url: str | None = None, store: str | None = None):
        self.url = url or server_url()
        self.store = store or store_path()
        self.state = self._load()

    def _load(self) -> dict:
        try:
            with open(self.store) as f:
                d = json.load(f)
            return d if d.get("server_url") == self.url else {}
        except (OSError, ValueError):
            return {}

    def _save(self):
        os.makedirs(os.path.dirname(self.store), exist_ok=True)
        fd = os.open(self.store, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.state, f)

    def sign_out(self):
        self.state = {}
        try:
            os.remove(self.store)
        except OSError:
            pass

    @property
    def signed_in(self) -> bool:
        return bool(self.state.get("access_token"))

    def discover(self) -> dict:
        """Find the authorization server the way the MCP specification describes it."""
        base = self.url.rstrip("/")
        meta_url = base + "/.well-known/oauth-protected-resource"
        status, headers, _ = _http(self.url, data=b"{}", headers={"Content-Type": "application/json"})
        m = re.search(r'resource_metadata="([^"]+)"', headers.get("WWW-Authenticate", "") or "")
        if m:
            meta_url = m.group(1)
        res = _json(_http(meta_url)[2]) or {}
        issuer = (res.get("authorization_servers") or [base])[0].rstrip("/")
        meta = None
        for path in ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"):
            status, _, body = _http(issuer + path)
            meta = _json(body) if status == 200 else None
            if meta and meta.get("authorization_endpoint"):
                break
        if not meta or not meta.get("authorization_endpoint") or not meta.get("token_endpoint"):
            raise McpError("the server did not say how to sign in (no authorization server metadata)")
        meta["resource"] = res.get("resource") or base
        meta["scopes"] = res.get("scopes_supported") or meta.get("scopes_supported") or []
        return meta

    def sign_in(self, open_browser=webbrowser.open, timeout: float = 300.0, say=None) -> None:
        """Open the sign-in page in the browser and wait for it to come back to this computer."""
        say = say or (lambda *_: None)
        say("Asking the server how to sign in…")
        meta = self.discover()
        got: dict = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):                                     # noqa: N802
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                if "code" in q or "error" in q:
                    got.update({k: v[0] for k, v in q.items()})
                    text = "Signed in. You can close this tab and go back to LaminaScope." if "code" in q else \
                        "Sign-in was not completed. You can close this tab."
                else:
                    text = "LaminaScope is waiting for the sign-in to finish."
                body = f"<html><body style='font:16px sans-serif;margin:3em'>{text}</body></html>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        httpd.timeout = 1.0
        redirect = f"http://127.0.0.1:{httpd.server_address[1]}/callback"
        try:
            client_id = None
            if meta.get("registration_endpoint"):
                say("Registering this app with the server…")
                status, _, body = _http(meta["registration_endpoint"], method="POST",
                                        headers={"Content-Type": "application/json"},
                                        data=json.dumps({"client_name": CLIENT_NAME, "redirect_uris": [redirect],
                                                         "grant_types": ["authorization_code", "refresh_token"],
                                                         "response_types": ["code"],
                                                         "token_endpoint_auth_method": "none"}).encode())
                reg = _json(body) or {}
                client_id = reg.get("client_id")
                if status >= 300 or not client_id:
                    raise McpError(f"the server refused to register this app (HTTP {status}): "
                                   f"{reg.get('error_description') or reg.get('error') or body[:200].decode('utf-8', 'replace')}")
            else:
                raise McpError("the server does not offer automatic app registration")
            verifier = secrets.token_urlsafe(48)
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            state = secrets.token_urlsafe(16)
            params = {"response_type": "code", "client_id": client_id, "redirect_uri": redirect, "state": state,
                      "code_challenge": challenge, "code_challenge_method": "S256", "resource": meta["resource"]}
            if meta["scopes"]:
                params["scope"] = " ".join(meta["scopes"])
            url = meta["authorization_endpoint"] + ("&" if "?" in meta["authorization_endpoint"] else "?") + \
                urllib.parse.urlencode(params)
            say("Finish the sign-in in the browser window that just opened…")
            open_browser(url)
            end = time.time() + timeout
            while not got and time.time() < end:
                httpd.handle_request()
        finally:
            httpd.server_close()
        if not got:
            raise McpError("the sign-in was not finished in time")
        if "error" in got:
            raise McpError(f"sign-in failed: {got.get('error_description') or got['error']}")
        if got.get("state") != state:
            raise McpError("sign-in answer did not match the request (state mismatch); nothing was stored")
        tok = self._token_request(meta["token_endpoint"], {
            "grant_type": "authorization_code", "code": got["code"], "redirect_uri": redirect,
            "client_id": client_id, "code_verifier": verifier, "resource": meta["resource"]})
        self.state = {"server_url": self.url, "client_id": client_id, "token_endpoint": meta["token_endpoint"],
                      "resource": meta["resource"]}
        self._store_tokens(tok)

    @staticmethod
    def _token_request(endpoint: str, form: dict) -> dict:
        status, _, body = _http(endpoint, method="POST", data=urllib.parse.urlencode(form).encode(),
                                headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
        tok = _json(body) or {}
        if status >= 300 or not tok.get("access_token"):
            raise NeedsSignIn(f"the server did not issue a token (HTTP {status}): "
                              f"{tok.get('error_description') or tok.get('error') or 'no detail'}")
        return tok

    def _store_tokens(self, tok: dict):
        self.state["access_token"] = tok["access_token"]
        if tok.get("refresh_token"):
            self.state["refresh_token"] = tok["refresh_token"]
        self.state["expires_at"] = time.time() + float(tok.get("expires_in") or 3600)
        self._save()

    def refresh(self) -> bool:
        if not self.state.get("refresh_token"):
            return False
        try:
            tok = self._token_request(self.state["token_endpoint"], {
                "grant_type": "refresh_token", "refresh_token": self.state["refresh_token"],
                "client_id": self.state["client_id"], "resource": self.state.get("resource", "")})
        except McpError:
            return False
        self._store_tokens(tok)
        return True

    def token(self) -> str | None:
        env = os.environ.get("VALENCY_TOKEN")
        if env:
            return env
        if not self.signed_in:
            return None
        if time.time() > self.state.get("expires_at", 0) - 60:
            self.refresh()
        return self.state.get("access_token")


# ----------------------------------------------------------------------------------------------
# MCP over streamable HTTP
# ----------------------------------------------------------------------------------------------
class McpClient:
    def __init__(self, auth: OAuth | None = None, url: str | None = None, timeout: float = 60.0):
        self.auth = auth or OAuth(url)
        self.url = url or self.auth.url
        self.timeout = timeout
        self.session = None
        self.version = PROTOCOL
        self.tools: dict[str, dict] = {}
        self.server_info: dict = {}
        self._id = 0
        self._lock = threading.Lock()

    def _post(self, payload: dict, retry: bool = True):
        token = self.auth.token()
        if not token:
            raise NeedsSignIn("not signed in to Valency")
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "Authorization": f"Bearer {token}", "MCP-Protocol-Version": self.version}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        status, rh, body = _http(self.url, data=json.dumps(payload).encode(), headers=headers, timeout=self.timeout)
        if status == 401:
            if retry and self.auth.refresh():
                return self._post(payload, retry=False)
            raise NeedsSignIn("the sign-in has expired; please sign in again")
        if status == 404 and self.session and retry:              # the server forgot the session: start over
            self.session = None
            self.connect()
            return self._post(payload, retry=False)
        if rh.get("Mcp-Session-Id"):
            self.session = rh.get("Mcp-Session-Id")
        if "id" not in payload:
            return None
        if status >= 300:
            msg = (_json(body) or {}).get("error", {})
            raise McpError(f"server error (HTTP {status}): {msg.get('message') if isinstance(msg, dict) else msg or body[:200]}")
        text = body.decode("utf-8", "replace")
        messages = []
        if "text/event-stream" in (rh.get("Content-Type") or ""):
            for event in re.split(r"\r?\n\r?\n", text):
                data = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
                if data:
                    try:
                        messages.append(json.loads(data))
                    except ValueError:
                        pass
        else:
            m = _json(body)
            messages = m if isinstance(m, list) else [m] if m else []
        for m in messages:
            if isinstance(m, dict) and m.get("id") == payload["id"]:
                if "error" in m:
                    raise McpError(str(m["error"].get("message", m["error"])))
                return m.get("result", {})
        raise McpError("the server sent no answer to the request")

    def _request(self, method: str, params: dict | None = None):
        with self._lock:
            self._id += 1
            payload = {"jsonrpc": "2.0", "id": self._id, "method": method}
            if params is not None:
                payload["params"] = params
            return self._post(payload)

    def connect(self) -> list[str]:
        res = self._request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": CLIENT_NAME, "version": "0.2"}})
        self.version = res.get("protocolVersion", PROTOCOL)
        self.server_info = res.get("serverInfo", {})
        with self._lock:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools, cursor = {}, None
        for _ in range(20):
            res = self._request("tools/list", {"cursor": cursor} if cursor else {})
            for t in res.get("tools", []):
                self.tools[t["name"]] = t
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return sorted(self.tools)

    def call(self, name: str, arguments: dict) -> dict:
        if not self.tools:
            self.connect()
        if name not in self.tools:
            raise McpError(f"the server has no tool called {name}")
        res = self._request("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise McpError(result_text(res)[:400] or f"{name} failed")
        return res


def result_text(res: dict) -> str:
    return "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")


# ----------------------------------------------------------------------------------------------
# Papers
# ----------------------------------------------------------------------------------------------
@dataclass
class Paper:
    title: str
    id: str = ""
    authors: str = ""
    year: str = ""
    venue: str = ""
    doi: str = ""
    url: str = ""
    abstract: str = ""
    found_by: str = ""
    raw: dict = field(default_factory=dict, repr=False)

    def link(self) -> str:
        if self.doi:
            return "https://doi.org/" + self.doi
        return self.url

    def cite(self) -> str:
        bits = [self.authors or "Unknown authors", f"({self.year})" if self.year else "", self.title.rstrip(".") + ".",
                self.venue, ("doi:" + self.doi) if self.doi else self.url]
        return " ".join(b for b in bits if b)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw")
        return d


def _first(d: dict, *keys):
    for k in keys:
        v = d.get(k)
        if v not in (None, "", [], {}):
            return v
    return ""


def _authors(v) -> str:
    if isinstance(v, str):
        names = [a.strip() for a in re.split(r";|\band\b", v) if a.strip()] if ";" in v else [v.strip()]
    elif isinstance(v, list):
        names = [(a.get("name") or a.get("full_name") or " ".join(filter(None, [a.get("given"), a.get("family")])))
                 if isinstance(a, dict) else str(a) for a in v]
    else:
        names = []
    names = [n for n in names if n]
    if len(names) > 4:
        return ", ".join(names[:3]) + f", … ({len(names)} authors)"
    return ", ".join(names)


def _to_paper(d: dict) -> Paper:
    doi = str(_first(d, "doi", "DOI")).replace("https://doi.org/", "").strip()
    date = str(_first(d, "year", "publication_year", "published", "publication_date", "date", "update_date", "created"))
    year = (re.search(r"(19|20)\d\d", date) or [""])[0] if date else ""
    pid = str(_first(d, "paper_id", "id", "arxiv_id", "pmid", "identifier"))
    url = str(_first(d, "url", "link", "pdf_url", "abs_url"))
    return Paper(title=re.sub(r"\s+", " ", str(_first(d, "title", "name"))).strip(), id=pid,
                 authors=_authors(_first(d, "authors", "author", "authors_parsed", "author_names")), year=year,
                 venue=str(_first(d, "venue", "journal", "journal_ref", "journal_name", "source")), doi=doi, url=url,
                 abstract=re.sub(r"\s+", " ", str(_first(d, "abstract", "summary", "snippet", "description"))).strip(),
                 raw=d)


def _find_paper_dicts(obj, out: list):
    if isinstance(obj, dict):
        if isinstance(obj.get("title"), str) and obj["title"].strip():
            out.append(obj)
            return
        for v in obj.values():
            _find_paper_dicts(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _find_paper_dicts(v, out)


def extract_papers(res: dict) -> tuple[list[Paper], str]:
    """Papers found in a tool result, plus the plain text when no structured papers could be read."""
    found: list[dict] = []
    if res.get("structuredContent"):
        _find_paper_dicts(res["structuredContent"], found)
    text = result_text(res)
    if not found and text.strip():
        data = None
        try:
            data = json.loads(text)
        except ValueError:
            m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
            if m:
                try:
                    data = json.loads(m.group(1))
                except ValueError:
                    data = None
        if data is not None:
            _find_paper_dicts(data, found)
    papers, seen = [], set()
    for d in found:
        p = _to_paper(d)
        key = p.doi.lower() or p.id or p.title.lower()
        if p.title and key not in seen:
            seen.add(key)
            papers.append(p)
    return papers, ("" if papers else text.strip())


_STOP = set("a an the of in on for to and or with by from at as is are was were be been this that these those it its "
            "what which how why does do can may into than then there their our we between within about during".split())


def best_sentences(abstract: str, query: str, n: int = 2, max_chars: int = 420) -> str:
    """The sentences of an abstract that share most words with the query, in their original order."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", abstract) if len(s.strip()) > 20]
    if not sents:
        return abstract[:max_chars]
    q = {w for w in re.findall(r"[a-z]{3,}", query.lower()) if w not in _STOP}
    score = [len(q & set(re.findall(r"[a-z]{3,}", s.lower()))) for s in sents]
    keep = sorted(sorted(range(len(sents)), key=lambda i: (-score[i], i))[:n])
    out = " … ".join(sents[i] for i in keep)
    return out if len(out) <= max_chars else out[:max_chars].rsplit(" ", 1)[0] + "…"


# ----------------------------------------------------------------------------------------------
# A search session: what the side bar talks to
# ----------------------------------------------------------------------------------------------
_QUERY_KEYS = ("query", "q", "text", "search_query", "abstract", "title", "keywords")
_ID_KEYS = ("paper_id", "id", "arxiv_id", "identifier", "paper", "doi")
_LIMIT_KEYS = ("limit", "max_results", "top_k", "n_results", "num_results", "k", "size")
DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.I)


class LiteratureSession:
    def __init__(self, client: McpClient | None = None):
        self.client = client or McpClient()

    @property
    def signed_in(self) -> bool:
        return bool(self.client.auth.token())

    def _args(self, tool: str, keys, value, n: int | None = None) -> dict:
        props = (self.client.tools[tool].get("inputSchema") or {}).get("properties") or {}
        required = (self.client.tools[tool].get("inputSchema") or {}).get("required") or []
        key = next((k for k in keys if k in props), None) or next(
            (k for k in required if (props.get(k) or {}).get("type") in ("string", None)), None) or keys[0]
        args = {key: value}
        if n:
            lk = next((k for k in _LIMIT_KEYS if k in props), None)
            if lk:
                args[lk] = int(n)
        return args

    def _papers(self, tool: str, args: dict, found_by: str) -> tuple[list[Paper], str]:
        papers, text = extract_papers(self.client.call(tool, args))
        for p in papers:
            p.found_by = found_by
        return papers, text

    def search(self, query: str, n: int = 6, since_year: int | None = None) -> tuple[list[Paper], str]:
        if not self.client.tools:
            self.client.connect()
        m = DOI_RE.search(query)
        if m and "get_paper_by_id" in self.client.tools and len(query.strip()) < len(m.group(0)) + 12:
            return self._papers("get_paper_by_id", self._args("get_paper_by_id", _ID_KEYS, m.group(0).rstrip(".,)")), query)
        tool = next((t for t in ("semantic_search_papers", "search_by_abstract", "search_by_title") if t in self.client.tools), None)
        if tool is None:
            raise McpError("the server offers no paper search tool")
        args = self._args(tool, _QUERY_KEYS, query, n)
        if since_year:
            props = (self.client.tools[tool].get("inputSchema") or {}).get("properties") or {}
            key = next((k for k in ("start_date", "date_from", "from_date", "published_after") if k in props), None)
            if key is None:
                raise McpError("this search tool offers no date filter")
            args[key] = f"{int(since_year)}-01-01"
        return self._papers(tool, args, query)

    def search_many(self, queries: list[str], n: int | None = None, since_year: int | None = None) -> tuple[list[Paper], str]:
        """Several searches merged, without duplicates, keeping the order in which papers first appeared."""
        out, seen, texts = [], set(), []
        n = n or (6 if len(queries) == 1 else 4)
        for q in queries:
            papers, text = self.search(q, n, since_year)
            if text:
                texts.append(text)
            for p in papers:
                key = p.doi.lower() or p.id or p.title.lower()
                if key not in seen:
                    seen.add(key)
                    out.append(p)
        return out, ("" if out else "\n\n".join(texts))

    def _by_paper(self, tool: str, paper: Paper, label: str, n: int) -> tuple[list[Paper], str]:
        if not self.client.tools:
            self.client.connect()
        if tool not in self.client.tools:
            raise McpError(f"the server has no tool called {tool}")
        ident = paper.id or paper.doi
        if not ident:
            raise McpError("this paper came without an identifier, so it cannot be looked up")
        return self._papers(tool, self._args(tool, _ID_KEYS, ident, n), f"{label}: {paper.title[:70]}")

    def similar(self, paper: Paper, n: int = 6):
        return self._by_paper("find_similar_papers", paper, "similar to", n)

    def citing(self, paper: Paper, n: int = 6):
        return self._by_paper("get_citing_papers", paper, "citing", n)
