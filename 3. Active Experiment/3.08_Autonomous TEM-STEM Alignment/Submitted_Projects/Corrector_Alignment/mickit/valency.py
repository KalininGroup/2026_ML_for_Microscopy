# Valency paper search over MCP (https://mcp.valency.io/, OAuth sign-in in the browser).
# free plan is 100 calls/day, so every result is cached on disk and repeats cost nothing.
# first use: uv run python -m mickit.valency   (opens the browser to sign in)
import os, json, hashlib
from pathlib import Path
from fastmcp.client.auth import OAuth
from key_value.aio.stores.filetree import FileTreeStore
from key_value.aio.stores.filetree.store import (FileTreeV1KeySanitizationStrategy,
                                                 FileTreeV1CollectionSanitizationStrategy)
from mickit import mcp

URL = "https://mcp.valency.io/"  # trailing slash matters for the OAuth callback
HOME = Path.home() / ".mickit"
CACHE = Path(__file__).resolve().parent.parent / "cache" / "valency.json"
MAX_CHARS = 8000  # cap what goes back to the model per call

# the subset that's useful mid-experiment. the other ~30 tools are author/trend analytics
CORE = ["semantic_search_papers", "search_by_abstract", "get_paper_by_id", "find_similar_papers",
        "get_citing_papers", "export_papers_bibtex"]

calls_made = 0


def auth():
    # tokens live in the user folder, not the project
    # the store's keys contain the URL; sanitize them or windows rejects the ':' in the path
    d = HOME / "oauth"
    d.mkdir(parents=True, exist_ok=True)
    store = FileTreeStore(data_directory=d,
                          key_sanitization_strategy=FileTreeV1KeySanitizationStrategy(d),
                          collection_sanitization_strategy=FileTreeV1CollectionSanitizationStrategy(d))
    return OAuth(URL, client_name="mickit", token_storage=store)


def _load():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _save(c):
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(c, indent=1))


def cached(name, fn):
    def run(**kw):
        global calls_made
        key = hashlib.sha1(json.dumps([name, kw], sort_keys=True).encode()).hexdigest()
        c = _load()
        if key in c:
            text = c[key]["text"]
        else:
            text, _ = fn(**kw)
            calls_made += 1
            c[key] = {"tool": name, "args": kw, "text": text}
            _save(c)
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + f"\n[truncated, {len(text)} chars total]"
        return text, []
    return run


def tools(only=CORE):
    return mcp.tools(URL, auth=auth(), only=only, wrap=cached)


def search(query, **kw):
    # for scripts and notebooks, same cache as the agent
    return cached("semantic_search_papers",
                  lambda **a: mcp.call(URL, "semantic_search_papers", auth(), **a))(query=query, **kw)[0]


if __name__ == "__main__":
    # sign in once and check the connection
    print(mcp.call(URL, "list_sources", auth())[0][:2000])
    print("\ntools:", [t.name for t in mcp.list_tools(URL, auth())])
