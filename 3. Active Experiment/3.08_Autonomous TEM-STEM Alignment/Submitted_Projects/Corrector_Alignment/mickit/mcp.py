# any MCP server -> run_agent tools. used for the EDMORE twins and for Valency
import asyncio, base64
from fastmcp import Client


async def _call(url, name, args, auth):
    async with Client(url, auth=auth) as c:
        return await c.call_tool(name, args, raise_on_error=False)


async def _list(url, auth):
    async with Client(url, auth=auth) as c:
        return await c.list_tools()


def call(url, name, auth=None, **args):
    """returns (text, [png bytes])"""
    r = asyncio.run(_call(url, name, args, auth))
    text, images = "", []
    for b in r.content:
        if b.type == "text":
            text += b.text
        elif b.type == "image":
            images.append(base64.b64decode(b.data))
    if r.is_error:
        raise RuntimeError(text)
    return text, images


def list_tools(url, auth=None):
    return asyncio.run(_list(url, auth))


def tools(url, auth=None, exclude=(), only=None, wrap=None):
    # wrap(name, fn) lets a caller add caching or counting around each tool
    out = []
    for t in list_tools(url, auth):
        if t.name in exclude or (only and t.name not in only):
            continue
        fn = (lambda n: lambda **kw: call(url, n, auth, **kw))(t.name)
        if wrap:
            fn = wrap(t.name, fn)
        out.append({"name": t.name, "description": t.description or t.name,
                    "input_schema": t.input_schema or {"type": "object", "properties": {}}, "fn": fn})
    return out
