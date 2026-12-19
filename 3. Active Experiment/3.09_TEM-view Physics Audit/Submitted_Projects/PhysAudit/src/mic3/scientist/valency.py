"""One bounded read-only MCP tool. The token stays out of prompts and recordings."""
import asyncio

from .api import key


async def retrieve(query):
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    token = key("VALENCY_TOKEN")
    async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + token}, timeout=35) as client:
        async with streamable_http_client("https://mcp.valency.io/", http_client=client) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                args = dict(query=query, limit=3, include_abstract=True, max_authors=3)
                result = await session.call_tool("semantic_search_papers", args)
                if result.is_error or not result.structured_content:
                    raise RuntimeError("Valency semantic search failed")
                data = result.structured_content
                papers = []
                for p in data["papers"]:
                    abstract = p.get("abstract") or ""
                    papers.append(dict(id=p["id"], title=p["title"], doi=p.get("doi"),
                                       passage=abstract[:850], truncated=len(abstract) > 850))
                return dict(tool="semantic_search_papers", arguments=args, papers=papers,
                            confidence=data.get("confidence"), warnings=data.get("warnings", []))


def live(query):
    return asyncio.run(asyncio.wait_for(retrieve(query), timeout=65))
