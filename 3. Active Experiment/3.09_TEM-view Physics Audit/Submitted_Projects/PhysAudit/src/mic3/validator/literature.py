"""Valency detail lookup for IDs already returned to this session."""
import asyncio

from mic3.scientist.api import key


async def get(paper_id):
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with httpx2.AsyncClient(headers={"Authorization":"Bearer "+key("VALENCY_TOKEN")},timeout=35) as client:
        async with streamable_http_client("https://mcp.valency.io/",http_client=client) as (r,w):
            async with ClientSession(r,w) as session:
                await session.initialize()
                args=dict(paper_id=paper_id,include_abstract=True)
                reply=await session.call_tool("get_paper_by_id",args)
                data=reply.structured_content or {}
                paper=data.get("paper",data)
                if reply.is_error or not paper.get("abstract"):
                    return {"error":"No abstract available"}
                return dict(tool="get_paper_by_id",arguments=args,papers=[
                    dict(id=paper_id,title=paper["title"],passage=paper["abstract"][:4000],doi=paper.get("doi"))])


def detail(paper_id):
    return asyncio.run(asyncio.wait_for(get(paper_id),timeout=60))
