"""Verify the stored Valency calls, or refresh the calibration query through MCP.

Optional live mode uses the Python MCP SDK and the user's own VALENCY_TOKEN.
No image, measurement, credential, or project file is put in the search query.
"""
import json,csv,sys,os,asyncio
from pathlib import Path
folder=Path(__file__).resolve().parent/'analysis/literature'
query=json.loads((folder/'Calibration.json').read_text(encoding='utf-8-sig'))
def audit():
    calls=json.loads((folder/'All-searches.json').read_text(encoding='utf-8-sig'))
    assert [r['run']for r in calls]==['V4','V5','V6']
    assert calls[1]['results'][0]['doi']=='10.1111/j.1365-2818.2010.03383.x'
    assert query['results'][0]['doi']=='10.1038/s41467-024-45042-3'
    with (folder/'recheck.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    for label in ('gradient','scale'):
        a=[r for r in rows if r['policy']==label]
        assert len(a)==len(set(r['volume']for r in a))==40
        print(label,'expert setting ranks first',sum(int(r['rank'])==1 for r in a),'of',len(a))
    print('Calibration question',query['arguments']['query'])
    print('Top archived result',query['results'][0]['link'])
async def search():
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    token=os.environ.get('VALENCY_TOKEN')
    if not token:raise SystemExit('Set VALENCY_TOKEN only in your personal environment for live mode.')
    async with httpx.AsyncClient(headers={'Authorization':'Bearer '+token},follow_redirects=False,timeout=60)as http:
        async with streamable_http_client('https://mcp.valency.io/',http_client=http)as (read,write,_):
            async with ClientSession(read,write)as session:
                await session.initialize()
                answer=await session.call_tool('semantic_search_papers',arguments=query['arguments'])
                if answer.isError:raise SystemExit('Search failed. Archived evidence remains unchanged.')
                result=answer.structuredContent or json.loads(answer.content[0].text)
                for i,row in enumerate(result['papers'],1):
                    print(i,row['title'],row.get('doi')or row.get('url'))
if __name__=='__main__':
    audit()
    if sys.argv[1:]==['--live']:asyncio.run(search())

