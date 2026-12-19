"""Budgeted Anthropic backend. No arbitrary model-generated code is executed."""
from pathlib import Path
import json,sys,urllib.request as http,urllib.error,sqlite3,uuid
ROOT=Path(__file__).resolve().parent
MODEL='claude-sonnet-5'
# Integer microdollars. Bound each small text-only request before transmission.
RESERVE=100_000
PILOT=2_000_000
TOTAL=30_000_000
class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self,*args): return None

def reserve(db,cap):
    db.execute('CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, model TEXT, status TEXT, cost INTEGER, inputs INTEGER, outputs INTEGER)')
    with db:
        db.execute('BEGIN IMMEDIATE')
        used=db.execute('SELECT coalesce(sum(cost),0) FROM calls').fetchone()[0]
        if used+RESERVE>min(cap,TOTAL): raise SystemExit('Project API budget reached')
        uid=uuid.uuid4().hex
        db.execute("INSERT INTO calls(id,model,status,cost) VALUES (?,?,'reserved',?)",(uid,MODEL,RESERVE))
    return uid

def complete(prompt,limit=1200):
    keys=[s.partition('=')[2].strip().strip(chr(34)+chr(39)) for s in (ROOT/'.env').read_text().splitlines() if s.startswith('ANTHROPIC_API_KEY=')]
    if len(keys)!=1 or not keys[0].startswith('sk-ant-'):raise SystemExit('Invalid API configuration')
    if len(prompt.encode())>12000 or not 1<=limit<=3500: raise SystemExit('Request exceeds pilot limits')
    body=json.dumps(dict(model=MODEL,output_config=dict(effort='low'),max_tokens=limit,messages=[dict(role='user',content=prompt)])).encode()
    db=sqlite3.connect(ROOT/'.claude-budget.sqlite3',timeout=10)
    uid=reserve(db,TOTAL)
    request=http.Request('https://api.anthropic.com/v1/messages',data=body,headers={'x-api-key':keys[0],'anthropic-version':'2023-06-01','Content-Type':'application/json'})
    try:
        with http.build_opener(NoRedirect).open(request,timeout=90) as r: result=json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (400,401,403,404,413,429):
            with db: db.execute("UPDATE calls SET status='rejected',cost=0 WHERE id=?",(uid,))
        raise SystemExit('Anthropic HTTP '+str(e.code))
    except Exception:
        raise SystemExit('Unconfirmed request. Budget reservation retained.')
    u=result['usage']; i,o=u['input_tokens'],u['output_tokens']
    cost=i*2+o*10
    with db: db.execute("UPDATE calls SET status='billed',cost=?,inputs=?,outputs=? WHERE id=?",(cost,i,o,uid))
    answer=''.join(c['text'] for c in result['content'] if c['type']=='text').strip()
    return dict(answer=answer,usage=dict(prompt_tokens=i,completion_tokens=o,total_tokens=i+o),estimated_usd=cost/1e6,model_id=result['model'],sent_prompt=prompt,ledger_id=uid,stop_reason=result.get('stop_reason'))

def main(req):
    opts=req['options']
    prompt=req['prompt'].split('<|im_start|>user\n')[-1].split('<|im_end|>')[0]
    prompt+='\nReturn just the 1-based index of your choice as one decimal digit. Do not include code.'
    if len(prompt.encode())>8000 or not 1<=len(opts)<=3:raise SystemExit('Pilot input limit exceeded')
    data=complete(prompt)
    answer=data.pop('answer')
    if answer not in [str(n+1) for n in range(len(opts))]:raise SystemExit('Invalid model choice, no code executed')
    print(json.dumps(dict(code=opts[int(answer)-1],**data)))
if __name__=='__main__':
    try:main(json.load(sys.stdin))
    except Exception as e:raise SystemExit('Backend failed: '+type(e).__name__)
