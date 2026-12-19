"""Step 7-2: for each question, select fact sentences from the KG, give them to the model and have it answer with cited fact numbers. Usage: model url kind(full|cap) out.json"""
import sys,json,re,urllib.request,concurrent.futures as cf
model,url,kind,outf=sys.argv[1:5]; R='/work/pilot/'
Q=json.load(open(R+'data/step7/questions.json')); F=json.load(open(R+'data/step7/facts.json'))[kind]
tok=lambda s:set(re.findall(r'[a-z0-9µ°%]+',s.lower()))-{'the','of','in','and','a','as','is','to','what','how','why','does','do','sem','sample','samples','figure','image'}
def retrieve(q,facts,k=45):
    qt=tok(q); names=re.findall(r'"([^"]+)"',q); sc=[]
    for f in facts:
        s=len(qt&tok(f['text']))+ (6 if any(n in f['text'] for n in names) else 0)+(3 if f['id'][0] in 'TR' and any(n in f['text'] for n in names) else 0)
        sc.append((s,f))
    return [f for s,f in sorted(sc,key=lambda x:-x[0])[:k] if s>0]
PROMPT='''Answer the question using ONLY the numbered facts below. They come from one materials science paper.
- Cite the fact ids you used, like [S3] or [A12].
- If the facts do not contain the answer, reply with answer "NO_EVIDENCE" and an empty cited list. Do not use outside knowledge.
Return JSON only: {"answer": "<2-4 sentences, or NO_EVIDENCE>", "cited": ["<fact id>", ...]}

FACTS:
%s

QUESTION: %s'''
def ask(q):
    fs=retrieve(q['q'],F.get(q['paper'],[])); txt='\n'.join(f'[{f["id"]}] {f["text"]}' for f in fs)[:24000]
    try:
        x=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(dict(model=model,temperature=0,max_tokens=500,messages=[dict(role='user',content=PROMPT%(txt,q['q']))])).encode(),{'Content-Type':'application/json'}),timeout=1200))['choices'][0]['message']['content']
        a=json.loads(re.search(r'\{.*\}',x,re.S).group(0))
    except Exception as e: a=dict(answer='ERROR '+str(e)[:60],cited=[])
    ids={f['id'] for f in fs}; cited=[str(c).strip('[]') for c in (a.get('cited') or [])]; valid=[c for c in cited if c in ids]
    return dict(qid=q['qid'],type=q['type'],paper=q['paper'],answer=a.get('answer'),cited=cited,valid_cited=valid,n_facts=len(fs))
with cf.ThreadPoolExecutor(6) as ex: res=list(ex.map(ask,Q))
json.dump(res,open(outf,'w'),ensure_ascii=False,indent=1)
import collections
def ev(r): return bool(r['valid_cited']) and 'NO_EVIDENCE' not in str(r['answer']) and not str(r['answer']).startswith('ERROR')
print(model,kind,'answers with evidence',sum(ev(r) for r in res),'/',len(res),{t:f"{sum(ev(r) for r in res if r['type']==t)}/{sum(1 for r in res if r['type']==t)}" for t in ('WHAT','HOW','WHY')},'errors',sum(str(r['answer']).startswith('ERROR') for r in res))
