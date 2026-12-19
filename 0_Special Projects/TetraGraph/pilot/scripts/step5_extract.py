"""Step 5: extract the numbers, observations and claims the authors wrote in the results section. Usage: model url out_dir [prompt A|B]"""
import sys,json,re,os,urllib.request,concurrent.futures as cf
model,url,outd=sys.argv[1:4]; PV=sys.argv[4] if len(sys.argv)>4 else 'A'; R='/work/pilot/'; os.makedirs(outd,exist_ok=True)
TEN=json.load(open(R+'data/step3_papers.json'))
if len(sys.argv)>5: TEN=[TEN[int(i)] for i in sys.argv[5].split(',')]
PA='''Below is part of the results section of a materials science paper. Known sample names: %s
Extract every statement the authors make about microstructure or properties. Classify each:
- "number": a measured value (e.g. "mean diameter 143 nm", "porosity 12.3%%", "strength 45 MPa")
- "observation": a description of what is seen (e.g. "pores become smaller and more uniform")
- "claim": an explanation or cause-effect statement (e.g. "because the liquid phase fills the pores")
Return JSON only: {"items": [{"type": "number|observation|claim", "sample": "<one known sample name, or null if the sentence does not say which sample>", "property": "<short, e.g. fiber diameter, porosity, compressive strength>", "value": <number or null>, "unit": "<unit or null>", "direction": "<increase|decrease|none, for trends>", "figure": "<figure number mentioned, or null>", "quote": "<the exact sentence or clause copied from the text>"}]}
Copy quotes exactly. Do not add statements that are not in the text.

TEXT:
%s'''
PB=PA.replace('Extract every statement','Extract only statements that concern what SEM / microscope images show (morphology, pores, grains, fibers, cracks, sizes measured from images) and property values of named samples. Extract every such statement')
P=PA if PV=='A' else PB
def chat(t):
    body=dict(model=model,temperature=0,max_tokens=3500,messages=[dict(role='user',content=t)])
    return json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=1200))['choices'][0]['message']['content']
def parse(t):
    m=re.search(r'\{.*\}',t,re.S)
    try: return json.loads(m.group(0)).get('items',[])
    except Exception:
        return [json.loads(x) for x in re.findall(r'\{[^{}]*"quote"[^{}]*\}',t) if _ok(x)]
def _ok(x):
    try: json.loads(x); return True
    except Exception: return False
def one(paper):
    out=outd+'/'+paper+'.json'
    if os.path.exists(out): return paper,-1
    c=json.load(open(R+f'data/step3/{paper}/context.json')); full=open(R+f'data/step3/{paper}/fulltext.txt').read()
    g=json.load(open(R+f'eval/gold_step3/{paper}.json')); names=[s['name'] for s in g['samples']][:40]
    st=full.find(c['methods'])+len(c['methods']) if c['methods'] else 0
    en=max(full.rfind('\nReferences'),full.rfind('\nREFERENCES')); en=en if en>st else len(full)
    res=full[st:en]; chunks=[res[i:i+4500] for i in range(0,len(res),4200)]; items=[]
    for k,ch in enumerate(chunks):
        try:
            for it in parse(chat(P%(json.dumps(names,ensure_ascii=False),ch))):
                if isinstance(it,dict): it['chunk']=k; items.append(it)
        except Exception as e: print('ERR',paper,k,str(e)[:80],flush=True)
    json.dump(dict(paper=paper,n_chunks=len(chunks),items=items),open(out,'w'),ensure_ascii=False,indent=0); return paper,len(items)
with cf.ThreadPoolExecutor(5) as ex:
    for p,n in ex.map(one,TEN): print(model,PV,p,n,flush=True)
