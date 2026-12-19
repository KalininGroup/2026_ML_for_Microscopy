"""Step 3 candidates: build the sample table and panel->sample links with a local model.
Usage: model url variant out_dir     variant = cap (captions only) | full (methods section + tables + captions) | img (full + figures)"""
import sys,json,re,base64,io,os,urllib.request
from PIL import Image
model,url,variant,outd=sys.argv[1:5]; R='/work/pilot/'; os.makedirs(outd,exist_ok=True)
TEN=json.load(open(R+'data/step3_papers.json'))
def chat(content,max_tokens=3000):
    body=dict(model=model,temperature=0,max_tokens=max_tokens,messages=[dict(role='user',content=content)])
    r=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=900))
    return r['choices'][0]['message']['content']
def js(t):
    m=re.search(r'\{.*\}',t,re.S)
    try: return json.loads(m.group(0))
    except Exception:
        try: return json.loads(re.sub(r',\s*([}\]])',r'\1',m.group(0)))
        except Exception: return None
def img64(path):
    im=Image.open(path).convert('RGB'); W,H=im.size; s=min(1.0,1344/max(W,H),(980000/(W*H))**0.5)
    im=im.resize((max(28,round(W*s/28)*28),max(28,round(H*s/28)*28))); b=io.BytesIO(); im.save(b,'PNG'); return base64.b64encode(b.getvalue()).decode()
P1='''You read the methods section and tables of a materials science paper. List the designed samples (specimens / mixes / groups) of the study.
Return JSON only:
{"variables": ["design variable names"],
 "samples": [{"name": "sample ID exactly as written in the paper", "variables": {"variable": "value with unit"}}],
 "series": [{"variable": "the single variable that changes", "fixed": "what stays constant", "samples": ["sample names in increasing order of the variable"]}]}
Use only what the text states. Do not invent sample names.

METHODS:
%s

TABLES:
%s'''
P2='''A figure from a materials science paper contains several SEM image panels. Decide which sample each panel shows.
Known samples of the study: %s
Figure caption: %s
%s
Panels in reading order (top to bottom, left to right): %s
Return JSON only: {"panels": {"<panel_id>": {"sample": "<one of the known sample names, or RAW:<material> if it shows a raw material, or null if it cannot be determined>", "extra": {"condition such as age or magnification": "value"}}}}
Give an entry for every panel_id. Never guess: use null when the caption%s does not tell.'''
for paper in TEN:
    out=outd+'/'+paper+'.json'
    if os.path.exists(out): continue
    c=json.load(open(R+f'data/step3/{paper}/context.json')); res=dict(paper=paper,variables=[],samples=[],series=[],panels={})
    if variant!='cap':
        tabs='\n\n'.join(f"Table {t['number']}: {t['caption']}\n{t['text'][:1500]}" for t in c['tables'])[:9000]
        a=js(chat(P1%(c['methods'][:12000],tabs or '(table text not available; use the methods text)')))
        if a: res.update({k:a.get(k,[]) for k in ('variables','samples','series')})
    names=[s.get('name') for s in res['samples'] if isinstance(s,dict)]
    for f in c['sem_figures']:
        pl=[dict(panel_id=p['panel_id'],label=p['label']) for p in f['panels']]
        note='The figure image is attached; sample names are often printed on the panels.' if variant=='img' else ''
        txt=P2%(json.dumps(names,ensure_ascii=False) if names else '(not available)',f['caption'][:2500],note,json.dumps(pl,ensure_ascii=False),' or image' if variant=='img' else '')
        content=[dict(type='text',text=txt)]
        if variant=='img': content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+img64(f['file'])))]+content
        try: a=js(chat(content,4000))
        except Exception as e: a=None; print('ERR',paper,f['number'],str(e)[:120])
        got=(a or {}).get('panels',{}) if isinstance(a,dict) else {}
        for p in f['panels']:
            v=got.get(p['panel_id']); res['panels'][p['panel_id']]=v if isinstance(v,dict) else dict(sample=None,extra={})
    json.dump(res,open(out,'w'),ensure_ascii=False,indent=1); print(model,variant,paper,'samples',len(res['samples']),'series',len(res['series']),'assigned',sum(1 for v in res['panels'].values() if v.get('sample')),'/',len(res['panels']),flush=True)
