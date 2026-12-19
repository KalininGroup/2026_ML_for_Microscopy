"""Rerun for slide 10 of the talk: redo the text extraction (step 5) of one polymer paper with Qwen-32B, then ask the same questions with the same retrieval and prompt.
Usage (host): python3 scripts/slide9_rerun.py"""
import json,re,os,urllib.request,importlib.util,sys
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; P='10.3390_polym16141984'
URL='http://localhost:8432/v1/chat/completions'; MODEL='qwen25vl32b'
src=open(R+'scripts/step5_extract.py').read(); PA=re.search(r"PA='''(.*?)'''",src,re.S).group(1)
def chat(t,mt=3500):
    body=dict(model=MODEL,temperature=0,max_tokens=mt,messages=[dict(role='user',content=t)])
    return json.load(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=1200))['choices'][0]['message']['content']
def parse(t):
    m=re.search(r'\{.*\}',t,re.S)
    try: return json.loads(m.group(0)).get('items',[])
    except Exception:
        out=[]
        for x in re.findall(r'\{[^{}]*"quote"[^{}]*\}',t):
            try: out.append(json.loads(x))
            except Exception: pass
        return out
out5=R+'data/step5/qwen32b_A_polym16141984.json'
if not os.path.exists(out5):
    c=json.load(open(R+f'data/step3/{P}/context.json')); full=open(R+f'data/step3/{P}/fulltext.txt').read()
    g=json.load(open(R+f'eval/gold_step3/{P}.json')); names=[s['name'] for s in g['samples']][:40]
    st=full.find(c['methods'])+len(c['methods']) if c['methods'] else 0
    en=max(full.rfind('\nReferences'),full.rfind('\nREFERENCES')); en=en if en>st else len(full)
    res=full[st:en]; chunks=[res[i:i+4500] for i in range(0,len(res),4200)]; items=[]
    for k,ch in enumerate(chunks):
        its=parse(chat(PA%(json.dumps(names,ensure_ascii=False),ch)))
        for it in its:
            if isinstance(it,dict): it['chunk']=k; items.append(it)
        print('chunk',k,len(its),flush=True)
    json.dump(dict(paper=P,n_chunks=len(chunks),items=items),open(out5,'w'),ensure_ascii=False,indent=0)
items=json.load(open(out5))['items']
ws=lambda s:re.sub(r'\s+',' ',str(s)).strip().lower(); full=ws(open(R+f'data/step3/{P}/fulltext.txt').read())
old=json.load(open(R+'data/step7/facts.json'))['full'][P]; g=json.load(open(R+f'eval/gold_step3/{P}.json')); names={s['name'] for s in g['samples']}
new=[f for f in old if not re.match(r'A\d+$',f['id'])]; k=0
for it in items:
    q=ws(it.get('quote',''))
    if len(q)>15 and q[:120] in full and it.get('type') in('number','observation','claim'):
        raw=str(it.get('sample') or ''); linked=[n for n in names if n in raw]   # also link sample names written as a range ("A to B")
        smp=raw if linked else None
        new.append(dict(id=f'A{k}',type=it['type'],samples=linked,text=f'Author {it["type"]}'+(f' about sample "{smp}"' if smp else '')+f': "{str(it["quote"])[:400]}"')); k+=1
import collections
print('extracted',len(items),collections.Counter(i.get('type') for i in items),'quote check passed',k,'fact sentences',len(old),'->',len(new))
print('reason sentence included:',[f['id'] for f in new if 'expansion of the' in f['text']])
a=open(R+'scripts/step7_answer.py').read()
PROMPT=re.search(r"PROMPT='''(.*?)'''",a,re.S).group(1)
tok=lambda s:set(re.findall(r'[a-z0-9µ°%]+',s.lower()))-{'the','of','in','and','a','as','is','to','what','how','why','does','do','sem','sample','samples','figure','image'}
def retrieve(q,facts,k=45):
    qt=tok(q); nm=re.findall(r'"([^"]+)"',q); sc=[]
    for f in facts:
        s=len(qt&tok(f['text']))+(6 if any(n in f['text'] for n in nm) else 0)+(3 if f['id'][0] in 'TR' and any(n in f['text'] for n in nm) else 0)
        sc.append((s,f))
    return [f for s,f in sorted(sc,key=lambda x:-x[0])[:k] if s>0]
prev=json.load(open(R+'data/step7/slide9_flowrate_3arms.json')); Q=prev['question']
fs=retrieve(Q,new)
# follow links: also add author claims linked to the samples in the top-10 retrieved facts
top=' '.join(f['text'] for f in fs[:10]); hit={n for n in names if n in top}
extra=[f for f in new if f.get('type')=='claim' and set(f.get('samples',[]))&hit and f not in fs]
fs=extra+fs[:45-len(extra)]; print('claims added via links',[f['id'] for f in extra])
print('retrieved facts',len(fs),'reason sentence retrieved:',[f['id'] for f in fs if 'expansion of the' in f['text']])
x=chat(PROMPT%('\n'.join(f'[{f["id"]}] {f["text"]}' for f in fs)[:24000],Q),500); print(x)
try: cited=[str(c).strip('[]') for c in json.loads(re.search(r'\{.*\}',x,re.S).group(0)).get('cited',[])]
except Exception: cited=[]
prev.update(full_v3=x,full_v3_n=len(fs),full_v3_facts_total=len(new),full_v3_cited=[f['text'] for f in fs if f['id'] in cited],full_v3_note='Two changes: (1) step 5 re-extracted with Qwen-32B prompt A, (2) author claims linked to the retrieved samples are added. Answer prompt unchanged.')
json.dump(prev,open(R+'data/step7/slide9_flowrate_3arms.json','w'),ensure_ascii=False,indent=1)
