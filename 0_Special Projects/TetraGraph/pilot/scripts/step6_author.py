"""Step 6-2: read the trend and values the authors state for each series from the text. Usage: model url out.json"""
import sys,json,csv,re,urllib.request,concurrent.futures as cf
model,url,outf=sys.argv[1:4]; R='/work/pilot/'
E=[e for e in csv.DictReader(open(R+'data/step6_our_trends.csv')) if e['trend']!='mixed units']
cap={r['item_id']:(r['number'],r['caption']) for r in csv.DictReader(open(R+'data/items.csv'))}
FEAT={'pore':'pore / cell / void amount or size (porosity, pore size, cell size)','particle':'particle / grain / crystal size','fiber':'fiber diameter','crack':'amount of cracks'}
PROMPT='''Sentences from a materials science paper about Figure %s, and the figure caption, are given below.
Samples in increasing order of "%s": %s
Question: according to the AUTHORS, as "%s" increases across these samples, what happens to the %s seen in the images?
Return JSON only: {"author_trend": "increase|decrease|non-monotonic|no change|not stated", "author_values": [{"sample": "<name>", "value": <number>, "unit": "<unit>"}], "quote": "<the sentence that supports the trend, copied exactly, or null>"}
Put in author_values only numbers the authors give for this feature for these samples (e.g. mean diameter). Use "not stated" if the text does not say.

CAPTION: %s

SENTENCES:
%s'''
def ctx(paper,num):
    full=re.sub(r'\s+',' ',open(R+f'data/step3/{paper}/fulltext.txt').read()); sents=re.split(r'(?<=[.!?])\s+(?=[A-Z(])',full); keep=[]
    pat=re.compile(r'(Fig\.?|Figure)\s*%s(?!\d)'%re.escape(str(num)))
    for i,s in enumerate(sents):
        if pat.search(s): keep+=[i,i+1,i+2]
    return ' '.join(sents[i] for i in sorted(set(keep)) if i<len(sents))[:7000]
def ask(e):
    num,c=cap[e['figure']]; names=e['samples']
    t=PROMPT%(num,e['variable'],names,e['variable'],FEAT[e['technique']],c[:2000],ctx(e['paper'],num))
    try:
        x=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(dict(model=model,temperature=0,max_tokens=600,messages=[dict(role='user',content=t)])).encode(),{'Content-Type':'application/json'}),timeout=900))['choices'][0]['message']['content']
        return json.loads(re.search(r'\{.*\}',x,re.S).group(0))
    except Exception as ex: return dict(author_trend='error',quote=str(ex)[:80])
with cf.ThreadPoolExecutor(6) as ex: res=list(ex.map(ask,E))
json.dump([dict(key=f"{e['paper']}|{e['figure']}|{e['series']}|{e['technique']}",**r) for e,r in zip(E,res)],open(outf,'w'),ensure_ascii=False,indent=1)
import collections; print(model,collections.Counter(r.get('author_trend') for r in res))
