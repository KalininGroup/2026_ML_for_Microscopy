"""Step 4-1: choose the measurement technique for each panel. Usage: model url out.json"""
import sys,json,csv,re,base64,io,urllib.request,concurrent.futures as cf
from PIL import Image
model,url,outf=sys.argv[1:4]; R='/work/pilot/'; TEN=set(json.load(open(R+'data/step3_papers.json')))
rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['paper'] in TEN and r['x0']!='']
cap={r['item_id']:r['caption'] for r in csv.DictReader(open(R+'data/items.csv'))}
PROMPT='''This is one SEM image panel from a materials science paper. Figure caption: "%s"
Choose the ONE image measurement that fits what this image shows:
- "pore": dark holes / voids / foam cells on a solid surface -> pore area fraction and pore size
- "particle": separate bright grains, crystals or particles -> particle or grain size
- "fiber": long thin fibers -> fiber diameter
- "crack": thin dark crack lines -> crack length per area
- "none": nothing can be measured reliably (too blurry, covered by labels, a map or drawing, or only qualitative texture)
Answer with JSON only: {"technique": "pore|particle|fiber|crack|none", "feature": "<what is measured, few words>", "reason": "<one short sentence>"}'''
def b64(p):
    im=Image.open(p).convert('RGB'); W,H=im.size; s=max(min(1.0,1120/max(W,H)),0) if max(W,H)>=448 else 448/max(W,H)
    im=im.resize((max(28,round(W*s/28)*28),max(28,round(H*s/28)*28))); b=io.BytesIO(); im.save(b,'PNG'); return base64.b64encode(b.getvalue()).decode()
def ask(r):
    body=dict(model=model,temperature=0,max_tokens=150,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+b64(R+f"data/panels/{r['panel_id'].replace(chr(47),'__')}.png"))),dict(type='text',text=PROMPT%cap[r['item_id']][:1200])])])
    try:
        t=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600))['choices'][0]['message']['content']
        return r['panel_id'],json.loads(re.search(r'\{.*\}',t,re.S).group(0))
    except Exception as e: return r['panel_id'],dict(technique='error',reason=str(e)[:100])
with cf.ThreadPoolExecutor(8) as ex: res=dict(ex.map(ask,rows))
json.dump(res,open(outf,'w'),ensure_ascii=False,indent=0)
import collections; print(model,len(res),collections.Counter(v.get('technique') for v in res.values()))
