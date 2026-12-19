"""Step 4-3: the VLM looks at each overlay and rates it good/partial/bad. Usage: model url out.json"""
import sys,json,csv,re,base64,io,urllib.request,concurrent.futures as cf
from PIL import Image
model,url,outf=sys.argv[1:4]; R='/work/pilot/'
M=[r for r in csv.DictReader(open(R+'data/measurements.csv')) if r.get('value_px') not in (None,'')]
WHAT={'pore':'pores / holes / voids (red filled regions)','particle':'individual particles or grains (green fill, red lines are the borders between particles)','fiber':'fibers (green fill, red lines are the fiber center lines)','crack':'cracks (red)'}
PROMPT='''Left: an SEM image. Right: the same image with an automatic segmentation drawn on it. The segmentation is supposed to mark %s.
Judge how well the marks match the real %s in the image.
- "good": most real ones are marked and few wrong areas are marked
- "partial": roughly half right; many missed or many wrong areas
- "bad": the marks do not correspond to the feature, or almost nothing is marked, or the image does not show this feature
Answer with JSON only: {"verdict": "good|partial|bad", "reason": "<short>"}'''
def ask(r):
    im=Image.open(R+f"data/step4_overlays/{r['panel_id'].replace(chr(47),'__')}.jpg").convert('RGB'); W,H=im.size; s=min(1.0,1568/max(W,H),(980000/(W*H))**.5)
    if max(W,H)<700: s=700/max(W,H)
    im=im.resize((max(28,round(W*s/28)*28),max(28,round(H*s/28)*28))); b=io.BytesIO(); im.save(b,'PNG')
    t=r['technique']; body=dict(model=model,temperature=0,max_tokens=120,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode())),dict(type='text',text=PROMPT%(WHAT[t],t+'s'))])])
    try:
        x=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600))['choices'][0]['message']['content']
        return r['panel_id'],json.loads(re.search(r'\{.*\}',x,re.S).group(0))
    except Exception as e: return r['panel_id'],dict(verdict='error',reason=str(e)[:80])
with cf.ThreadPoolExecutor(8) as ex: res=dict(ex.map(ask,M))
json.dump(res,open(outf,'w'),ensure_ascii=False,indent=0); import collections; print(model,collections.Counter(v.get('verdict') for v in res.values()))
