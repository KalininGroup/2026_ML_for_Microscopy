"""Ask the VLM for SEM panel boxes, panel labels and scale text in one call. Usage: model url ids.json out.json"""
import sys,json,csv,base64,io,re,urllib.request,concurrent.futures as cf
from PIL import Image
model,url,idsf,outf=sys.argv[1:5]
R='/work/pilot/'; items={r['item_id']:r for r in csv.DictReader(open(R+'data/items.csv'))}
ids=json.load(open(idsf))
PROMPT='''This is a figure from a materials science paper. Find every separate electron microscope (SEM/TEM) image panel in it.
Do NOT include graphs, spectra, colored element maps, photographs, or drawings.
For each panel give: its bounding box, the panel label printed on or next to it (like "a", "(b)", "A1"; null if none), and the scale bar text printed inside it (like "10 µm", "500 nm"; null if you cannot read one).
Answer with JSON only: [{"bbox_2d":[x1,y1,x2,y2],"label":"a","scale_text":"10 µm"}, ...]'''
def prep(path,long=1568):
    im=Image.open(path).convert('RGB'); W,H=im.size; s=min(1.0,long/max(W,H),(980000/(W*H))**0.5)  # above the vLLM default limit (~1M pixels) the server rescales and coordinates shift
    w=max(28,round(W*s/28)*28); h=max(28,round(H*s/28)*28)
    buf=io.BytesIO(); im.resize((w,h),Image.LANCZOS).save(buf,'PNG'); return base64.b64encode(buf.getvalue()).decode(),W/w,H/h
def ask(iid):
    it=items[iid]; b64,sx,sy=prep(f"/work/figure/{it['paper']}/{it['file']}")
    body=dict(model=model,temperature=0,max_tokens=2500,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+b64)),dict(type='text',text=PROMPT)])])
    try:
        r=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600))
        t=r['choices'][0]['message']['content']; m=re.search(r'\[.*\]',t,re.S); arr=json.loads(m.group(0)) if m else []
        out=[]
        for a in arr:
            bb=a.get('bbox_2d')
            if not bb or len(bb)!=4: continue
            out.append(dict(box=[int(bb[0]*sx),int(bb[1]*sy),int(bb[2]*sx),int(bb[3]*sy)],label=a.get('label'),scale_text=a.get('scale_text')))
        return iid,out,None
    except Exception as e: return iid,[],str(e)[:200]
res={}
with cf.ThreadPoolExecutor(6) as ex:
    for iid,o,err in ex.map(ask,ids):
        res[iid]=o
        if err: print('ERR',iid,err,flush=True)
json.dump(res,open(outf,'w'),ensure_ascii=False)
print(model,'figs',len(res),'panels',sum(len(v) for v in res.values()))
