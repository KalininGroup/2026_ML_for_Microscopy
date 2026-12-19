"""Ask the VLM for scale text and scale-bar position, one panel crop at a time. Usage: model url out.json"""
import sys,json,csv,base64,io,re,urllib.request,concurrent.futures as cf
from PIL import Image
model,url,outf=sys.argv[1:4]; PV=sys.argv[4] if len(sys.argv)>4 else 'A'; SUB=sys.argv[5] if len(sys.argv)>5 else None; R='/work/pilot/'
rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['x0']!='']
PROMPT='''This is one electron microscope image. Read its scale bar.
Give the scale bar label exactly as printed (number and unit, e.g. "10 µm", "500 nm"), and the bounding box of the scale bar line itself (not the text).
If the image has an instrument info strip, also give the field width if printed (e.g. "HFW 41.4 µm", "View field: 278 µm").
Answer with JSON only: {"scale_text": "10 µm" or null, "bar_bbox": [x1,y1,x2,y2] or null, "field_width": "278 µm" or null}'''
PROMPT_B='''This is one electron microscope image cropped from a paper figure.
Step 1: Is a scale bar (a short straight line with a length label) visible in this image? Many cropped images have none.
Step 2: Only if you can actually see the label characters, copy them exactly. Never guess a typical value.
Answer with JSON only: {"has_scale_bar": true or false, "scale_text": string or null, "bar_bbox": [x1,y1,x2,y2] or null, "field_width": string or null}'''
if PV=='B': PROMPT=PROMPT_B
if SUB: 
    keep=set(json.load(open(SUB))[:36]); rows=[r for r in rows if r['panel_id'] in keep]
def prep(path):
    im=Image.open(path).convert('RGB'); W,H=im.size; s=min(1120/max(W,H),(980000/(W*H))**0.5); s=max(s,min(1.0,s)) if max(W,H)>=560 else 560/max(W,H)
    w=max(28,round(W*s/28)*28); h=max(28,round(H*s/28)*28)
    buf=io.BytesIO(); im.resize((w,h),Image.LANCZOS).save(buf,'PNG'); return base64.b64encode(buf.getvalue()).decode(),W/w,H/h
def ask(r):
    b64,sx,sy=prep(R+f"data/panels/{r['panel_id'].replace(chr(47),'__')}.png")
    body=dict(model=model,temperature=0,max_tokens=200,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+b64)),dict(type='text',text=PROMPT)])])
    try:
        t=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600))['choices'][0]['message']['content']
        a=json.loads(re.search(r'\{.*\}',t,re.S).group(0)); bb=a.get('bar_bbox')
        if bb and len(bb)==4: a['bar_bbox']=[bb[0]*sx,bb[1]*sy,bb[2]*sx,bb[3]*sy]
        return r['panel_id'],a
    except Exception as e: return r['panel_id'],dict(error=str(e)[:150])
with cf.ThreadPoolExecutor(8) as ex: res=dict(ex.map(ask,rows))
json.dump(res,open(outf,'w'),ensure_ascii=False); print(model,len(res),'scale_text',sum(1 for v in res.values() if v.get('scale_text')),'errors',sum(1 for v in res.values() if 'error' in v))
