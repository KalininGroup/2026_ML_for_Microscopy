"""Three text-reading candidates per panel crop (RapidOCR, Tesseract, EasyOCR). Usage: engine out.json"""
import sys,csv,json,cv2,numpy as np
eng,outf=sys.argv[1:3]; R='/work/pilot/'
rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['x0']!='']
if len(sys.argv)>3:
    keep=set(json.load(open(sys.argv[3]))[:36]); rows=[r for r in rows if r['panel_id'] in keep]
def prep(p):
    im=cv2.imread(p); h,w=im.shape[:2]; s=1.0
    if max(h,w)<900: s=900/max(h,w); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
    return im,s
out={}
if eng=='rapid':
    from rapidocr_onnxruntime import RapidOCR
    o=RapidOCR()
    for r in rows:
        im,s=prep(R+f"data/panels/{r['panel_id'].replace(chr(47),'__')}.png"); res,_=o(im)
        out[r['panel_id']]=[dict(text=t,box=[min(p[0] for p in b)/s,min(p[1] for p in b)/s,max(p[0] for p in b)/s,max(p[1] for p in b)/s],conf=float(c)) for b,t,c in (res or [])]
elif eng=='tess':
    import pytesseract
    for r in rows:
        im,s=prep(R+f"data/panels/{r['panel_id'].replace(chr(47),'__')}.png"); d=pytesseract.image_to_data(im,config='--psm 11',output_type=pytesseract.Output.DICT)
        out[r['panel_id']]=[dict(text=t,box=[d['left'][i]/s,d['top'][i]/s,(d['left'][i]+d['width'][i])/s,(d['top'][i]+d['height'][i])/s],conf=float(d['conf'][i])/100) for i,t in enumerate(d['text']) if t.strip()]
elif eng=='easy':
    import easyocr
    o=easyocr.Reader(['en'],gpu=False)
    for r in rows:
        im,s=prep(R+f"data/panels/{r['panel_id'].replace(chr(47),'__')}.png"); res=o.readtext(im)
        out[r['panel_id']]=[dict(text=t,box=[min(p[0] for p in b)/s,min(p[1] for p in b)/s,max(p[0] for p in b)/s,max(p[1] for p in b)/s],conf=float(c)) for b,t,c in res]
json.dump(out,open(outf,'w'),ensure_ascii=False); print(eng,len(out),'panels, with any text',sum(1 for v in out.values() if v))
