import json, re, os, glob, urllib.request, xml.etree.ElementTree as ET, html
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
OUT=os.path.join(ROOT,'figure')
S3='https://pmc-oa-opendata.s3.amazonaws.com/'
exec(open('pmc_figs.py').read().split("stems=")[0].split("def get")[0]) if False else None
def get(url): return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=120).read()
def clean(s,n=120):
    s=re.sub(r'\s+',' ',s).strip(); s=re.sub(r'[^\w\-(). ,]+','',s).strip(' .').replace(' ','_'); return s[:n].rstrip('_.,(')
def text(e): return re.sub(r'\s+',' ',''.join(e.itertext())).strip() if e is not None else ''
tot=0; noimg=0
for mf in sorted(glob.glob('meta_*.json')):
    s=os.path.basename(mf)[5:-5]; m=json.load(open(mf)); p=m['pmcid']
    x=get(S3+'?list-type=2&prefix='+p+'.').decode()
    ver=max(int(k.split('/')[0].split('.')[1]) for k in re.findall(r'<Key>([^<]+)</Key>',x))
    root=ET.fromstring(get(S3+f'{p}.{ver}/{p}.{ver}.xml'))
    n=0; seen=set()
    for t in root.iter('table-wrap'):
        label=text(t.find('label')); cap=text(t.find('caption'))
        mm=re.search(r'([A-Z]?\d+[A-Za-z]?)\s*\.?\s*$',label)
        if not mm: continue
        key='tab'+mm.group(1)
        if key in seen: continue
        tables=list(t.iter('table'))
        if not tables: noimg+=1; print('  no <table> in',s,key); continue
        seen.add(key)
        body=''.join(ET.tostring(tb,encoding='unicode',method='html') for tb in tables)
        foot=''.join('<p>'+html.escape(text(f))+'</p>' for f in t.iter('table-wrap-foot'))
        doc=f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(label)}</title><style>table{{border-collapse:collapse}}td,th{{border:1px solid #888;padding:3px 6px}}</style></head><body><p><b>{html.escape(label)}</b> {html.escape(cap)}</p>{body}{foot}</body></html>'
        open(os.path.join(OUT,s,f'{key}_{clean(cap)}.html'),'w').write(doc); n+=1
    tot+=n
print('tables',tot,'unrendered',noimg)
