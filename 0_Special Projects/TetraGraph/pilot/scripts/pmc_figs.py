import json, re, os, sys, urllib.request, xml.etree.ElementTree as ET, glob
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
PAPER=os.path.join(ROOT,'paper')
OUT=os.path.join(ROOT,'figure')
S3='https://pmc-oa-opendata.s3.amazonaws.com/'
XL='{http://www.w3.org/1999/xlink}href'
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=120).read()
def clean(s,n=120):
    s=re.sub(r'\s+',' ',s).strip()
    s=re.sub(r'[^\w\-(). ,]+','',s,flags=re.UNICODE).strip(' .')
    s=s.replace(' ','_')
    return s[:n].rstrip('_.,(')
def text(e):
    return re.sub(r'\s+',' ',''.join(e.itertext())).strip() if e is not None else ''
def label_key(label,default):
    m=re.match(r'\s*(Fig(?:ure)?|Table|Scheme|Chart|Plate|Image)\.?\s*([A-Z]?\d+[A-Za-z]?)',label or '',re.I)
    if not m:
        m2=re.match(r'\s*(\d+[A-Za-z]?)\s*$',label or '')
        return default+m2.group(1) if m2 else None
    k=m.group(1).lower()
    k={'figure':'fig','fig':'fig','table':'tab'}.get(k,k)
    return k+m.group(2)
stems=[os.path.basename(f)[:-4] for f in glob.glob(PAPER+'/10.*.pdf') if not os.path.basename(f).startswith('10.1016')]
dois={s:s.replace('_','/',1) for s in stems}
pmc={}
ids=list(dois.values())
for i in range(0,len(ids),20):
    r=json.loads(get('https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?format=json&tool=cli&ids='+','.join(ids[i:i+20])))
    for rec in r['records']: pmc[rec['requested-id']]=rec.get('pmcid')
summary={}
for s in sorted(stems):
    d=dois[s]; p=pmc.get(d)
    if not p: print('NOPMC',d); continue
    x=get(S3+'?list-type=2&prefix='+p+'.').decode()
    keys=re.findall(r'<Key>([^<]+)</Key>',x)
    ver=max(int(k.split('/')[0].split('.')[1]) for k in keys)
    pre=f'{p}.{ver}/'
    keys=[k for k in keys if k.startswith(pre)]
    bystem={os.path.splitext(os.path.basename(k))[0]:k for k in keys if not k.endswith(('.xml','.json','.txt','.pdf'))}
    root=ET.fromstring(get(S3+pre+f'{p}.{ver}.xml'))
    od=os.path.join(OUT,s); os.makedirs(od,exist_ok=True)
    rows=[]; nimg=0; tabs=[]
    body_figs=[f for f in root.iter('fig')]
    seen=set()
    for f in body_figs:
        label=text(f.find('label')); cap=text(f.find('caption'))
        key=label_key(label,'scheme' if (f.get('fig-type') or '').lower()=='scheme' else 'fig')
        gs=[g.get(XL) for g in f.iter('graphic') if g.get(XL)]
        if not key:
            rows.append(('SKIPPED(no label)',label,cap,','.join(gs))); continue
        if key in seen: key=key+'_dup'
        seen.add(key)
        for j,g in enumerate(gs):
            st=os.path.splitext(os.path.basename(g))[0]
            k=bystem.get(st) or bystem.get(os.path.basename(g))
            if not k: rows.append((key,'MISSING IMAGE '+g,cap,'')); continue
            ext=os.path.splitext(k)[1].lower()
            part='' if len(gs)==1 else f'-{j+1}'
            fn=f'{key}{part}_{clean(cap)}{ext}'
            fp=os.path.join(od,fn)
            if not os.path.exists(fp):
                open(fp,'wb').write(get(S3+urllib.parse.quote(k)))
            nimg+=1; rows.append((key+part,fn,cap,k))
    for t in root.iter('table-wrap'):
        label=text(t.find('label')); cap=text(t.find('caption')); key=label_key(label,'tab')
        gs=[g.get(XL) for g in t.iter('graphic') if g.get(XL)]
        tabs.append({'key':key,'label':label,'caption':cap,'graphics':gs})
    json.dump({'doi':d,'pmcid':p,'figs':rows,'tables':tabs},open(f'meta_{s}.json','w'),ensure_ascii=False,indent=1)
    summary[s]=(nimg,len([r for r in rows if r[0].startswith('SKIPPED')]),len(tabs))
    print(s,p,'figs',nimg,'skipped',summary[s][1],'tables',len(tabs),flush=True)
json.dump(summary,open('pmc_summary.json','w'))
