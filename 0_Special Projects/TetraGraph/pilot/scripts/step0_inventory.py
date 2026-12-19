"""Step 0: build the figure/table inventory. Input: figure/ folder, raw_meta. Output: data/items.csv, data/papers.csv"""
import os, re, json, csv, glob, pymupdf
from PIL import Image
ROOT='/work'; FIG=ROOT+'/figure'; PAPER=ROOT+'/paper'; RAW=ROOT+'/pilot/data/raw_meta'; OUT=ROOT+'/pilot/data'
# domain and SEM figure numbers from the paper sheet (00.paper.md)
sheet={}; lines=open(ROOT+'/00.paper.md').read().split('\n')
for i,l in enumerate(lines):
    m=re.match(r'^(10\.\d+/\S+)',l)
    if m:
        sheet[m.group(1).lower()]={'domain':lines[i+1].strip(),'added_by':lines[i+2].strip(),'license':lines[i+3].strip(),'sem_sheet':lines[i+4].strip()}
PII={v:k for k,v in {'S0008884626000128':'10.1016_j.cemconres.2026.108143','S0008884625000729':'10.1016_j.cemconres.2025.107853','S0008884626000116':'10.1016_j.cemconres.2026.108142','S0950061821029949':'10.1016_j.conbuildmat.2021.125252','S0950061823009509':'10.1016_j.conbuildmat.2023.131237','S0950061825024882':'10.1016_j.conbuildmat.2025.142337','S095006182503908X':'10.1016_j.conbuildmat.2025.143757','S0950061825049761':'10.1016_j.conbuildmat.2025.144824','S0950061825049773':'10.1016_j.conbuildmat.2025.144825','S0950061825051438':'10.1016_j.conbuildmat.2025.144991','S0950061826007440':'10.1016_j.conbuildmat.2026.145842','S0958946523002469':'10.1016_j.cemconcomp.2023.105172','S0958946523004870':'10.1016_j.cemconcomp.2023.105413','S0958946525005049':'10.1016_j.cemconcomp.2025.106422'}.items()}
def pdf_of(stem):
    p=f'{PAPER}/{stem}.pdf'
    return p if os.path.exists(p) else f'{PAPER}/1-s2.0-{PII[stem]}-main.pdf'
els=json.load(open(RAW+'/elsevier_result.json'))
items=[]; papers=[]
for stem in sorted(os.listdir(FIG)):
    doi=stem.replace('_','/',1); sh=sheet.get(doi.lower(),{})
    domain=sh.get('domain') or 'construction (no domain in sheet)'
    files=os.listdir(f'{FIG}/{stem}')
    rows=[]
    if stem in els:
        for r in els[stem]:
            key,page,how,cap,box,fn=r
            rows.append(dict(key=key,caption=cap,page=page,file=fn,source='pdf_crop:'+how))
    else:
        meta=json.load(open(f'{RAW}/meta_{stem}.json'))
        doc=pymupdf.open(pdf_of(stem))
        texts=[re.sub(r'\s+',' ',p.get_text()) for p in doc]
        def find_page(cap):
            c=re.sub(r'\s+',' ',cap)[:45]
            for i,t in enumerate(texts):
                if c and c in t: return i+1
            c=c[:25]
            for i,t in enumerate(texts):
                if c and c in t: return i+1
            return ''
        for key,fn,cap,src in meta['figs']:
            if key.startswith('SKIPPED') or fn.startswith('MISSING'): continue
            rows.append(dict(key=key,caption=cap,page=find_page(cap),file=fn,source='pmc_original'))
        for f in sorted(files):
            if f.startswith('tab') and f.endswith('.html'):
                key=f.split('_')[0]
                t=[t for t in meta['tables'] if re.search(r'(\d+[A-Za-z]?)\s*\.?\s*$',t['label']) and 'tab'+re.search(r'([A-Z]?\d+[A-Za-z]?)\s*\.?\s*$',t['label']).group(1)==key]
                cap=t[0]['caption'] if t else ''
                rows.append(dict(key=key,caption=cap,page=find_page(cap),file=f,source='pmc_xml'))
    nf=nt=0
    for r in rows:
        kind='tab' if r['key'].startswith('tab') else 'fig'
        m=re.match(r'(fig|tab|scheme)([A-Z]?\d+[A-Za-z]?)(.*)',r['key'])
        w=h=''
        fp=f"{FIG}/{stem}/{r['file']}"
        if not os.path.exists(fp): r['file']='MISSING_FILE'
        elif not fp.endswith('.html'):
            try: w,h=Image.open(fp).size
            except Exception: pass
        items.append(dict(item_id=f"{stem}/{r['key']}",paper=stem,doi=doi,domain=domain,kind=kind,number=m.group(2) if m else '',part=m.group(3) if m else '',caption=r['caption'],page=r['page'],file=r['file'],source=r['source'],width=w,height=h))
        if kind=='tab': nt+=1
        else: nf+=1
    papers.append(dict(paper=stem,doi=doi,domain=domain,added_by=sh.get('added_by',''),license=sh.get('license',''),sem_sheet=sh.get('sem_sheet',''),n_fig=nf,n_tab=nt,source='elsevier_pdf' if stem in els else 'pmc'))
for name,rows in [('items',items),('papers',papers)]:
    with open(f'{OUT}/{name}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
from collections import Counter
print('papers',len(papers),'items',len(items),Counter(i['kind'] for i in items))
print('domain',Counter(p['domain'] for p in papers))
print('caption empty',sum(1 for i in items if not i['caption'].strip()),'caption==(continued)',sum(1 for i in items if 'continued' in i['caption'].lower() and len(i['caption'])<20))
print('page empty',Counter((i['kind'],i['source'].split(':')[0]) for i in items if i['page']==''))
print('missing file',sum(1 for i in items if i['file']=='MISSING_FILE'))
print('license blank',sum(1 for p in papers if not p['license']),'sheet sem blank',sum(1 for p in papers if not p['sem_sheet']))
