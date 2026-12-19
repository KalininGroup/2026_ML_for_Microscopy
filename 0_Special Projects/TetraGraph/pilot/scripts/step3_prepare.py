"""Collect full text, methods section, table text, SEM figure captions and panel list of 10 papers into one JSON per paper."""
import csv,json,os,re,glob,fitz,html
R='/work/pilot/'
TEN=['10.1016_j.cemconres.2026.108143','10.1039_d6ra06330f','10.3390_ma19153250','10.3390_ma19173654','10.3390_ma18163783','10.3390_ma19173570','10.3390_polym16141984','10.3390_polym18172089','10.1016_j.conbuildmat.2025.144991','10.1016_j.cemconres.2024.107650']
json.dump(TEN,open(R+'data/step3_papers.json','w'))
items=list(csv.DictReader(open(R+'data/items.csv'))); panels=list(csv.DictReader(open(R+'data/panels.csv')))
src=open(R+'scripts/step0_inventory.py').read()
pdfs={os.path.basename(p)[:-4]:p for p in glob.glob('/work/paper/*.pdf')}
pii=dict(re.findall(r"'(S\d{15}[\dX])':'(10\.[^']+)'",src))
def find_pdf(paper):
    if paper in pdfs: return pdfs[paper]
    for k,v in pii.items():
        if v==paper:
            for n,p in pdfs.items():
                if k in n and '(1)' not in n: return p
    return None
os.makedirs(R+'data/step3',exist_ok=True)
for paper in TEN:
    pdf=find_pdf(paper); assert pdf,paper
    doc=fitz.open(pdf); full='\n'.join(pg.get_text() for pg in doc)
    full=re.sub(r'-\n(?=[a-z])','',full)
    # methods section: from the 'Materials and methods / Experimental ...' heading up to the 'Results' heading
    ms=re.search(r'\n\s*(?:\d\.?\s*)?(Materials? and [Mm]ethods?|Experimental(?: [a-z]+)*|EXPERIMENTAL(?: [A-Z]+)*|Materials and experimental[^\n]*|Experimental program[^\n]*|Methodology|Raw materials and[^\n]*|Materials and test[^\n]*|Methods)\s*\n',full)
    me=None
    if ms:
        me=re.search(r'\n\s*(?:\d\.?\s*)?(Results?(?: and [Dd]iscussions?)?|RESULTS[^\n]*|Results and analysis[^\n]*|Test results[^\n]*)\s*\n',full[ms.end():])
    methods=full[ms.start():ms.end()+me.start()] if (ms and me) else ''
    figs=[i for i in items if i['paper']==paper and i['kind']=='fig']; tabs=[i for i in items if i['paper']==paper and i['kind']=='tab']
    tabtxt=[]
    for t in tabs:
        p=f"/work/figure/{paper}/{t['file']}"; body=''
        if p.endswith('.html'):
            h=open(p,encoding='utf-8',errors='ignore').read(); h=re.sub(r'</t[dh]>',' | ',h); h=re.sub(r'</tr>','\n',h); body=html.unescape(re.sub(r'<[^>]+>','',h)); body=re.sub(r'[ \t]+',' ',body)
        tabtxt.append(dict(number=t['number'],caption=t['caption'],text=body[:3000]))
    pp=[p for p in panels if p['paper']==paper]
    semfigs=sorted({p['item_id'] for p in pp})
    ctx=dict(paper=paper,pdf=pdf,n_chars=len(full),methods=methods,tables=tabtxt,
             sem_figures=[dict(item_id=i['item_id'],number=i['number'],caption=i['caption'],file=f"/work/figure/{paper}/{i['file']}",panels=[dict(panel_id=p['panel_id'],order=p['order'],label=p['label'],scale=p['scale_text_32b']) for p in pp if p['item_id']==i['item_id']]) for i in figs if i['item_id'] in semfigs],
             all_captions=[dict(number=i['number'],caption=i['caption']) for i in figs])
    os.makedirs(R+f'data/step3/{paper}',exist_ok=True)
    open(R+f'data/step3/{paper}/fulltext.txt','w').write(full); json.dump(ctx,open(R+f'data/step3/{paper}/context.json','w'),ensure_ascii=False,indent=1)
    print(paper,'chars',len(full),'methods',len(methods),'tables',len(tabs),'tables with text',sum(1 for t in tabtxt if t['text']),'SEM figures',len(semfigs),'panels',len(pp))
