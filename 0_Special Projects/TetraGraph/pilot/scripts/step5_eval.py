import json,glob,os,re,collections
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; TEN=json.load(open(R+'data/step3_papers.json'))
nz=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower()); ws=lambda s:re.sub(r'\s+',' ',str(s)).strip().lower()
print('| candidate | paper | items | numbers | observations | claims | quote found verbatim in text | numbers attached to a sample | attached sample name in list |'); print('|---|---|---|---|---|---|---|---|---|')
for d in sorted(glob.glob(R+'data/step5/*/')):
    t=collections.Counter(); k=0
    for p in TEN:
        f=d+p+'.json'
        if not os.path.exists(f): continue
        k+=1; full=ws(open(R+f'data/step3/{p}/fulltext.txt').read()); names={nz(s['name']) for s in json.load(open(R+f'eval/gold_step3/{p}.json'))['samples']}
        for it in json.load(open(f))['items']:
            ty=str(it.get('type')); t['n']+=1; t[ty]+=1; q=ws(it.get('quote',''))
            t['verb']+= len(q)>15 and q[:120] in full
            s=it.get('sample'); tied=s not in (None,'','null')
            if ty=='number': t['num_tied']+=tied
            if tied: t['tied']+=1; t['valid']+= nz(s) in names
    if not t['n']: continue
    print(f"| {os.path.basename(d.rstrip('/'))} | {k} | {t['n']} | {t['number']} | {t['observation']} | {t['claim']} | {t['verb']}/{t['n']} ({100*t['verb']//t['n']}%) | {t['num_tied']}/{t['number']} ({100*t['num_tied']//max(1,t['number'])}%) | {t['valid']}/{t['tied']} |")
