import csv, json, sys, glob, os
from collections import Counter
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gold={r['item_id']:r for r in csv.DictReader(open(ROOT+'/eval/gold_step1.csv'))}
cheap=json.load(open(ROOT+'/data/step1_cheap.json'))
cands={'A1 caption rule (strict)':{i:cheap[i]['A1'] for i in gold},'A2 caption rule (loose)':{i:cheap[i]['A2'] for i in gold},'C CLIP zero-shot':{i:cheap[i].get('C','') for i in gold}}
for t in (0.10,0.15,0.20,0.30):
    cands[f'B image statistics (graytex>{t})']={i:('sem' if cheap[i]['feat']['graytex']>t else 'graph') for i in gold}
for f in sorted(glob.glob(ROOT+'/eval/step1_*.json')):
    d=json.load(open(f)); cands[os.path.basename(f)[6:-5]]={i:d.get(i,{}).get('type','MISSING') for i in gold}
print('| candidate | has SEM: precision | recall | F1 | 6-class accuracy | wrong examples |'); print('|---|---|---|---|---|---|')
for name,p in cands.items():
    tp=fp=fn=ok=0; wrong=[]
    for i,g in gold.items():
        ps=p[i] in('sem','sem_mixed'); gs=g['has_sem']=='1'
        tp+=ps and gs; fp+=ps and not gs; fn+=gs and not ps; ok+=p[i]==g['type']
        if ps!=gs: wrong.append(g['idx'])
    pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn); f1=2*pr*rc/(pr+rc) if pr+rc else 0
    print(f"| {name} | {pr:.2f} | {rc:.2f} | {f1:.2f} | {ok/len(gold):.2f} | #{' #'.join(wrong[:12])} |")
