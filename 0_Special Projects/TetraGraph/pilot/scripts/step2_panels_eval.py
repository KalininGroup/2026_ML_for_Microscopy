import csv,json,sys
sys.path.insert(0,'/work/pilot/scripts'); import panels
R='/work/pilot/'
gold=[6,7,6,4,4,3,1,5,3,6,2,3,1,6,1,2,2,1,3,12,2,4,3,6,6,8,3,6,3,6,3,8,2,5,4,6]
ids=json.load(open(R+'eval/step2_panel_sample_ids.json'))
csv.writer(open(R+'eval/gold_step2_panels.csv','w')).writerows([['idx','item_id','n_sem_panels']]+[[i,a,g] for i,(a,g) in enumerate(zip(ids,gold))])
cl=json.load(open(R+'data/step2_panels_classic.json'))
items={r['item_id']:r for r in csv.DictReader(open(R+'data/items.csv'))}
ft={r['item_id']:r for r in csv.DictReader(open(R+'data/figure_types.csv'))}
def n(ps,thr=0.85): return sum(1 for p in ps if p['gray']>thr)
pred={m:[n(cl[i][m]) for i in ids] for m in ('P1','P2','P3')}
p4={}
for i in cl:
    it=items[i]; p4[i]=panels.detect4(f"/work/figure/{it['paper']}/{it['file']}")[0]
json.dump(p4,open(R+'data/step2_panels_P4.json','w'))
pred['P4']=[n(p4[i]) for i in ids]
pred['P4(gray>0.6)']=[n(p4[i],0.6) for i in ids]
def toint(s):
    try: return int(float(s))
    except: return -1
pred['V7 qwen7b count']=[toint(ft[i]['n_sem_panels_vlm']) for i in ids]
for m,p in pred.items():
    ex=sum(a==b for a,b in zip(p,gold)); near=sum(abs(a-b)<=1 for a,b in zip(p,gold))
    print(f"{m:16s} exact {ex}/36  ±1 {near}/36  sum {sum(p)} (gold {sum(gold)})  ",p)
print('gold            ',gold)
ag=[a==b for a,b in zip(pred['P4'],pred['V7 qwen7b count'])]
print('P4==V7:',sum(ag),' of which correct',sum(1 for k,a in enumerate(ag) if a and pred['P4'][k]==gold[k]))
json.dump(pred,open(R+'eval/step2_panel_pred.json','w'),ensure_ascii=False)
