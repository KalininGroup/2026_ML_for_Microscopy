"""Finalize panels: pick the rule-based boxes whose count matches the SEM panel count from the VLM (32B). Otherwise hold."""
import csv,json,sys,os,cv2
sys.path.insert(0,'/work/pilot/scripts'); import panels
R='/work/pilot/'; items={r['item_id']:r for r in csv.DictReader(open(R+'data/items.csv'))}
ids=json.load(open(R+'data/step2_sem_ids.json'))
V=json.load(open(R+'data/step2_vbox_qwen25vl32b.json')); V7=json.load(open(R+'data/step2_vbox_qwen25vl7b.json'))
cl=json.load(open(R+'data/step2_panels_classic.json')); p4=json.load(open(R+'data/step2_panels_P4.json'))
sel=lambda ps,t:[p for p in ps if p['gray']>t]
rows=[];fig=[]; os.makedirs(R+'data/panels',exist_ok=True)
for i in ids:
    it=items[i]; path=f"/work/figure/{it['paper']}/{it['file']}"; t=len(V[i]); how=None; boxes=None
    if t>0:
        for name,ps in (('P4',sel(p4[i],.85)),('P3',sel(cl[i]['P3'],.85)),('P2',sel(cl[i]['P2'],.85)),('P4-loose',sel(p4[i],.6)),('P3-loose',sel(cl[i]['P3'],.6))):
            if len(ps)==t: how=name; boxes=[p['box'] for p in ps]; break
        if boxes is None:
            r5=panels.detect5(path,t)
            if r5: how='P5'; boxes=[p['box'] for p in r5]
    status='confirmed' if boxes else ('no SEM (VLM)' if t==0 else 'hold')
    fig.append(dict(item_id=i,paper=it['paper'],n_vlm32=t,n_vlm7=len(V7[i]),box_method=how or '',status=status))
    vord=panels.reading_order([q['box'] for q in V[i]]) if t else []
    if boxes:
        im=panels.load(path); bord=panels.reading_order(boxes)
        for k,(bi,vi) in enumerate(zip(bord,vord)):
            x0,y0,x1,y1=boxes[bi]; q=V[i][vi]; pid=f"{i}_p{k+1:02d}"
            cv2.imwrite(R+f'data/panels/{pid.replace(chr(47),"__")}.png',im[y0:y1,x0:x1])
            rows.append(dict(panel_id=pid,item_id=i,paper=it['paper'],order=k+1,label=q['label'] or '',scale_text_vlm=q['scale_text'] or '',x0=x0,y0=y0,x1=x1,y1=y1,box_method=how))
    else:
        for k,vi in enumerate(vord):
            q=V[i][vi]; rows.append(dict(panel_id=f"{i}_p{k+1:02d}",item_id=i,paper=it['paper'],order=k+1,label=q['label'] or '',scale_text_vlm=q['scale_text'] or '',x0='',y0='',x1='',y1='',box_method=''))
w=csv.DictWriter(open(R+'data/panels.csv','w'),fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
w=csv.DictWriter(open(R+'data/step2_figs.csv','w'),fieldnames=list(fig[0])); w.writeheader(); w.writerows(fig)
import collections
print('figures',len(fig),collections.Counter(f['status'] for f in fig)); print('box method',collections.Counter(f['box_method'] for f in fig))
print('all panels',len(rows),'with box',sum(1 for r in rows if r['x0']!=''),'with panel label',sum(1 for r in rows if r['label']),'with scale text (VLM)',sum(1 for r in rows if r['scale_text_vlm']))
print('32B and 7B counts equal',sum(f['n_vlm32']==f['n_vlm7'] for f in fig))
gold={r['item_id']:int(r['n_sem_panels']) for r in csv.DictReader(open(R+'eval/gold_step2_panels.csv'))}
ok=sum(1 for f in fig if f['item_id'] in gold and f['status']=='confirmed' and f['n_vlm32']==gold[f['item_id']]); bad=[(f['item_id'],f['n_vlm32'],gold[f['item_id']],f['box_method']) for f in fig if f['item_id'] in gold and f['status']=='confirmed' and f['n_vlm32']!=gold[f['item_id']]]
hold=[(f['item_id'],f['n_vlm32'],gold[f['item_id']]) for f in fig if f['item_id'] in gold and f['status']!='confirmed']
print('sample36: confirmed+correct',ok,'confirmed+wrong',bad,'hold',hold)
print('no SEM',[f['item_id'] for f in fig if f['status'].startswith('no SEM')])
