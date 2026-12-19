import json,csv,random,cv2,numpy as np,os,re
R='/work/pilot/'; a=json.load(open(R+'data/step4_choose_qwen7b.json')); b=json.load(open(R+'data/step4_choose_qwen32b.json'))
P={r['panel_id']:r for r in csv.DictReader(open(R+'data/panels.csv'))}; cap={r['item_id']:r['caption'] for r in csv.DictReader(open(R+'data/items.csv'))}
def rule(c):
    c=c.lower()
    if re.search(r'fib(er|re)|nanofib|electrosp',c): return 'fiber'
    if re.search(r'crack',c): return 'crack'
    if re.search(r'por(e|ous|osity)|foam|cell|void',c): return 'pore'
    if re.search(r'particle|grain|crystal|powder',c): return 'particle'
    return 'none'
K={i:rule(cap[P[i]['item_id']]) for i in a}; json.dump(K,open(R+'data/step4_choose_rule.json','w'))
random.seed(5); by={}
for i in sorted(a): by.setdefault(P[i]['item_id'],[]).append(i)
sample=[]; figs=sorted(by); random.shuffle(figs)
while len(sample)<48:
    for f in figs:
        if by[f] and len(sample)<48: sample.append(by[f].pop(random.randrange(len(by[f]))))
json.dump(sample,open(R+'eval/step4_choose_sample_ids.json','w')); os.makedirs(R+'eval/step4_choose_sheets',exist_ok=True)
C,Rr,W,H=4,3,560,440
for s in range(0,48,12):
    sheet=np.full((Rr*H,C*W,3),255,np.uint8)
    for k,pid in enumerate(sample[s:s+12]):
        im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png"); sc=min((W-10)/im.shape[1],(H-50)/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc)
        x=(k%C)*W;y=(k//C)*H; sheet[y+44:y+44+im.shape[0],x+5:x+5+im.shape[1]]=im
        cv2.putText(sheet,f"#{s+k} 7B={a[pid].get('technique')} 32B={b[pid].get('technique')} rule={K[pid]}",(x+4,y+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,200),1)
        cv2.putText(sheet,str(b[pid].get('feature',''))[:60].encode('ascii','replace').decode(),(x+4,y+36),cv2.FONT_HERSHEY_SIMPLEX,0.45,(120,0,0),1)
    cv2.imwrite(R+f'eval/step4_choose_sheets/sheet_{s//12}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,85])
import collections; print('rule',collections.Counter(K.values())); print('7B=32B',sum(a[i].get('technique')==b[i].get('technique') for i in a),'/',len(a))
