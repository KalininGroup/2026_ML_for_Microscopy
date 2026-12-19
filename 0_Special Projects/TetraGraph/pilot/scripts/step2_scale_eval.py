import json,csv,os,sys
sys.path.insert(0,'/work/pilot/scripts'); import scalebar as sb
R='/work/pilot/'; ids=json.load(open(R+'eval/step2_scale_sample_ids.json'))[:36]
G=['50 um','100 um','1 um','100 um','150 um','30 um','10 um','1 mm','','','500 um','10 um','1 um','200 nm','50 um','50 um','1 um','','10 um','?','10 um','2 um','','30 um','10 um','20 um','','2 um','100 um','300 um','100 um','10 um','20 um','?','1 um','']
csv.writer(open(R+'eval/gold_step2_scale.csv','w')).writerows([['idx','panel_id','scale_text']]+[[i,a,g] for i,(a,g) in enumerate(zip(ids,G))])
P={r['panel_id']:r for r in csv.DictReader(open(R+'data/panels.csv'))}
def ocr_text(toks):
    toks=sorted(toks,key=lambda t:(round(t['box'][1]/12),t['box'][0])); return ' '.join(t['text'] for t in toks)
C={'T1 Qwen-32B whole figure':{i:P[i]['scale_text_vlm'] for i in ids}}
for name,f,kind in (('T2 Qwen-32B panel crop','step2_vcrop_qwen25vl32b.json','v'),('T3 Qwen-7B panel crop','step2_vcrop_qwen25vl7b.json','v'),('T2b Qwen-32B panel crop, prompt B','step2_vcropB_qwen25vl32b.json','v'),('T3b Qwen-7B panel crop, prompt B','step2_vcropB_qwen25vl7b.json','v'),('T4 Tesseract','step2_ocr_tess.json','o'),('T5 RapidOCR','step2_ocr_rapid.json','o'),('T6 EasyOCR','step2_ocr_easy.json','o'),('T5s RapidOCR (number+unit tokens only)','step2_ocr_rapid.json','s')):
    if not os.path.exists(R+'data/'+f) or os.path.getsize(R+'data/'+f)==0: print(name,'not yet available'); continue
    d=json.load(open(R+'data/'+f)); C[name]={i:(d[i].get('scale_text') if kind=='v' else ocr_text(d[i]) if kind=='o' else ' | '.join(f'{p[0]:g} {p[1]}' for p,b,t in sb.scale_tokens(d[i])[:1])) for i in ids}
res={}
for name,pred in C.items():
    c=dict(correct=0,wrong=0,missed=0,read_but_absent=0,absent_correct=0); wrong=[]
    for k,i in enumerate(ids):
        if G[k]=='?': continue
        g=sb.parse(G[k]); p=sb.parse(pred[i])
        if g and p: 
            if abs(g[2]-p[2])<1e-6*max(1,g[2]): c['correct']+=1
            else: c['wrong']+=1; wrong.append((k,G[k],str(pred[i])[:40]))
        elif g and not p: c['missed']+=1
        elif p and not g: c['read_but_absent']+=1; wrong.append((k,'none',str(pred[i])[:40]))
        else: c['absent_correct']+=1
    res[name]=c; print(name,c); print('   ',wrong[:8])
json.dump(res,open(R+'eval/step2_scale_text_scores.json','w'),ensure_ascii=False)
# when only accepting cases where both VLM readings agree
a=C['T1 Qwen-32B whole figure']; b=C.get('T2b Qwen-32B panel crop, prompt B')
if b:
    ok=bad=hold=0
    for k,i in enumerate(ids):
        if G[k]=='?': continue
        g=sb.parse(G[k]); pa=sb.parse(a[i]); pb=sb.parse(b[i])
        if (pa is None and pb is None): ok+= g is None; bad+= g is not None
        elif pa and pb and abs(pa[2]-pb[2])<1e-9: ok+= bool(g and abs(g[2]-pa[2])<1e-9); bad+= not (g and abs(g[2]-pa[2])<1e-9)
        else: hold+=1
    print('accept only T1=T2 agree: correct',ok,'wrong',bad,'hold',hold)
