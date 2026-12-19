import csv,json,collections
R='/work/pilot/'; rows=list(csv.DictReader(open(R+'data/panels.csv'))); B=json.load(open(R+'data/step2_bars2.json'))
V32=json.load(open(R+'data/step2_vcropBall_qwen25vl32b.json')); V7=json.load(open(R+'data/step2_vcropBall_qwen25vl7b.json'))
out=[]
for r in rows:
    o=B.get(r['panel_id']); d=dict(r)
    d.update(scale_text_7b='',scale_text_32b='',scale_um='',bar_px='',um_per_px='',scale_status='no box (held figure)',field_width='')
    if o:
        d['scale_text_7b']=V7[r['panel_id']].get('scale_text') or ''; d['scale_text_32b']=V32[r['panel_id']].get('scale_text') or ''
        d['field_width']=V32[r['panel_id']].get('field_width') or ''
        if o['text']:
            d['scale_um']=o['text'][2]
            if o['bar']:
                px=o['bar'][2]-o['bar'][0]; d['bar_px']=px; d['um_per_px']=round(o['text'][2]/px,6); d['scale_status']='confirmed (text: both models agree + bar: both methods agree)'
            elif o['bar_ocr_only']:
                px=o['bar_ocr_only'][2]-o['bar_ocr_only'][0]; d['bar_px']=px; d['um_per_px']=round(o['text'][2]/px,6); d['scale_status']='caution (bar: one method only)'
            else: d['scale_status']='text only (bar not found)'
        elif o['text_status']=='models disagree': d['scale_status']='hold (text: models disagree)'
        else: d['scale_status']='no scale bar'
    out.append(d)
w=csv.DictWriter(open(R+'data/panels.csv','w'),fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
c=collections.Counter(d['scale_status'] for d in out); print(len(out)); [print(' ',k,v) for k,v in c.most_common()]
print('with field_width',sum(1 for d in out if d['field_width']))
pp=collections.defaultdict(lambda:[0,0])
for d in out:
    pp[d['paper']][0]+=1; pp[d['paper']][1]+= d['um_per_px']!=''
print('papers',len(pp),'papers with any length per px',sum(1 for v in pp.values() if v[1]),'papers with none',sum(1 for v in pp.values() if not v[1]))
