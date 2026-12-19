"""Step 7-1: build two KGs (full, captions only) and generate questions."""
import json,csv,os,re,collections,networkx as nx,random
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; TEN=json.load(open(R+'data/step3_papers.json'))
items=[r for r in csv.DictReader(open(R+'data/items.csv')) if r['kind']=='fig']; M={r['panel_id']:r for r in csv.DictReader(open(R+'data/measurements.csv'))}
CMP=list(csv.DictReader(open(R+'data/step6_compare.csv'))); ws=lambda s:re.sub(r'\s+',' ',str(s)).strip().lower()
G=nx.MultiDiGraph(); C=nx.MultiDiGraph(); facts={'full':collections.defaultdict(list),'cap':collections.defaultdict(list)}; Q=[]
def fact(kind,paper,fid,text): facts[kind][paper].append(dict(id=fid,text=text))
for p in TEN:
    g=json.load(open(R+f'eval/gold_step3/{p}.json')); full=ws(open(R+f'data/step3/{p}/fulltext.txt').read())
    for KG in (G,C): KG.add_node(p,type='paper')
    for it in [i for i in items if i['paper']==p]:
        f=it['item_id']
        for KG,k in ((G,'full'),(C,'cap')):
            KG.add_node(f,type='figure',caption=it['caption']); KG.add_edge(p,f,rel='has_figure'); fact(k,p,f'CAP:{it["number"]}',f'Figure {it["number"]} caption: {it["caption"][:600]}')
    for i,s in enumerate(g['samples']):
        sid=f'{p}#S{i}'; G.add_node(sid,type='sample',name=s['name']); G.add_edge(p,sid,rel='has_sample')
        for k,v in s['variables'].items(): G.add_node(f'{p}#V:{k}',type='variable',name=k); G.add_edge(sid,f'{p}#V:{k}',rel='has_value',value=str(v))
        fact('full',p,f'S{i}',f'Sample "{s["name"]}": '+'; '.join(f'{k} = {v}' for k,v in s['variables'].items()))
    sidx={s['name']:f'{p}#S{i}' for i,s in enumerate(g['samples'])}
    for i,s in enumerate(g['series']):
        G.add_node(f'{p}#R{i}',type='series',variable=s['variable']); [G.add_edge(f'{p}#R{i}',sidx[n],rel='member',order=j) for j,n in enumerate(s['samples']) if n in sidx]
        if len(s['samples'])>=3: fact('full',p,f'R{i}',f'Series varying "{s["variable"]}" (fixed: {s["fixed"]}): '+' < '.join(s['samples']))
    for pid,v in g['panels'].items():
        m=M.get(pid,{}); fig=pid.rsplit('_p',1)[0]; G.add_node(pid,type='panel'); G.add_edge(fig,pid,rel='has_panel')
        if v['sample'] in sidx: G.add_edge(pid,sidx[v['sample']],rel='shows_sample')
        num=next((i['number'] for i in items if i['item_id']==fig),'?'); ex='; '.join(f'{a}: {b}' for a,b in (v.get('extra') or {}).items())
        t=f'Panel {pid.split("/")[-1]} of Figure {num} shows sample "{v["sample"]}"'+(f' ({ex})' if ex else '')
        if m.get('value_px') not in (None,''):
            val=m.get('value_um') or m.get('area_fraction') if m['technique'] in('particle','fiber') else m.get('area_fraction') if m['technique']=='pore' else m.get('value_px')
            unit='µm' if (m['technique'] in('particle','fiber') and m.get('value_um')) else 'area fraction' if m['technique']=='pore' else 'px-based'
            G.add_node(pid+'#M',type='measurement',technique=m['technique'],status=m['status']); G.add_edge(pid,pid+'#M',rel='measured')
            t+=f'. Our image measurement ({m["technique"]}, check status {"pass" if m["status"]=="pass" else "caution" if m["status"]=="caution" else "hold"}): {val} {unit}'
        fact('full',p,'P:'+pid.split('/')[-1],t)
    st=json.load(open(R+f'data/step5/qwen7b_A/{p}.json'))['items'] if os.path.exists(R+f'data/step5/qwen7b_A/{p}.json') else []
    k=0
    for it in st:
        q=ws(it.get('quote',''))
        if len(q)>15 and q[:120] in full and it.get('type') in('number','observation','claim'):
            sid=f'{p}#A{k}'; G.add_node(sid,type='author_'+it['type']); G.add_edge(p,sid,rel='states')
            smp=it.get('sample')
            if smp in sidx: G.add_edge(sid,sidx[smp],rel='about_sample')
            fact('full',p,f'A{k}',f'Author {it["type"]}'+(f' about sample "{smp}"' if smp else '')+f': "{str(it["quote"])[:400]}"'); k+=1
    for i,c in enumerate([c for c in CMP if c['paper']==p]):
        num=next((x['number'] for x in items if x['item_id']==c['figure']),'?')
        G.add_node(f'{p}#T{i}',type='trend_compare',result=c['result']); G.add_edge(p,f'{p}#T{i}',rel='has_trend')
        fact('full',p,f'T{i}',f'Trend check for Figure {num}, variable "{c["variable"]}", samples {c["samples"]}: our {c["technique"]} values = {c["our_values"]} ({c["our_unit"]}) -> our trend "{c["our_trend"]}"; authors say "{c["author_trend"]}"; comparison result: {c["result"]}'+(f'; author sentence: "{c["quote"][:300]}"' if c['quote'] else ''))
    # questions: WHAT 2, HOW 2, WHY 2 per paper (templated from gold-set series and panels)
    random.seed(len(p)); ser=[s for s in g['series'] if len(s['samples'])>=3] or g['series']; pan=[(pid,v) for pid,v in g['panels'].items() if v['sample'] and not str(v['sample']).startswith('RAW')]
    random.shuffle(ser); random.shuffle(pan)
    for pid,v in pan[:2]:
        num=next((i['number'] for i in items if i['item_id']==pid.rsplit('_p',1)[0]),'?'); Q.append(dict(paper=p,type='WHAT',q=f'What microstructure does the SEM image of sample "{v["sample"]}" in Figure {num} show, and what are its preparation conditions?'))
    for s in ser[:2]:
        Q.append(dict(paper=p,type='HOW',q=f'How does the microstructure seen in SEM change as "{s["variable"]}" increases across samples {", ".join(s["samples"][:6])}? Give values if available.'))
        Q.append(dict(paper=p,type='WHY',q=f'Why does the microstructure change when "{s["variable"]}" is changed (samples {", ".join(s["samples"][:6])})? What mechanism do the authors give?'))
for i,q in enumerate(Q): q['qid']=f'Q{i:03d}'
os.makedirs(R+'data/step7',exist_ok=True)
json.dump(Q,open(R+'data/step7/questions.json','w'),ensure_ascii=False,indent=1); json.dump(facts,open(R+'data/step7/facts.json','w'),ensure_ascii=False)
for name,KG in (('kg_full',G),('kg_caption_only',C)):
    json.dump(nx.node_link_data(KG),open(R+f'data/step7/{name}.json','w'),ensure_ascii=False)
    print(name,'nodes',KG.number_of_nodes(),'edges',KG.number_of_edges(),dict(collections.Counter(d.get('type') for _,d in KG.nodes(data=True))))
print('questions',len(Q),collections.Counter(q['type'] for q in Q)); print('fact sentences: full',sum(len(v) for v in facts['full'].values()),'captions only',sum(len(v) for v in facts['cap'].values()))
