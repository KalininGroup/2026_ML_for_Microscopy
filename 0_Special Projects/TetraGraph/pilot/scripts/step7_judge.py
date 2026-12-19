"""Step 7-3: judge whether each answer is supported by the facts it cites and whether it actually answers the question. Usage: model url"""
import sys,json,re,glob,os,urllib.request,concurrent.futures as cf
model,url=sys.argv[1:3]; R='/work/pilot/'; Q={q['qid']:q for q in json.load(open(R+'data/step7/questions.json'))}; FA=json.load(open(R+'data/step7/facts.json'))
PROMPT='''A system answered a question about a materials science paper and cited facts as evidence.
QUESTION: %s
ANSWER: %s
CITED FACTS:
%s
Judge strictly:
1. "supported": is every claim in the answer stated in the cited facts? (yes / partly / no)
2. "answers": does the answer actually give what the question asks for (for HOW: the direction of change or values; for WHY: a mechanism or cause; for WHAT: the microstructure AND the preparation conditions)? (yes / partly / no)
Return JSON only: {"supported": "yes|partly|no", "answers": "yes|partly|no"}'''
def judge(args):
    kind,r=args
    if not r['valid_cited'] or 'NO_EVIDENCE' in str(r['answer']) or str(r['answer']).startswith('ERROR'): return dict(supported='none',answers='none')
    fx={f['id']:f['text'] for f in FA[kind].get(r['paper'],[])}; txt='\n'.join(f'[{c}] {fx[c]}' for c in r['valid_cited'][:12])[:12000]
    try:
        x=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(dict(model=model,temperature=0,max_tokens=60,messages=[dict(role='user',content=PROMPT%(Q[r['qid']]['q'],r['answer'],txt))])).encode(),{'Content-Type':'application/json'}),timeout=900))['choices'][0]['message']['content']
        return json.loads(re.search(r'\{.*\}',x,re.S).group(0))
    except Exception as e: return dict(supported='error',answers='error')
print('| answering model | KG | answers with cited evidence | evidence supports answer (yes) | supported + answers question (both yes) | WHAT | HOW | WHY |'); print('|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(R+'data/step7/ans_*.json')):
    kind='full' if f.endswith('_full.json') else 'cap'; res=json.load(open(f))
    with cf.ThreadPoolExecutor(6) as ex: J=list(ex.map(judge,[(kind,r) for r in res]))
    for r,j in zip(res,J): r['judge']=j
    json.dump(res,open(f,'w'),ensure_ascii=False,indent=1)
    ok=lambda r:r['judge'].get('supported')=='yes' and r['judge'].get('answers')=='yes'
    n=len(res); print(f"| {os.path.basename(f)[4:-5].rsplit('_',1)[0]} | {'full' if kind=='full' else 'captions only'} | {sum(r['judge']['supported']!='none' for r in res)}/{n} | {sum(r['judge'].get('supported')=='yes' for r in res)}/{n} | {sum(ok(r) for r in res)}/{n} | "+' | '.join(f"{sum(ok(r) for r in res if r['type']==t)}/{sum(1 for r in res if r['type']==t)}" for t in ('WHAT','HOW','WHY'))+' |')
