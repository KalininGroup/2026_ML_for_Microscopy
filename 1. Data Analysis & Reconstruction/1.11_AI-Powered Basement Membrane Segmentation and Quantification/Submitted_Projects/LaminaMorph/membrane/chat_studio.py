"""Conversational microscopy studio with per-field input checks."""
import os, json, hmac, base64, io, re
from pathlib import Path
import numpy as np
from PIL import Image
from .webio import decode
from .morphology import extract_features
from .ai_explorer import ask,preview,guard_width,ai_data,quadrants
from .studio import compare,overlay

def routes(q):
    q=q.lower()
    return [k for k,pat in {
        'mask':r'segment|mask|predi|overlay|máscara|mascara',
        'hist':r'histo|distrib|plot|gráfic',
        'map':r'thick|p90|map|highlight|grues|resalt|engros',
        'regions':r'region|región|cuadr|quadr|variab|zona',
        'compare':r'compar.*(mask|predi|anota|annot)|valid|dice|iou|error|reference|referencia',
        'width':r'width|grosor|ancho|medid|measure|estad|stat'
    }.items() if re.search(pat,q)] or ['mask','width']

def analyze(x,m,s):
    metrics,points,_=extract_features(m,s,details=True)
    data={k:round(float(v),6) for k,v in metrics.items() if np.isfinite(v)}
    result=dict(metrics=data,regions=[],bad=bool(m.mean()<.0001 or m.mean()>.5))
    if result['bad'] or not len(points):return result
    xx,yy,_,w=points.T
    result['hist']=np.histogram(w,bins=24)
    result['hot']=points[w>=np.percentile(w,90),:2].astype(int)
    for i,(name,area) in enumerate(quadrants(m,s).items()):
        z=w[2*(yy>=x.shape[0]//2)+(xx>=x.shape[1]//2)==i]
        row=dict(region=name,samples=len(z),**area)
        if z.size:row.update(median_nm=float(np.median(z)),cv=float(z.std()/z.mean()))
        result['regions'].append(row)
    return result

def render(st,c,turn,i):
    x,m,r=c['x'],c['m'],c['result']
    with st.chat_message('assistant'):
        st.caption(c['source']+' · '+str(c['scale'])+' nm/px')
        if r['bad']:st.warning('Coverage check failed. Review mask. Morphometry and AI withheld.')
        for k in turn['views']:
            if k=='mask':
                a=np.repeat(x[...,None],3,axis=2)
                hit=m>0
                a[hit]=.35*a[hit]+np.array([0,154,126])
                st.image(a,caption='Basal lamina overlay')
            elif k=='compare':
                if 'scores' not in c:st.info('No independent reference for this result.')
                else:
                    st.dataframe([c['scores']])
                    st.image(overlay(x,compare(m,c['ref'])[1]),caption='Green · TP / Red · FP / Blue · FN')
            elif r['bad']:continue
            elif k=='width':st.dataframe([r['metrics']])
            elif 'hist' not in r:st.info('No eligible width samples.')
            elif k=='hist':
                counts,b=r['hist']
                st.bar_chart({'Width (nm)':(b[1:]+b[:-1])/2,'Samples':counts},x='Width (nm)',y='Samples')
            elif k=='map':
                import cv2
                a=np.repeat(x[...,None],3,axis=2)
                for u,v in r['hot']:cv2.circle(a,(int(u),int(v)),max(2,min(x.shape)//500),(255,100,30),-1)
                st.image(a,caption=f"Orange · width ≥ P90 ({r['metrics']['p90_nm']:.2f} nm) · enlarged markers")
            elif k=='regions':st.dataframe(r['regions'])
        if turn['answer']:st.markdown(turn['answer'].replace('![','['))
        if turn.get('tool'):st.json(turn['tool'],expanded=False)

def credentials(st):
    def get(k):
        try:return os.getenv(k) or st.secrets.get(k,'')
        except FileNotFoundError:return ''
    return get('ANTHROPIC_API_KEY'),get('LAMINA_AI_ACCESS_CODE')

def respond(st,c,q,consent,visual,key):
    ss=st.session_state
    mod,scale=c['mod'],c['scale']
    r=c['result']
    t=dict(q=q,views=routes(q),answer='')
    if r['bad']:t['views']=list(dict.fromkeys(['mask']+t['views']))
    if consent and not r['bad']:
        if ss.get('lm_attempts',0)>=10:t['answer']='Session limit reached.'
        else:
            ss['lm_attempts']=ss.get('lm_attempts',0)+1
            try:
                import anthropic
                data=ai_data(r['metrics'])
                data.update(modality=mod,nm_per_px=scale,source=c['source'],regional_full_widths=r['regions'],validation=c.get('scores'))
                parts=[dict(type='text',text=json.dumps(data))]
                if visual:
                    for label,raw in [('Original',preview(c['x'])),('Mask',preview(c['m'],True))]:
                        parts.extend([dict(type='text',text=label),dict(type='image',source=dict(type='base64',media_type='image/png',data=base64.b64encode(raw).decode()))])
                parts.append(dict(type='text',text=json.dumps(dict(history=c['history'][-3:],question=q))))
                answer,tool,tokens=ask(anthropic.Anthropic(api_key=key,max_retries=0,timeout=60),parts,c['m'],scale)
                t.update(answer=guard_width(answer),tool=tool,tokens=tokens)
            except Exception as e:t['answer']='Claude unavailable ('+type(e).__name__+'). Local results retained.'
    c['history'].append(t)
    return t

def inspect_file(f):
    ext=Path(f.name).suffix.lower()
    raw=f.getvalue()
    x=decode(raw,ext)
    ref=None
    status='Image only'
    if ext=='.nxs':
        import h5py
        with h5py.File(io.BytesIO(raw),'r') as h:
            exists=h['entry1/measurement'].get('event2',getlink=True) is not None
        status='event1 only'
        if exists:
            try:
                y=decode(raw,ext,True)
                if y.shape!=x.shape:status='event2 ignored · size mismatch'
                elif not y.any():status='event2 empty'
                elif y.all():status='event2 ignored · full field'
                else:ref=y;status='event2 · binary mask found'
            except (ValueError,TypeError,KeyError,OSError,AttributeError):
                status='event2 ignored · incompatible'
    return dict(name=Path(f.name).name,x=x,ref=ref,status=status,mod=None,scale=None,action=None,history=[])

def parse(q):
    q=q.lower().strip().replace('μ','µ')
    mods=set(re.findall(r'\b(tem|sem)\b',q))
    vals=re.findall(r'(?<![\d.,+\-])(\d+(?:[.,]\d+)?)\s*(nm|µm|um)(?:\s*(?:/|per |por )\s*(?:px|p[ií]xel(?:es)?|pix))\b',q)
    if not vals and re.fullmatch(r'(?:tem|sem)?[ ,]*[0-9.,]+ *(?:nm|um|µm)',q):
        vals=re.findall(r'([0-9]+(?:[.,][0-9]+)?) *(nm|um|µm)',q)
    bare=re.fullmatch(r'(?:tem|sem)?[ ,]*(\d+(?:[.,]\d+)?)',q)
    if not vals and bare:vals=[(bare[1],'nm')]
    scales={float(n.replace(',','.'))*(1 if u=='nm' else 1000) for n,u in vals}
    if re.search(r'\b(no|sin validar|skip|solo predicci[oó]n|solo predecir|solo predice|only predict|predict only|sin usar|sin m[aá]scara|ignore|ignorar)\b',q):action='predict'
    elif re.search(r'compar|valid|\bdice\b|\biou\b|\byes\b|^s[ií]\b|referenc|ambas|both',q):action='validate'
    elif re.search(r'\b(use|usar?|utiliza|extract|extrae|measure|mide|analiza)\b.*(event ?2|anotaci|annotation|mask|máscara)|^event ?2$|^mask$|^máscara$',q):action='annotation'
    else:action=None
    return (next(iter(mods)).upper() if len(mods)==1 else None,
            next(iter(scales)) if len(scales)==1 and 0<next(iter(scales))<float('inf') else None,action)

def update(fields,q):
    mod,scale,action=parse(q)
    ids=re.match(r'^#(\d+)\s*:',q.strip())
    if ids:
        fields=fields[int(ids[1])-1:int(ids[1])]
        mod,scale,action=parse(q.split(':',1)[1])
    for c in fields:
        if mod and (ids or not c['mod']):c['mod']=mod
        if scale and (ids or not c['scale']):c['scale']=scale
        if action and c['ref'] is not None and (ids or not c['action']):c['action']=action
        if c['ref'] is None:
            c['action']='predict'

def missing(fields):
    result={}
    for i,c in enumerate(fields,1):
        for k in ('mod','scale','action'):
            if not c[k]:result.setdefault(k,[]).append(i)
    return result

def prompt(st,fields,q,consent,key):
    needs=missing(fields)
    es=bool(re.search(r'pred[ií]c|pred[eé]c|predic[eí]|imagen|estas|estos|analiz|\bel\b|\bla\b|\blas\b|\bpor\b|\bpara\b|mide|máscara',q.lower()))
    labels=dict(mod='¿TEM o SEM?',scale='¿Cuál es la calibración XY en nm/px?',action='Encontré una máscara en event2. ¿Validar la predicción, solo predecir o usar event2 sin predecir?') if es else dict(mod='TEM or SEM?',scale='What is the native XY calibration in nm/px?',action='I found a binary event2 mask. Validate against it, predict only, or use event2 without prediction?')
    fallback='\n\n'.join((', '.join('#'+str(i) for i in ids)+' · ' if len(fields)>1 else '')+labels[k] for k,ids in needs.items())
    if consent and st.session_state.get('lm_attempts',0)<10:
        try:
            import anthropic
            from .ai_explorer import MODEL
            st.session_state['lm_attempts']=st.session_state.get('lm_attempts',0)+1
            reply=anthropic.Anthropic(api_key=key,max_retries=0,timeout=25).messages.create(
                model=MODEL,max_tokens=350,system='Ask the researcher only the supplied questions in a natural concise way. Keep their language, file numbers and every option. No guesses, examples, answers or new questions.',
                messages=[dict(role='user',content=fallback)])
            text=' '.join(b.text for b in reply.content if b.type=='text')
            if (text and reply.stop_reason=='end_turn' and (len(fields)==1 or all(('#'+str(n)) in text for ids in needs.values() for n in ids)) and
                ('mod' not in needs or ('TEM' in text and 'SEM' in text)) and
                ('scale' not in needs or 'nm/px' in text) and
                ('action' in needs)==bool(re.search('event ?2|mask|máscara|anotaci',text,re.I))):
                return text
        except Exception:pass
    return fallback

def prepare(c):
    if 'result' in c:return
    if c['action']=='annotation':
        m=c['ref']
        c['source']='NeXus event2'
    else:
        from model_manager import ensure,NAMES
        from .inference import load_model,segment
        m=segment(load_model(ensure(c['mod']),'S1' if c['mod']=='TEM' else 'S3'),c['x'])
        c['source']=NAMES[c['mod']]+' prediction'
    c['m']=m
    if c['action']=='validate':c['scores']=compare(m,c['ref'])[0]
    c['result']=analyze(c['x'],m,c['scale'])

def chat():
    import streamlit as st
    st.subheader('AI Research Studio')
    ss=st.session_state
    if st.sidebar.button('New conversation'):
        ss.pop('intake',None)
        ss['cg']=ss.get('cg',0)+1
        st.rerun()
    gen=str(ss.get('cg',0))
    state=ss.setdefault('intake',dict(fields=[],messages=[],request='',done=False))
    fields=state['fields']
    key,secret=credentials(st)
    consent=visual=False
    if key and len(secret)>=9:
        with st.sidebar.expander('Enable Claude'):
            code=st.text_input('Research access code',type='password',key='studio_code')
            if code and hmac.compare_digest(code.encode(),secret.encode()):
                visual=st.checkbox('Include resized previews',key='iv'+gen)
                consent=st.checkbox('Share questions, metrics, last three exchanges per field and selected previews with Anthropic. Avoid identifiers.',key='ic'+gen+str(visual))
            elif code:st.warning('Invalid access code.')
    st.caption('Claude + Python' if consent else 'Python tools · Optional Claude in sidebar' if key else 'Python tools · Claude unavailable')
    dropped=[]
    if not fields:
        st.write('Drop your micrographs here or attach them with **+** in the chat.')
        dropped=st.file_uploader('Micrographs',type=['nxs','tif','tiff','png'],accept_multiple_files=True,key='drop'+gen,label_visibility='collapsed')
        st.caption('NeXus · grayscale TIFF or PNG · Authorized, de-identified files only. Files are processed on the Streamlit host.')
    for j,item in enumerate(state['messages']):
        if 'results' in item:
            for i,t in item['results']:
                c=fields[i]
                st.text(f"#{i+1} · {c['name']}")
                render(st,c,t,j)
        else:
            with st.chat_message(item['role']):st.text(item['text'])
    if fields:
        for i,c in enumerate(fields,1):
            with st.sidebar.expander(f"#{i} · {c['name']}"):
                st.image(c['x'],caption=c['status'])
                if 'm' in c:
                    buf=io.BytesIO()
                    Image.fromarray(c['m']*255).save(buf,'PNG')
                    st.download_button('Download mask',buf.getvalue(),f'mask_{i}.png',key='mask'+str(i),on_click='ignore')
        st.sidebar.download_button('Download conversation',json.dumps(state['messages'],ensure_ascii=False,indent=2).encode(),'conversation.json',on_click='ignore')
    if fields and not state['done']:
        st.caption('Use nm/px for calibration. One reply applies to all pending fields. For different settings reply separately, e.g. #1: TEM 5.51 nm/px.')
    msg=st.chat_input('Ask a follow-up…' if fields else 'Attach files and ask, e.g. “Predict in these images”',accept_file=False if fields else 'multiple',file_type=None if fields else ['nxs','tif','tiff','png'],max_chars=800,key='intake'+gen+str(bool(fields)))
    if not msg:return
    q=msg.strip() if fields else msg.text.strip() or 'Predict and show measurements'
    def add(text,role='assistant'):state['messages'].append(dict(role=role,text=text))
    if not fields:
        files=list(dropped)+list(msg.files)
        if not files:st.warning('Drop an image or attach it with + and send the request again.');return
        try:
            seen=set()
            import hashlib
            for f in files:
                ident=(f.name,hashlib.sha256(f.getvalue()).digest())
                if ident in seen:continue
                seen.add(ident)
                fields.append(inspect_file(f))
        except Exception as e:
            fields.clear()
            st.error(f'Cannot read {Path(f.name).name}. Check grayscale format, size and event1. {type(e).__name__}')
            return
        state['request']=q
        add(q,'user')
        add('\n'.join(f"#{i} · {c['name']} · {c['status']}" for i,c in enumerate(fields,1)))
    else:add(q,'user')
    if not state['done']:
        update(fields,q)
        if missing(fields):
            add(prompt(st,fields,state['request'],consent,key))
            st.rerun()
        q=state['request']
    results=[]
    for i,c in enumerate(fields):
        try:
            with st.spinner(f'Field {i+1} / {len(fields)}'):
                prepare(c)
                t=respond(st,c,q,consent,visual,key)
                if not state['done'] and c['action']=='validate' and 'compare' not in t['views']:t['views'].append('compare')
                if c['action']=='annotation' and not state['done'] and 'mask' not in t['views']:t['views'].insert(0,'mask')
                results.append((i,t))
        except Exception as e:add(f"Field #{i+1} failed ({type(e).__name__}). Check model availability or try another file.")
    state['done']=bool(results)
    if results:state['messages'].append(dict(results=results))
    st.rerun()
