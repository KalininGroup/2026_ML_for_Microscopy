"""Optional Streamlit research assistant."""
import os, io, json, math, hashlib, base64, hmac
import numpy as np
from PIL import Image

MODEL='claude-sonnet-5-5'
SYSTEM="""You are LaminaMorph AI. Answer in the question language in at most 180 words.
Use only supplied evidence. Identify synthetic demos. Separate measurements, visual
impressions and hypotheses. No diagnosis. Candidate gaps are unverified. Coverage
does not validate accuracy. Python supplies FINAL full widths in nanometers. Never multiply, divide,
rescale or recompute widths. The interface displays their exact statistics.
Describe widths qualitatively without writing numeric widths or unit conversions.
Minimum and maximum are observed sample extremes, sensitive to artifacts.
Never infer extrema from percentiles. CV uses the mean. Largest skeleton fraction
refers to skeleton pixel count. Normality cannot be inferred from these data. Images are resized previews. Never measure distances
from previews or invent coordinates. Without images do not claim visual inspection.
Use regional_full_widths for width comparisons when supplied. For regional area use measure_quadrants. State that area is segmented mask
area, not thickness. Treat history as context only. Suggest a visual check."""
TOOL=dict(name='measure_quadrants',description='Measure foreground area in four image quadrants at original resolution.',
          input_schema={'type':'object','properties':{},'additionalProperties':False})

def quadrants(mask,scale):
    m=np.asarray(mask)>0
    h,w=m.shape
    out={}
    for i,part in enumerate((m[:h//2],m[h//2:])):
        for j,r in enumerate((part[:,:w//2],part[:,w//2:])):
            n=int(r.sum())
            out[('top','bottom')[i]+'_'+('left','right')[j]]=dict(
                positive_px=n,area_um2=round(n*(float(scale)/1000)**2,9),
                coverage_pct=round(100*n/r.size,5) if r.size else None)
    return out

def preview(x,binary=False):
    a=np.asarray(x)
    if binary: a=(a>0).astype('uint8')*255
    elif a.dtype!=np.uint8:
        a=np.nan_to_num(a.astype(float))
        a=np.uint8(255*(a-a.min())/max(float(np.ptp(a)),1e-8))
    im=Image.fromarray(a)
    im.thumbnail((1024,1024),Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    im.save(buf,'PNG')
    return buf.getvalue()

def ask(client,content,mask,scale):
    msgs=[dict(role='user',content=content)]
    result=None
    tokens=[0,0]
    for step in range(2):
        opts={'tools':[TOOL],'tool_choice':{'type':'auto','disable_parallel_tool_use':True}} if not step else {}
        r=client.messages.create(model=MODEL,max_tokens=1200,system=SYSTEM,messages=msgs,**opts)
        tokens[0]+=r.usage.input_tokens
        tokens[1]+=r.usage.output_tokens
        if r.stop_reason!='tool_use':
            answer='\n'.join(b.text for b in r.content if b.type=='text')
            if r.stop_reason=='max_tokens': answer+='\n[Response truncated]'
            return answer or 'No text returned.',result,tokens
        calls=[b for b in r.content if b.type=='tool_use']
        if step or len(calls)!=1 or calls[0].name!=TOOL['name'] or calls[0].input:
            raise ValueError('Unexpected tool request blocked.')
        result=quadrants(mask,scale)
        msgs.extend([dict(role='assistant',content=r.content),dict(role='user',content=[
            dict(type='tool_result',tool_use_id=calls[0].id,content=json.dumps(result))])])

WIDTH_KEYS={"edt_min_nm":"Min","p5_nm":"P5","p10_nm":"P10","edt_median_nm":"Median",
            "edt_mean_nm":"Mean","edt_sd_nm":"SD","p90_nm":"P90","p95_nm":"P95","edt_max_nm":"Max"}

def width_summary(data):
    return {label:round(data[key],3) for key,label in WIDTH_KEYS.items() if key in data and math.isfinite(data[key])}

def ai_data(data):
    out={k:v for k,v in data.items() if k not in WIDTH_KEYS and k!="largest_skeleton_fraction"}
    out["final_full_width_nm"]=width_summary(data)
    if "largest_skeleton_fraction" in data:
        out["largest_component_fraction_of_skeleton_pixels"]=data["largest_skeleton_fraction"]
    return out

def guard_width(answer):
    import re
    # Keep numerical width reporting in the Python table.
    if re.search(r"\d[\s*~]*?(?:nm|nanomet(?:er|re)s?|nan[oó]metros?)\b(?!\s*/px)",answer,re.I):
        return "Numerical width statements withheld. Use the Python measurement table above for full widths in nm."
    return answer

def launch(a):
    import streamlit as st
    if not a.get('rows'):return
    st.divider()
    st.header('LaminaMorph AI Explorer')
    if a['bad']:
        st.warning('Review the failed coverage check before using AI.')
        return
    secret=os.getenv('LAMINA_AI_ACCESS_CODE','')
    api_key=os.getenv('ANTHROPIC_API_KEY')
    if not secret or not api_key:
        try:
            secret=st.secrets.get('LAMINA_AI_ACCESS_CODE','')
            api_key=st.secrets.get('ANTHROPIC_API_KEY')
        except FileNotFoundError:
            return
    if len(secret)<9 or not api_key:
        st.info('AI is currently unavailable. Morphometry remains available.')
        return
    import anthropic
    x,m,scale=a['img'],a['m'],float(a['scale'])
    data=dict(modality=a['mod'],source=a['method'],nm_per_px=scale)
    for k in 'positive_px valid_pct area_um2 components skeleton_um internal_endpoints largest_skeleton_fraction candidate_gaps edt_samples edt_min_nm edt_max_nm p5_nm p95_nm edt_mean_nm edt_median_nm edt_sd_nm p10_nm p90_nm width_cv'.split():
        try: v=float(a['rows'][0][k])
        except (KeyError,ValueError,TypeError):continue
        if math.isfinite(v): data[k]=round(v,6)
    data['source_kind']={'Demo':'Synthetic demo','Manual':'Provided annotation','S1':'TEM prediction','S3':'SEM prediction'}.get(a['method'],'Unknown')
    if a.get('regional'):data['regional_full_widths']=a['regional']
    summary=width_summary(data)
    if summary:
        st.caption("Full mask width in nm · Python measurements at eligible skeleton points")
        st.dataframe([summary],hide_index=True)
    else:
        st.info("No eligible width samples.")
    case=hashlib.sha256(x.tobytes()+m.tobytes()+str(x.shape).encode()+json.dumps(data).encode()).hexdigest()
    ss=st.session_state
    if ss.get('lm_case')!=case:
        ss.lm_case=case
        ss.lm_history=[]

    @st.fragment
    def panel():
        st.caption('Restricted research preview · Never enter your API key here.')
        code=st.text_input('Research access code',type='password',max_chars=128,key='lm_access')
        if not hmac.compare_digest(code.encode(),secret.encode()):
            if code: st.warning('Invalid access code.')
            return
        visual=st.checkbox('Share original and mask previews',value=False,key='visual_'+case)
        mode=(case,visual)
        if ss.get('lm_mode')!=mode:
            ss.lm_mode=mode
            ss.lm_history=[]
        history=ss.lm_history
        st.caption('Sonnet 5.5 · Last three exchanges shared. Changing image mode resets the chat.')
        with st.expander('Data shared with AI'):
            st.json(ai_data(data))
            st.caption('Claude may request mask area and coverage by quadrant.')
            if visual:
                st.image([preview(x),preview(m,True)],caption=['Original','Mask'],width=280)
        if st.button('Clear chat'): history.clear()
        consent=st.checkbox('I authorize sharing these data, my question and recent chat with Anthropic.',
                            key='ok_'+case+str(visual))
        with st.form('ask_'+case+str(visual),clear_on_submit=True):
            q=st.text_area('Research question',max_chars=800,placeholder='Use measure_quadrants to compare segmented areas.')
            send=st.form_submit_button('Ask Claude')
        if send and q.strip() and consent:
            if ss.get('lm_attempts',0)>=10:
                st.warning('Session limit reached.')
                return
            ss.lm_attempts=ss.get('lm_attempts',0)+1
            content=[dict(type='text',text=json.dumps(ai_data(data)))]
            if visual:
                for name,p in [('Original',preview(x)),('Mask',preview(m,True))]:
                    content.extend([dict(type='text',text=name),dict(type='image',source=dict(
                      type='base64',media_type='image/png',data=base64.b64encode(p).decode()))])
            content.append(dict(type='text',text=json.dumps(dict(history=history[-3:],question=q))))
            try:
                with st.spinner('Reviewing measurements…'):
                    answer,tool,tokens=ask(anthropic.Anthropic(api_key=api_key,max_retries=0,timeout=60),content,m,scale)
                from datetime import datetime, timezone
                answer=guard_width(answer)
                history.append(dict(utc=datetime.now(timezone.utc).isoformat(),question=q,answer=answer,quadrants=tool,tokens=tokens))
            except (anthropic.APIError,ValueError) as e:
                st.error(type(e).__name__+' · Request failed. Check model access and credits.')
        elif send: st.warning('Enter a question and authorize sharing first.')
        if history:
            ti,to=[sum(h['tokens'][i] for h in history) for i in range(2)]
            st.caption(f'This chat · {ti:,} input and {to:,} output tokens · Successful responses only')
            st.download_button('Download chat (JSON)',json.dumps(dict(model=MODEL,metrics=data,
                shared_previews=visual,history=history),indent=2,ensure_ascii=False).encode(),
                'LaminaMorph_chat.json','application/json',on_click='ignore')
        for item in reversed(history):
            with st.chat_message('user'):st.text(item['question'])
            with st.chat_message('assistant'):
                st.markdown(item['answer'].replace('![','[image omitted] ['))
                if item['quadrants']:
                    with st.expander('Python · measure_quadrants'):st.json(item['quadrants'])
                st.caption('%s input / %s output tokens'%tuple(item['tokens']))
    panel()
