"""Produce both synthetic narration tracks on CPU. Francisco Angulo de Lafuente."""
import hashlib, sys, json, os, math, re, textwrap
from pathlib import Path
import numpy as np
import soundfile as sf
import onnxruntime as ort
from kokoro_onnx import Kokoro
HOME=Path(__file__).resolve().parents[1]
OUT=HOME/'film'
RAW=OUT/'audio'
CLIPS=RAW/'takes'
RATE=24000
MODELS=Path(os.environ.get('KOKORO_MODELS',HOME/'models'))
SCRIPT=json.loads((Path(__file__).parent/'speech.json').read_text(encoding='utf-8-sig'))
VARIANTS={'en':({'bm_george':.69,'bm_lewis':.31},'en-gb',.955),
          'es':({'em_alex':.86,'bm_george':.14},'es',.965)}
def cue(t,vtt):
    v=round(t*1000)
    return f'{v//3600000:02}:{v//60000%60:02}:{v//1000%60:02}'+('.' if vtt else ',')+f'{v%1000:03}'
def subtitle(s):
    replacements=[
        ('Pixel Flow','PixelFlow'),('bait a bait','byte a byte'),('el diez por ciento','el 10 %'),('Píxel Flou','PixelFlow'),
        ('four hundred and seventy-five','475'),('four hundred and seventy-nine','479'),
        ('two hundred and sixty-five','265'),('ninety-eight per cent','98%'),
        ('lowest scoring','lowest-scoring'),('twenty-five thousand','25,000'),('ninety-four','94'),
        ('F one','F1'),('twenty-three','23'),
        ('cuatrocientas setenta y cinco','475'),('cuatrocientas setenta y nueve','479'),
        ('doscientos sesenta y cinco','265'),('noventa y ocho por ciento','98 %'),
        ('veinticinco mil','25.000'),('noventa y cuatro','94'),('efe uno','F1'),('veintitrés','23')]
    for a,b in replacements:s=s.replace(a,b)
    return s
def broken(s):
    if len(s)<43:return s
    words=s.split()
    cand=[(' '.join(words[:i]),' '.join(words[i:])) for i in range(1,len(words))]
    a,b=min(cand,key=lambda ab: (max(map(len,ab))>48, max(map(len,ab))+ (0 if ab[0][-1] in ',.?!' else 3), abs(len(ab[0])-len(ab[1]))))
    return a+'\n'+b
def clean(w):
    # Remove outer silence only and keep 55 ms of context. Tiny fades avoid clicks.
    x=np.flatnonzero(abs(w)>.001);margin=round(.055*RATE)
    w=w[max(0,x[0]-margin):min(len(w),x[-1]+margin)].copy()
    f=round(.008*RATE)
    w[:f]*=np.linspace(0,1,f);w[-f:]*=np.linspace(1,0,f)
    return w
def main():
    for name, expected in {
        'kokoro-v1.0.onnx':'beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a',
        'voices-v1.0.bin':'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d',
    }.items():
        if hashlib.sha256((MODELS/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Check local speech model or voice file: "+name)
    CLIPS.mkdir(exist_ok=True,parents=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session=ort.InferenceSession(str(MODELS/'kokoro-v1.0.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    engine=Kokoro.from_session(session,str(MODELS/'voices-v1.0.bin'))
    groups=[]
    for i,(tag,en,es) in enumerate(SCRIPT):
        units={}
        for lang,texts in (('en',en),('es',es)):
            v,p,speed=VARIANTS[lang]
            units[lang]=[]
            style=sum(engine.get_voice_style(k)*w for k,w in v.items())
            assert abs(sum(v.values())-1)<1e-6
            for j,text in enumerate(texts):
                sha=hashlib.sha256(json.dumps([v,p,speed,text,.38,.13]).encode()).hexdigest()[:14]
                path=CLIPS/f'{tag}-{lang}-{j}-{sha}.wav'
                if path.exists():samples,sr=sf.read(path,dtype='float32')
                else:
                    samples,sr=engine.create(text,voice=style,speed=speed,lang=p,sentence_pause=.38,clause_pause=.13)
                    assert sr==RATE and np.isfinite(samples).all() and len(samples)>.75*sr
                    samples=clean(samples.astype('float32'))
                    sf.write(path,samples,RATE,subtype='FLOAT')
                units[lang].append((subtitle(text),samples))
        groups.append(units)
        print(i,tag,[round(sum(len(q[1])/RATE for q in t),2) for t in units.values()],flush=True)
    fresh=[max(sum(len(y[1])/RATE for y in u)+.21*(len(u)-1) for u in g.values()) for g in groups]
    # Scene changes are frame aligned. Each language owns the same shot boundaries.
    durations=[math.ceil(30*(d+(1.7 if i==0 else (2.3 if i==len(groups)-1 else .78))))/30 for i,d in enumerate(fresh)]
    scenes=[];off=0.
    for i,d in enumerate(durations):
        scenes.append(dict(tag=SCRIPT[i][0],start=off,duration=d))
        off+=d
    total=round(off*RATE)
    print('total',off,'seconds',round(off*30),'frames')
    for lang in VARIANTS:
        dest=RAW/f'voice-{lang}.wav';track=np.zeros(total,'float32')
        ss=[];shortest=1000;longest=0
        for i,rec in enumerate(scenes):
            secs=rec['duration']
            items=groups[i][lang]
            margin=secs-sum(len(m[1])/RATE for m in items)
            pause=min(.52,max(.21,(margin-.65)/max(1,len(items)-1)))
            t=rec['start']+min(.62,(margin-pause*(len(items)-1))*.42)
            rec[lang]=[]
            for text,samples in items:
                b=round(t*RATE);e=b+len(samples)
                assert e<=round((rec['start']+secs)*RATE) and not track[b:e].any()
                track[b:e]=samples
                cap=dict(start=b/RATE,end=e/RATE+.075,text=broken(text))
                rec[lang].append(cap);ss.append(cap)
                shortest=min(shortest,len(samples)/RATE);longest=max(longest,max(map(len,cap['text'].splitlines())))
                t=e/RATE+pause
        sf.write(dest,track*(.90/max(abs(track))),RATE,subtype='PCM_24')
        print(lang,'max chars in row',longest,'min s',round(shortest,2),'max cps',round(max(len(s['text'])/(s['end']-s['start']) for s in ss),2),flush=True)
        for vtt in [True,False]:
            out='WEBVTT\n\n' if vtt else ''
            for j,cap in enumerate(ss):
                out+=(str(j+1)+'\n')+cue(cap['start'],vtt)+' --> '+cue(cap['end'],vtt)+'\n'+cap['text']+'\n\n'
            dest.with_suffix('.vtt' if vtt else '.srt').write_text(out,encoding='utf-8',newline='\n')
    (OUT/'timing.json').write_text(json.dumps(dict(scenes=scenes,duration=total/RATE,voices=VARIANTS),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
