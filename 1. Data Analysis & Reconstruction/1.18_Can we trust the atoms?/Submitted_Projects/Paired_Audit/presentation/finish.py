"""Encode the localized scientific documentaries with subtitles and the original score.
Francisco Angulo de Lafuente / Agnuxo1Lab · original code MIT.
Environment: ffmpeg 7.1 with libass, libx264 and native aac plus ffprobe.
"""
from pathlib import Path
import json,sys,subprocess,re,shutil,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).parent.resolve().parent
F=ROOT/'film'
BASE=ROOT/'artifacts'
D=BASE/'delivery'
D.mkdir(exist_ok=True,parents=True)
frames=json.loads((F/'timing.json').read_text(encoding='utf-8-sig'))
length=frames['duration']

def capture(cmd):
    r=subprocess.run(cmd,cwd=F,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',errors='replace')
    if r.returncode:raise ValueError((cmd[:6],r.stderr[-460:],r.returncode))
    return r
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def media(f):
    v=capture(['ffprobe','-v','error','-show_format','-show_streams','-of','json',str(f)])
    data=json.loads(v.stdout)
    return data['streams'],data['format']
def stamp(t):
    x=round(t*100)
    return f'{x//360000}:{x//6000%60:02}:{x//100%60:02}.{x%100:02}'
def caption(lang):
    # The lower band is dark across both localizations.
    samples=frames['scenes']
    header='''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Dark,Source Sans 3 SemiBold,56,&H00F1F7F8,&H00F1F7F8,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,170,170,0,1
Style: Light,Source Sans 3 SemiBold,56,&H00382E10,&H00382E10,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,170,170,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    previous=0
    for i,sc in enumerate(samples):
        style='Dark'
        for cue in sc[lang]:
            assert cue['start']>=previous and cue['end']<sc['start']+sc['duration']
            prev=cue['end'];previous=prev
            txt=cue['text'].replace('\n',r'\N')
            assert len(cue['text'].splitlines())<=2 and len(txt)<108
            header+='Dialogue: 0,'+stamp(cue['start'])+','+stamp(cue['end'])+','+style+r',,0,0,0,,{\pos(960,911)}'+txt+'\n'
    s=next(e for e in samples if e['tag']=='review')
    label='Unmatched peaks among alerts' if lang=='en' else 'Picos sin referencia entre los avisos'
    header+='Dialogue: 1,'+stamp(s['start']+1.63)+','+stamp(s['start']+s['duration']-.04)+',Dark,,0,0,0,,'+r'{\an6\pos(918,400)\fs36\1c&HDBEA89&\fad(380,140)}'+label+'\n'
    f=F/'audio'/f'voice-{lang}-labels.ass';f.write_text(header,encoding='utf-8-sig')
    return f
def measure(source):
    r=capture(['ffmpeg','-hide_banner','-nostats','-i',str(source),'-vn','-af','loudnorm=I=-16:TP=-1.5:LRA=9:print_format=json','-f','null','-'])
    d=json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}')+1])
    return {k:float(v) for k,v in d.items() if k!='normalization_type'}
def dest(lang):
    return D/f'Trustworthy-Atoms-118-{lang.upper()}.mp4'
def video(lang):
    c=caption(lang)
    master=BASE/('master-'+lang)/'main.mp4'
    audio=F/'audio'/f'mix-{lang}.wav'
    v=measure(audio)
    norm='loudnorm=I=-16:TP=-1.5:LRA=9:measured_I={input_i}:measured_TP={input_tp}:measured_LRA={input_lra}:measured_thresh={input_thresh}:offset={target_offset}:linear=true,aresample=48000'.format(**v)
    filename=dest(lang)
    vf='ass=audio/'+c.name+':fontsdir=../media/fonts:shaping=complex,format=yuv420p'
    meta='eng' if lang=='en' else 'spa'
    title='Can we trust the atoms?' if lang=='en' else '¿Podemos fiarnos de los átomos?'
    cmd=['ffmpeg','-hide_banner','-nostats','-y','-threads','2','-i',str(master),'-i',str(audio),
         '-map','0:v:0','-map','1:a:0','-map_metadata','-1','-vf',vf,'-af',norm,
         '-c:v','libx264','-preset','medium','-profile:v','high','-level','4.1','-crf','17','-threads','4',
         '-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
         '-c:a','aac','-b:a','192k','-ac','2','-ar','48000','-movflags','+faststart',
         '-metadata','title='+title+' | 1.18 · Agnuxo1Lab','-metadata','artist=Francisco Angulo de Lafuente',
         '-metadata','comment=MicHack3, challenge 1.18. Synthetic narration by Kokoro. CC BY 4.0 data from H. Eliasson and J. Wei et al. See NOTICE.txt.',
         '-metadata:s:a:0','language='+meta,'-metadata:s:v:0','language=eng','-t',str(length),str(filename)]
    run=capture(cmd)
    ff=[l.strip() for l in run.stderr.splitlines() if 'fontselect' in l]
    if not ff or 'SourceSans3' not in '\n'.join(ff):raise RuntimeError('Check subtitle fonts '+str(ff[:3]))
    for ext in ('.vtt','.srt'):shutil.copy((F/'audio'/('voice-'+lang+ext)),filename.with_suffix(ext))
    print(lang,v['input_i'],ff[0],filename.stat().st_size,flush=True)
def qa(lang):
    filename=dest(lang);streams,info=media(filename)
    assert len(streams)==2
    v,a=streams
    assert (v['codec_name'],v['width'],v['height'],v['pix_fmt'])==('h264',1920,1080,'yuv420p')
    assert (a['codec_name'],int(a['sample_rate']),a['channels'])==('aac',48000,2)
    assert a['tags']['language']==('eng' if lang=='en' else 'spa')
    assert int(v['nb_frames'])==round(length*30)
    assert abs(float(v['duration'])-float(a['duration']))<.10 and abs(float(info['duration'])-length)<.10
    video=filename.read_bytes();assert video.index(b'moov')<video.index(b'mdat')
    cmd=['ffmpeg','-v','info','-nostats','-xerror','-threads','2','-i',str(filename),'-vf','blackdetect=d=0.07:pix_th=0.08',
         '-af','silencedetect=noise=-48dB:d=1.75','-f','null','-']
    run=capture(cmd)
    bad=[x.split(']')[-1].strip() for x in run.stderr.splitlines() if 'black_start' in x or 'silence_' in x]
    loud=measure(filename)
    assert abs(loud['input_i']+16)<1.2 and loud['input_tp']<=-.7
    stamp=dict(file=filename.name,sha256=sha(filename),frames=int(v['nb_frames']),bytes=filename.stat().st_size,
              video={k:v[k] for k in ('codec_name','width','height','duration','avg_frame_rate','pix_fmt','bit_rate')},
              audio={k:a[k] for k in ('codec_name','channels','duration','bit_rate','sample_rate')},
              audio_language=a['tags']['language'],loudness_lufs=loud['input_i'],true_peak_dbtp=loud['input_tp'],
              integrated_range_lu=loud['input_lra'],detected_black_or_silence=bad,faststart=True,
              subtitles='Burned into the video, SRT and WebVTT sidecars included.',captions_sha256=sha(filename.with_suffix('.srt')))
    print(lang,stamp['frames'],stamp['audio_language'],loud['input_i'],loud['input_tp'],bad,flush=True)
    (D/('QA-'+lang+'.json')).write_text(json.dumps(stamp,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sheet(lang):
    target=D/('encoded-'+lang)
    target.mkdir(exist_ok=True)
    out=Image.new('RGB',(1260,360*((len(frames['scenes'])+1)//2)),'#dde4df')
    for i,scene in enumerate(frames['scenes']):
        t0=scene['start']
        c=scene[lang][-1]
        t=c['end']-.62
        p=target/(str(i)+'.png')
        capture(['ffmpeg','-loglevel','error','-y','-ss',str(t),'-i',str(dest(lang)),'-frames:v','1',str(p)])
        im=Image.open(p).convert('RGB');im.thumbnail((622,351))
        out.paste(im,(4+(i%2)*630,4+(i//2)*360))
    out.save(target/'sheet.jpg',quality=93)
if __name__=='__main__':
    for op in sys.argv[1:]:
        assert op in ('caption','video','qa','sheet')
        import os
        langlist=os.environ.get('FILM_LANG','en es').split()
        for lang in langlist:
            assert lang in ('en','es')
            globals()[op](lang)
