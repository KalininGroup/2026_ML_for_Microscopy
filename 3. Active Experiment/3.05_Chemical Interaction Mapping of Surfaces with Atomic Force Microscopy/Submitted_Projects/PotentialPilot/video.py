"""Render the narrated demo with native data and embedded open captions."""
import csv,math,os,time,wave,subprocess,textwrap,re,html
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from benchmark import OUT,local

print(os.getpid(),time.ctime(),flush=True)
fps=12
navy='#142B46'
teal='#00786B'
orange='#BF4F25'
blue='#446CAB'
titles=['PotentialPilot','A frequency map above the molecule','Fast reads carry the previous point','Read before feedback settles',
        'Scan coarsely, then fill in the detail','Revisit a patch to measure drift','Same time. Less smearing.','Drift correction under stress','PotentialPilot   /   Reproducible FM-AFM']
trace=[r for r in csv.DictReader(open(OUT/'clean_2026_60_pilot.csv')) if float(r['z_A'])==0]
data=np.load(OUT/'clean_2026_60_pilot.npz')
field=local(data['u'],data['f'])[...,0]
fig=Figure(figsize=(5,4.5),dpi=110,layout='constrained')
canvas=FigureCanvasAgg(fig)
ax=fig.add_subplot(projection='3d')
xy=np.meshgrid(.6+.4*np.arange(48),.6+.4*np.arange(48))
ax.plot_surface(*xy,field,cmap='magma',linewidth=0,antialiased=True)
from matplotlib import rcParams
rcParams.update({'font.family':'Arial','mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic'})
ax.set(xlabel=r'$x$ (Å)',ylabel=r'$y$ (Å)',zlim=(-80,5))
@lru_cache(None)
def font(size,bold=False,italic=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('arialbi.ttf' if bold and italic else 'arialbd.ttf' if bold else 'ariali.ttf' if italic else 'arial.ttf'),size)
var=re.compile(r'(?<![A-Za-z])(?:Δf|v[xyz]|[xyzWUFI])(?![A-Za-z])')
def pieces(text):
    j=0
    for match in var.finditer(text):
        if j<match.start(): yield text[j:match.start()],False
        if match.group()=="Δf":
            yield "Δ",False
            yield "f",True
        else:
            yield match.group(),True
        j=match.end()
    if j<len(text): yield text[j:],False
def ink(draw,xy,text,size,bold=False,color='black',center=False):
    assert color in ('black','#000000'),(text,color)
    runs=[(t,font(size,bold,it)) for t,it in pieces(text)]
    x,y=xy
    total=sum(f.getlength(t) for t,f in runs)
    if center: x-=total/2
    assert 0<=x and x+total<1278,text
    for t,f in runs:
        draw.text((x,y),t,font=f,fill=color,anchor='lt')
        x+=f.getlength(t)
def srt_text(s):
    return ''.join('<i>'+html.escape(t)+'</i>' if it else html.escape(t) for t,it in pieces(s))

def stamp(t):
    ms=round(t*1000)
    return f'00:{ms//60000:02}:{ms//1000%60:02},{ms%1000:03}'
assets=Path('artifacts')
work=Path(os.environ.get('PITCH_WORK','_tmp/afm-black-B'))
pictures={}
for name in ['maps','time','trace','stress','schematic']:
    figure = {'maps':'energy','time':'budget','stress':'stress','schematic':'schematic'}.get(name)
    picture=Image.open((work/'paper'/(figure+'.png')) if figure else (work/(name+'.png'))).convert('RGB')
    picture.thumbnail((1190,436))
    pictures[name]=picture
frames=[]
audio=bytearray()
captions=[]
for i,words in enumerate((work/'narration.txt').read_text(encoding='utf-8').splitlines()):
    with wave.open(str(work/f'voice{i}.wav')) as w:
        rate=w.getframerate()
        assert w.getsampwidth()==2 and w.getnchannels()==1
        count=math.ceil((w.getnframes()/rate+.48)*fps)
        frames.append(count)
        audio+=w.readframes(w.getnframes())
        audio+=bytes(2*round(sum(frames)*rate/fps)-len(audio))
    chunks=textwrap.wrap(words,92,break_long_words=False)
    t=sum(frames[:-1])/fps
    for chunk in chunks:
        end=t+count/fps*(len(chunk)+1)/sum(len(s)+1 for s in chunks)
        captions.append((t,end,chunk))
        t=end
with wave.open(str(work/'speech.wav'),'wb') as w:
    w.setparams((1,2,rate,0,'NONE',''))
    w.writeframes(audio)
(work/'PotentialPilot.srt').write_text(''.join(f'{i+1}\n{stamp(a)} --> {stamp(b)}\n{srt_text(s)}\n\n' for i,(a,b,s) in enumerate(captions)),encoding='utf8')
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(fps),'-i','-','-i',str(work/'speech.wav'),'-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart',str(work/'PotentialPilot.mp4')],stdin=subprocess.PIPE)

from PIL import ImageEnhance
from cinema_3d import scene as render_3d, spotlight, pulse
from matplotlib import colormaps
import h5py
from plant import DATA

# Native plots use real stored simulated outcomes, not generated mock maps.
def energy(name):
    f=np.load(OUT/name)
    return local(f['u'],f['f'])[...,0]
arr={k:energy(v) for k,v in {
'fast':'clean_2026_60_fast_raw.npz','pilot':'clean_2026_60_pilot.npz',
'phase':'clean_2026_60_fast_grid.npz','stress_r':'severe_2031_120_raster.npz','stress_p':'severe_2031_120_pilot.npz'}.items()}
refcache=np.load(OUT/'targets.npz')
arr['ref']=local(refcache['u'],refcache['f'])[...,0]
with h5py.File(DATA,'r') as h:
    zplane=np.asarray(h['FrequencyShift'][:,:,0])
def colour(a,mode='magma',lo=-80,hi=4,wh=(300,300)):
    p=np.asarray(colormaps[mode](np.clip((a-lo)/(hi-lo),0,1))[...,:3]*255,dtype=np.uint8)
    return Image.fromarray(p,'RGB').resize(wh,Image.Resampling.BILINEAR)
maps={k:colour(a,wh=(340,340)) for k,a in arr.items()}
raw=colour(zplane,'cividis',float(zplane.min()),float(zplane.max()),(356,356))
ghost=Image.blend(Image.new('RGB',(443,363),'white'),raw.resize((443,363)),.21)
schem=Image.open(work/'paper/schematic.png').convert('RGB')
schem.thumbnail((1176,427),Image.Resampling.LANCZOS)
fulltrace=list(csv.DictReader(open(OUT/'clean_2026_60_pilot.csv',encoding='utf8')))
tr=fulltrace[190:265]
vals={k:np.array([float(v[k]) for v in tr]) for k in ('drive_Hz','phase_rad','estimated_Hz','x_A','y_A','t_s')}
tt=vals['t_s']-vals['t_s'][0]
respath=work/'replay-residuals.npy'
errs=np.load(respath)[:,0] if respath.exists() else None

def smooth(x):
    x=max(0,min(1,x))
    return x*x*(3-2*x)
def text(d,x,y,s,size=27,c=navy,b=False):
    ink(d,(x,y),s,size,b,'#000000')
def arrow2(d,a,b,c=navy,w=2):
    d.line([a,b],fill=c,width=w)
    vx,vy=b[0]-a[0],b[1]-a[1]
    n=max(1,math.hypot(vx,vy)); vx/=n;vy/=n
    d.polygon([b,(b[0]-9*vx-4*vy,b[1]-9*vy+4*vx),(b[0]-9*vx+4*vy,b[1]-9*vy-4*vx)],fill=c)
def note(d,x,y,s,c=navy):
    text(d,x,y,s,20,c)
def pts(a,x,y,w,h,lo=None,hi=None,xs=None):
    lo=float(np.min(a)) if lo is None else lo; hi=float(np.max(a)) if hi is None else hi
    return [(x+w*(i/max(1,len(a)-1) if xs is None else (xs[i]-xs[0])/(xs[-1]-xs[0])),y+h*(1-(v-lo)/max(1e-9,hi-lo))) for i,v in enumerate(a)]
def curve(d,a,x,y,w,h,c,n=1,lo=None,hi=None,width=3,xs=None):
    p=pts(a,x,y,w,h,lo,hi,xs)
    k=max(2,min(len(p),int(len(p)*n)))
    d.line(p[:k],fill=c,width=width)
    return p[k-1]
def boxplot(d,x,y,w,h):
    d.line([(x,y),(x,y+h),(x+w,y+h)],fill='#303030',width=2)
    for m in (1,2,3):
        yy=y+m*h/4
        d.line([(x,yy),(x+w,yy)],fill='#E9ECEE')
def ticklabel(d,x,y,w,h,tx,ty,ylabel=None,xlabel=None,dp=2):
    for pos,label in tx:
        a=x+w*pos
        d.line((a,y+h,a,y+h+5),fill='#333333',width=1)
        note(d,a-12,y+h+8,label)
    for pos,value in ty:
        b=y+h*(1-pos)
        d.line((x-4,b,x,b),fill='#333333',width=1)
        text(d,x-51,b-8,f'{value:.{dp}f}',16)
    if ylabel: text(d,x-11,y-31,ylabel,19)
    if xlabel: text(d,x+w/2-22,y+h+34,xlabel,19)
def mutetile(im,f):
    return Image.blend(im,Image.new('RGB',im.size,'white'),.48*(1-f))
def imageat(cv,im,x,y,w=None,h=None):
    if w is not None: im=im.resize((w,h),Image.Resampling.BILINEAR)
    cv.paste(im,(x,y))
def pan(cv,im,f):
    # Keep the complete illustration in-frame while adding a quiet push.
    factor=.945+.055*smooth(f)
    size=tuple(max(1,round(v*factor)) for v in im.size)
    obj=im.resize(size,Image.Resampling.BILINEAR)
    x=(1280-obj.width)//2;y=154+(426-obj.height)//2
    cv.paste(obj,(x,y))
    return x,y,obj.width,obj.height
def region(cv,b,alpha=80):
    d=ImageDraw.Draw(cv,'RGBA'); d.ellipse(b,outline=(0,120,107,alpha),width=3)

titles=['How do you feel the shape of a single molecule?','Map the interaction without touching',
        'The frequency readout lags','Estimate the settled frequency',
        'Spend samples where the signal changes','Revisit, register, reconstruct',
        'Same time. Less smearing.','What changes when the scan drifts?','What we verified']
sections=[('Problem',0),('Method',3),('Results',6),('Validation',8)]
start=time.time()
lo=min(vals['drive_Hz'].min(),vals['estimated_Hz'].min())
hi=max(vals['drive_Hz'].max(),vals['estimated_Hz'].max())
for i,count in enumerate(frames):
    for j in range(count):
        idx=sum(frames[:i])+j
        f=j/max(1,count-1)
        sec=j/fps
        cv=Image.new('RGB',(1280,720),'white')
        d=ImageDraw.Draw(cv)
        text(d,63,34,'PotentialPilot',25,teal,True)
        text(d,1088,38,'Microscopy Hackathon 3',15,navy)
        text(d,63,77,titles[i],44,navy,True)
        if i==0:
            a,b=render_3d(cv,f,i)
            text(d,886,204,'A vibrating tip',32,navy,True)
            note(d,887,261,'Above a single molecule')
            note(d,887,295,'on a gold surface.')
            if f>.30:
                arrow2(d,(888,331),(int(a[0])+12,int(a[1])+6),navy)
            if f>.63:
                note(d,887,396,'A tiny gap separates them.')
            note(d,65,555,'3D scene · stylized geometry · motion slowed for illustration')
        elif i==1:
            # Lift a plane away from the stack into the experimentally measured 2-D slice.
            im=schem.copy(); im.thumbnail((768,394))
            imageat(cv,im,53,190)
            f2=smooth((f-.20)/.27)
            px=915-int(88*(1-f2));py=191+int(35*(1-f2))
            imageat(cv,mutetile(raw,f2),px,py,289,289)
            arrow2(d,(792,335),(px-12,335),teal,3)
            if f>.37:
                note(d,px,498,'Measured '+chr(916)+'f at z = 0 Å')
                note(d,px,528,'28.5 kHz resonance · 40 pm amplitude')
        elif i==2:
            imageat(cv,raw,68,174,370,370)
            progress=.045+.955*smooth(f/.84)
            k=min(len(tr)-1,max(0,int(progress*(len(tr)-1))))
            xx=68+370*vals['x_A'][k]/20;yy=174+370*vals['y_A'][k]/20
            d.ellipse((xx-8,yy-8,xx+8,yy+8),outline='white',fill=orange,width=2)
            bx,by,bw,bh=571,215,601,224
            low=math.floor(lo*4)/4; high=math.ceil(hi*4)/4
            boxplot(d,bx,by,bw,bh)
            ticklabel(d,bx,by,bw,bh,[(0,'0'),(.5,f'{tt[-1]/2:.2f}'),(1,f'{tt[-1]:.2f}')],[(0,low),(.5,(low+high)/2),(1,high)],'Δf (Hz)','t (s)')
            q=curve(d,vals['drive_Hz'],bx,by,bw,bh,orange,progress,low,high,xs=tt)
            p=curve(d,vals['estimated_Hz'],bx,by,bw,bh,teal,progress,low,high,xs=tt)
            d.line([(q[0],by),(q[0],by+bh)],fill='#B9C4C8')
            d.ellipse((q[0]-3,q[1]-3,q[0]+3,q[1]+3),fill=orange)
            d.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=teal)
            d.line((661,162,690,162),fill=orange,width=3);note(d,697,152,'PLL drive')
            d.line((831,162,860,162),fill=teal,width=3);note(d,867,152,'Phase-based estimate')
            note(d,570,519,'Same cursor links the tip and the readouts.')
            if f>.59:
                note(d,570,550,'A quick pass carries earlier readings into later pixels.')
        elif i==3:
            progress=.12+.88*smooth(f/.72)
            for a,y,name,col in [(vals['drive_Hz'],187,'Drive (Hz)',orange),(vals['phase_rad'],325,'Phase (rad)',blue)]:
                note(d,67,y-31,name,col)
                boxplot(d,67,y,278,68);curve(d,a,67,y,278,68,col,progress,width=2,xs=tt)
                text(d,178,y+73,'t (s)',16)
                arrow2(d,(361,y+39),(474,280),navy)
            d.rounded_rectangle((482,231,706,332),radius=8,outline='#4B4B4B',width=2,fill='#EFEFEF')
            text(d,504,254,'Kalman',32,navy,False);note(d,504,291,'observer')
            arrow2(d,(714,280),(794,280),teal,2)
            note(d,811,176,'Estimated Δf (Hz)')
            boxplot(d,811,214,374,115);curve(d,vals['estimated_Hz'],811,214,374,115,teal,progress,xs=tt)
            text(d,988,337,'t (s)',17)
            if f>.38:
                for k,(key,label) in enumerate([('fast','Fast raster'),('phase','Phase grid'),('ref','Reference')]):
                    if f>.38+.14*k:
                        x=419+k*222
                        imageat(cv,maps[key],x,389,147,147);note(d,x,546,label)
                note(d,65,538,'54.72 s in both scans')
                note(d,65,560,'Local RMSE 2.173 → 0.541 meV')
        elif i==4:
            imageat(cv,ghost,72,176)
            n=max(1,int(len(trace)*smooth(f/.92)))
            for row in trace[:n]:
                act=row['action']
                if act not in ('coarse','refine','gold'): continue
                x=72+443*float(row['x_A'])/20;y=176+363*float(row['y_A'])/20
                c={'coarse':blue,'refine':orange,'gold':teal}[act]
                if act=='gold':
                    d.rectangle((x-5,y-5,x+5,y+5),fill=c,outline='white')
                elif act=='refine':
                    d.polygon([(x,y-4),(x+4,y),(x,y+4),(x-4,y)],fill=c)
                else: d.ellipse((x-3,y-3,x+3,y+3),fill=c)
            tv=trace[n-1]
            text(d,608,204,'Check noise before scanning',30,navy,True)
            note(d,608,254,'0.252 s probe → 12 ms dwell in this clean replay.')
            for k,(s,c,m) in enumerate([('Au reference corners',teal,'■'),('Coarse grid',blue,'●'),('Added points at strong changes',orange,'◆')]):
                if f>.10+.16*k:
                    note(d,608,313+k*48,m+'  '+s,c)
            note(d,608,505,f"Recorded command time: {float(tv['t_s']):.2f} s")
        elif i==5:
            # Explicitly illustrative diagrams, separate from measured reconstruction.
            imageat(cv,maps['pilot'],68,167,382,382)
            note(d,68,564,'Reconstructed local energy, z = 0 Å')
            if f<.53:
                text(d,535,171,'Register the return scan',30,navy,True)
                shift=39*(1-smooth((f-.09)/.29))
                for a in range(7):
                    for b in range(7):
                        x=651+32*a;y=248+32*b
                        d.ellipse((x+shift-3,y-.55*shift-3,x+shift+3,y-.55*shift+3),fill='#B8C8CA')
                        d.ellipse((x-3,y-3,x+3,y+3),fill=teal)
                note(d,535,509,'7 × 7 revisit estimates drift in x, y and z')
            else:
                text(d,535,171,'Compare the nearby shape',30,navy,True)
                zz=np.linspace(0,6,120); U=-np.exp(-zz/1.12)+.12*zz-.36
                tang=np.interp(4,zz,U)+(np.exp(-4/1.12)/1.12+.12)*(zz-4)
                s=smooth((f-.58)/.34)
                UU=U-s*tang
                boxplot(d,570,241,586,210)
                curve(d,tang*(1-s),570,241,586,210,'#9D6A50',1,-1.6,.75,width=2)
                curve(d,UU,570,241,586,210,teal,1,-1.6,.75)
                x=570+586*4/6
                d.line([(x,241),(x,451)],fill='#B7B7B7')
                note(d,x-25,465,'4 Å')
                text(d,570,216,'Energy (schematic)',18)
                text(d,1105,465,'z (Å)',18)
                note(d,570,505,'Subtract the tangent to get local energy W(z).')
            note(d,535,547,'Illustration; not a measured trajectory or curve.')
        elif i==6:
            # A slider over a pixel-registered pair from the same time checkpoint.
            px,py,w,h=165,169,366,366
            first=maps['fast'].resize((w,h)); second=maps['pilot'].resize((w,h))
            cv.paste(first,(px,py))
            wipe=int(w*smooth((f-.18)/.51))
            if wipe: cv.paste(second.crop((0,0,wipe,h)),(px,py))
            if 0<wipe<w:
                x=px+wipe;d.line([(x,py),(x,py+h)],fill='white',width=3)
                d.ellipse((x-11,py+h/2-11,x+11,py+h/2+11),fill='white')
            note(d,127,553,'Same coordinates and colour scale',navy)
            text(d,671,219,'54.72 s',66,teal,True)
            note(d,673,295,'Same simulated time')
            if f>.33:
                text(d,671,357,'2.173 → 0.514 meV',42,navy,True)
                note(d,673,422,'Local error · 76.3% lower',teal)
                note(d,673,470,'Fast raster → PotentialPilot')
            if f>.72:
                note(d,673,520,'Separate clean test: 27.07 s vs 155.16 s')
                note(d,673,550,'5.7× shorter simulated acquisition; less error.',teal)
        elif i==7:
            for k,(key,label) in enumerate([('stress_r','Slow raster'),('stress_p','PotentialPilot')]):
                x=93+372*k
                imageat(cv,mutetile(maps[key],smooth((f-.12*k)/.22)),x,196,304,304)
                note(d,x,155,label,c=orange if k==0 else teal)
            text(d,837,196,'Severe stress',31,navy,True)
            note(d,837,254,'One replay field shown (seed 2031).')
            if f>.27:
                note(d,837,308,'Five-seed means:')
                text(d,837,349,'2.132 → 1.209 meV',32,teal,True)
            if f>.55:
                note(d,837,407,'Without registration: 2.214 meV')
                note(d,93,551,'Separate fixed-dwell run: 0.958 meV, 9,439 commands vs 4,541 adaptive.')
            note(d,837,475,'Same cap, different actual times.')
        else:
            # A single validation result plus the next experiment; a near-zero line adds no reading value here.
            text(d,67,155,'What the simulation checks',33,navy,True)
            imageat(cv,maps['pilot'],68,217,270,270)
            text(d,375,224,'4,364 commands replayed',32,navy,True)
            note(d,375,275,'Against TipVoxel RK45')
            note(d,375,312,'Maximum drive difference: 0.052 microhertz')
            d.line((757,169,757,465),fill='#DDD',width=1)
            if f>.20:
                text(d,795,155,'What still needs a microscope',27,navy,True)
                note(d,795,224,'Same-time instrument comparison')
                note(d,795,265,'Include lateral travel and flyback')
                note(d,795,306,'Repeat on independently acquired fields')
            note(d,375,374,'One experimental input field.')
            note(d,375,411,'This validates the simulator replay,')
            note(d,375,442,'not instrument speed.')
            if f>.32:
                note(d,67,517,'Data: Dogan et al. (2026) · doi.org/10.5281/zenodo.25105350')
                note(d,67,543,'TipVoxel 1.1 · Sader & Jarvis (2004) · Miyata & Fukuma (2018)')
                note(d,67,568,'Personal CosyVoice narration')
        # Soft local focus follows the narration; restore full contrast for final comparisons.
        if i==1:
            spotlight(cv,(49,154,1221,551),[(px-6,py-6,px+297,py+297)],.68*pulse(f,.34,.98,.12))
        elif i==2:
            spotlight(cv,(68,215,1172,439),[(62,172,444,548),(max(569,int(q[0])-145),213,min(1176,int(q[0])+33),441)],.54*pulse(f,.40,.96,.13))
        elif i==3:
            if .19<f<.48:
                spotlight(cv,(62,169,1189,371),[(469,221,716,342)],.54*pulse(f,.18,.55,.09))
            elif f>.64:
                spotlight(cv,(407,381,1162,541),[(631,384,793,541)],.56*pulse(f,.63,.99,.11))
        elif i==4:
            spotlight(cv,(72,176,515,539),[(208,261,421,448)],.57*pulse(f,.61,.97,.10))
        elif i==5:
            spotlight(cv,(62,170,1182,554),[(528,154,1190,535)],.37*pulse(f,.18,.55,.13)+.40*pulse(f,.57,.99,.12))
        elif i==6:
            spotlight(cv,(124,169,1200,549),[(650,205,1196,493)],.36*pulse(f,.68,.99,.08))
        elif i==7:
            spotlight(cv,(84,183,1197,508),[(824,192,1200,488)],.37*pulse(f,.58,.97,.10))
        # Chapter progress is kept above the gray subtitle well.
        main=sum(frames)
        for label,ii in sections:
            x=64+int(1139*sum(frames[:ii])/main)
            d.line((x,604,x,609),fill=teal,width=2)
            text(d,x+4,594,label,12,navy)
        d.rectangle((0,611,1280,720),fill='#EFEFF1')
        d.rectangle((0,608,int(1280*(idx+1)/main),610),fill=teal)
        cap=next(s for a,b,s in captions if a<=idx/fps+1e-6<b)
        for k,line in enumerate(textwrap.wrap(cap,65)):
            ink(d,(640,640+k*35 if len(textwrap.wrap(cap,65))>1 else 655),line,28,center=True)
        if j in (count//4, count*3//4):
            cv.resize((640,360),Image.Resampling.LANCZOS).save(work/f'qa-video-{i+1}-{j}.png')
        proc.stdin.write(cv.tobytes())
    print('scene',i+1,'rendered',round(time.time()-start,2),flush=True)
proc.stdin.close()
assert proc.wait()==0
