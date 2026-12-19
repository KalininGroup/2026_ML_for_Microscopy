"""Build the localized animation masters from the same registered evidence.
Francisco Angulo de Lafuente / Agnuxo1Lab · original code MIT.
"""
from pathlib import Path
import json,shutil,html,os,math,csv,hashlib
from PIL import ImageFont
W=Path(__file__).resolve().parents[1]
import sys
LANG=sys.argv[1] if len(sys.argv)>1 else 'en'
assert LANG in ('en','es')
F=W/'artifacts'/('master-'+LANG)
AUDIO=W/'film'
RES=Path(os.environ.get('ATOM_STUDY_RESULTS',W/'results'))
E=Path(os.environ.get('ATOM_STUDY_EXTRA',W/'extra'))
D=F/'assets'
D.mkdir(exist_ok=True,parents=True)
(D/'fonts').mkdir(exist_ok=True)
(F/'compositions').mkdir(exist_ok=True)
T=json.loads((AUDIO/'timing.json').read_text(encoding='utf-8-sig'))
MEDIA=W/'media';PLATES=MEDIA/'documentary';TYPE=MEDIA/'fonts'
def obj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
a=obj(RES/'test/analysis.json')
from PIL import Image
plate=obj(PLATES/'plates.json')
def tr(en,es):
    return en if LANG=='en' else es
def num(n,places=0):
    v=f'{n:,.{places}f}'
    if LANG=='es':v=v.replace(',',' ').replace('.',',')
    return v
shutil.copyfile(AUDIO/'assets/gsap.min.js',D/'gsap.min.js')
for name in ['IBMPlexMono-Medium.ttf','SourceSerif4-400.ttf','SourceSerif4-600.ttf','SourceSans3-400.ttf','SourceSans3-600.ttf','SourceSans3-700.ttf']:
    shutil.copyfile(TYPE/name,D/'fonts'/name)
assert hashlib.sha256((D/'gsap.min.js').read_bytes()).hexdigest()=='92bb9a96476f983d212a2bc4f54c889039c1696dd4461d40a736860938570fbb'
dark='#061219';ink='#08191f';cream='#f8f3e7';light='#89eadb'
gold='#ffda8b';faint='#c7d7da';line='#416069'
ff={'sans':('LabSans','SourceSans3-400.ttf',400),'medium':('LabSans','SourceSans3-600.ttf',600),
    'bold':('LabSans','SourceSans3-700.ttf',700),'serif':('LabRoman','SourceSerif4-600.ttf',600),
    'book':('LabRoman','SourceSerif4-400.ttf',400),'mono':('IBM','IBMPlexMono-Medium.ttf',500)}
fonts=''.join(f'@font-face{{font-family:{family};src:url("assets/fonts/{name}") format("truetype");font-weight:{wt};font-style:normal;font-display:block}}' for family,name,wt in ff.values())
basecss='html,body{margin:0;padding:0;width:1920px;height:1080px;overflow:hidden;background:#061219}#root{position:absolute;inset:0;box-sizing:border-box} .clip{position:absolute;inset:0}'
hosts=[];report=[]
def xx(v):return f'{v:.8f}'.rstrip('0').rstrip('.')
class Scene:
    def __init__(self,index,section,source='sim',base=True):
        self.t=T['scenes'][index]
        self.tag=self.t['tag']
        self.d=self.t['duration']
        self.index=index
        self.fg=cream
        self.bg=dark
        self.vars=[];self.el=[];self.tweens=[]
        self.source=source
        self.section=section
        self.voice=self.t[LANG]
        if base:
            self.panel('depth',0,0,1920,1080,'background:radial-gradient(ellipse at 70% 41%,#0f2c33,transparent 71%),linear-gradient(115deg,#061219 25%,#07191f 68%,#031119)')
    def beat(self,i,lead=0):
        return max(0,self.voice[i]['start']-self.t['start']+lead)
    def panel(self,k,x,y,w,h,style,at=None,d=.65):
        self.el.append(f'<div id="{self.key(k)}" data-layout-allow-overlap style="position:absolute;box-sizing:border-box;left:{x}px;top:{y}px;width:{w}px;height:{h}px;{style}"></div>')
        self.show(k,at,'fade',d)
    def group(self,k,x,y,w,h,clip=False):
        mark='data-layout-allow-overflow' if k=='lens' else ''
        self.el.append(f'<div id="{self.key(k)}" {mark} data-layout-allow-overlap style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;overflow:{"hidden" if clip else "visible"}">')
    def ungroup(self):
        self.el.append('</div>')
    def picture(self,k,name,x,y,w,at=None,d=.65):
        if name.startswith('screen'):
            src='assets/'+name+'.jpg';path=W/'presentation/viewer'/(name+'.jpg')
            wh=Image.open(path).size
        else:
            src='assets/'+name+'.png';path=PLATES/(name+'.png')
            wh=plate['plates'][name]
        h=wh[1]*w/wh[0]
        if not (F/src).exists() or (F/src).read_bytes()!=path.read_bytes():shutil.copyfile(path,F/src)
        key=self.key(k)
        self.var(k,'string',src)
        self.el.append(f'<img id="{key}" src="{src}" alt="{name}" data-var-src="{key}" width="{round(w)}" height="{round(h)}" data-layout-allow-overlap style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px">')
        self.show(k,at,'fade',d)
    def capture(self,k,n,x,y,w,h,dx,dy,iw,when=None,fade=.55):
        name=f'screen{n}.jpg'
        shutil.copyfile(W/'presentation/viewer'/name,D/name)
        self.panel(k,x,y,w,h,f'background-image:url(assets/{name});background-size:{iw}px auto;background-position:{dx}px {dy}px;background-repeat:no-repeat',when,fade)
    def ring(self,k,u,v,r,at=None,pen=4):
        self.panel(k,u-r,v-r,2*r,2*r,f'border-radius:50%;border:{pen}px solid {gold};box-shadow:0 0 0 2px #08161dde,inset 0 0 0 2px #08161dbb',at)
    def plus(self,k,x,y,r,t):
        self.group(k,x-r,y-r,2*r,2*r)
        for key,b,c in [('back',10,'#071219'),('ink',5,'#fff')]:
            self.panel(k+key+'h',0,r-b/2,r*2,b,'background:'+c)
            self.panel(k+key+'v',r-b/2,0,b,r*2,'background:'+c)
        self.ungroup()
        self.show(k,t,'fade',.46)
    def footer(self):
        self.panel('caption-field',0,841,1920,239,'background:linear-gradient(180deg,transparent 0%,rgba(4,14,20,.96) 8%,#040e14 98%)')
        self.word('credit',194,992,'Francisco Angulo de Lafuente   ·   Agnuxo1Lab',27,'medium',faint)
        source={'wei':'J. Wei et al.   ·   CC BY 4.0','sim':'H. Eliasson   ·   ParticleLocSeg   ·   CC BY 4.0',
                'both':'H. Eliasson   /   J. Wei et al.   ·   CC BY 4.0',
                'study':tr('CPU replay   /   Agnuxo1Lab','Reproducción en CPU   /   Agnuxo1Lab'),
                'close':'J. Wei et al.   ·   CC BY 4.0    /    '+tr('Voice','Voz')+'   Kokoro'}[self.source]
        self.word('source',1726,992,source,25,'sans',faint,'r')
        # A continuous playhead gives the viewer time to read the denser comparisons.
        self.box('bed',194,975,1532,2,'#163238')
        self.box('playhead',194,975,1532,2,'#43867e')
        frac=self.t['start']/T['duration']
        self.tween('playhead',0,self.d,f'scaleX:{frac},transformOrigin:"0% 50%"',f'scaleX:{frac+self.d/T["duration"]}','none')
        if self.section:
            self.word('index',194,68,self.section,28,'mono',light)
            self.word('name',1726,68,'MIC HACKATHON 3     /     1.18',27,'mono',faint,'r')
    def key(self,key):return self.tag+'-'+key
    def var(self,k,kind,default):
        self.vars.append(dict(id=self.key(k),type=kind,label=k.replace('-',' ').title(),default=default))
    def tween(self,key,t,d,p,q,ease='power2.out'):
        assert t>=0 and t+d<=self.d+.001,(self.tag,key,t,d,self.d)
        self.tweens.append('tl.fromTo("#'+self.key(key)+'",{'+p+'},{'+q+',duration:'+xx(d)+',ease:"'+ease+'"},'+xx(t)+');')
    def show(self,k,t,kind='up',duration=.48):
        if t is None:return
        if kind=='bar':
            self.tween(k,t,duration,'scaleX:0,transformOrigin:"0% 50%"','scaleX:1')
        elif kind=='fade':self.tween(k,t,duration,'opacity:0','opacity:1')
        elif kind=='up':self.tween(k,t,duration,'opacity:0,y:9','opacity:1,y:0')
    def word(self,k,x,y,content,z=36,font='sans',color=None,anchor='l',at=None,limit=None):
        bx=self.key(k);color=color or self.fg;z=max(z,28)
        family,fn,wt=ff[font]
        shape=ImageFont.truetype(str(TYPE/fn),z);length=shape.getlength(content)
        start=x-length*{'l':0,'r':1,'c':.5}[anchor]
        if start<183 or start+length>1737 or (limit is not None and length>limit):
            raise ValueError([self.tag,k,round(start),round(length),limit,content])
        report.append([self.tag,k,round(start),y,round(length),z,content])
        self.var(k,'string',content)
        align={'l':f'left:{x}px','r':f'right:{1920-x}px','c':f'left:{x-150}px;width:300px;text-align:center'}[anchor]
        self.el.append(f'<div id="{bx}" data-var-text="{bx}" style="position:absolute;{align};top:{y}px;color:{color};font:{wt} {z}px/1.14 {family};white-space:nowrap;letter-spacing:0">{html.escape(content)}</div>')
        self.show(k,at,'fade',.63)
    def box(self,k,x,y,w,h,c,at=None,delay=.5):
        self.el.append(f'<div id="{self.key(k)}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{c}"></div>')
        self.show(k,at,'bar',delay)
    def end(self):
        self.footer()
        tag=self.tag
        var=html.escape(json.dumps(self.vars,ensure_ascii=False,separators=(',',':')),quote=True)
        layout='\n'.join(self.el);tweens='\n'.join(self.tweens)
        root=f'<div id="root" data-composition-id="{tag}" data-width="1920" data-height="1080" data-composition-variables="{var}">'
        src=('<template>\n<style>#root{position:absolute;inset:0;background:'+self.bg+';overflow:hidden;}</style>\n'+root+'\n'+layout+
             '\n</div>\n<script>\nconst tl=gsap.timeline({paused:true});\n'+tweens+
             '\nwindow.__timelines["'+tag+'"]=tl;\n</script>\n</template>\n')
        (F/'compositions'/(tag+'.html')).write_text(src,encoding='utf-8',newline='\n')
        hosts.append(f'<div id="{tag}" class="clip" data-composition-id="{tag}" data-composition-src="compositions/{tag}.html" data-start="{xx(self.t["start"])}" data-duration="{xx(self.d)}" data-width="1920" data-height="1080" data-track-index="1" data-track-kind="graphics"></div>')

def registered(x,after=False):
    a=plate['focus']
    u,v=a['fullHD']
    x.group('lens',0,0,1920,1080)
    x.picture('lattice','restore' if after else 'crystal',0,0,1920)
    x.panel('bar-edge',1430,750,a['bar']+4,10,'background:#08191f')
    x.box('calibration',1432,752,a['bar'],6,cream)
    x.ring('reference',u,v,63,1.3 if after else 2.8)
    x.ungroup()
    # The raw field, reference overlay and scale bar move as a single registered plane.
    x.tween('lens',0,x.d,('scale:1.074' if after else 'scale:1')+',transformOrigin:"71.56% 41.68%"','scale:1' if after else 'scale:1.074','none')
    x.panel('curtain',0,0,1920,1080,'background:linear-gradient(90deg,rgba(3,14,20,.99) 0%,rgba(3,14,20,.97) 23%,rgba(3,14,20,.83) 43%,rgba(3,14,20,.18) 68%,rgba(3,14,20,.07)),linear-gradient(0deg,#020b11 8%,transparent 40%,transparent 83%,#020b1166)')
    x.panel('legend-shadow',1482,681,185,59,'background:#031019dc;border-radius:4px')
    x.word('units',1574,690,tr('0.5 nm','0,5 nm'),33,'mono',cream,'c')
def opening():
    x=Scene(0,'','wei',False)
    registered(x)
    x.word('challenge',194,143,'AGNUXO1LAB   /   MIC HACKATHON 3   ·   1.18',29,'mono',light)
    x.box('lead',196,259,92,4,gold,.4,1.35)
    x.word('first',192,299,tr('Can we trust','¿Podemos fiarnos'),tr(118,95),'book',cream,at=.83,limit=895)
    x.word('second',192,431,tr('the atoms?','de los átomos?'),tr(118,95),'book',cream,at=1.38,limit=868)
    x.word('specimen',196,673,tr('Strontium titanate','Titanato de estroncio'),44,'medium',cream,at=3.0)
    x.word('field',196,741,tr('Experimental STEM   ·   Wei 0009','STEM experimental   ·   Wei 0009'),31,'mono',light,at=3.35)
    x.end()
def selection():
    x=Scene(1,tr('SIMULATION    /    IMAGE SELECTION','SIMULACIÓN    /    SELECCIÓN DE IMÁGENES'))
    x.word('title',194,162,tr('Which half?','¿Con qué mitad?'),80,'book',limit=711)
    x.word('n',194,290,tr('4,596 images','4 596 imágenes'),52,'medium',at=.34)
    x.word('scenes',194,369,tr('383 scenes at 12 noise levels','383 escenas y 12 niveles de ruido'),35,'sans',faint,at=.61,limit=695)
    x.word('budget',194,439,tr('Keep 2,298 images','Elegimos 2 298 imágenes'),38,'medium',gold,at=1.64)
    t=x.beat(1,.15)
    x.word('gain',188,503,'+475',129,'serif',light,at=t)
    x.word('quals',194,680,tr('more images with F1 ≥ 0.80','imágenes más con F1 ≥ 0,80'),43,'medium',cream,at=t+.51)
    x.word('comp',194,755,tr('vs. ranking by detector confidence','frente a la confianza del detector'),34,'sans',faint,at=t+.68)
    for i in range(12):
        # One complete ladder, ordered left to right with each row continuing the last.
        u,v=921+204*(i%4),151+204*(i//4)
        x.picture('sample'+str(i),'noise'+str(i),u,v,198,.1+.19*i,.76)
    x.word('illustration',1726,782,tr('One simulated scene at all 12 noise levels','Una misma escena con los 12 niveles de ruido'),30,'sans',faint,'r',2.55)
    x.end()
def result():
    x=Scene(2,tr('SIMULATION    /    FIXED DETECTOR','SIMULACIÓN    /    MISMO DETECTOR'))
    x.word('h',194,133,tr('One detector. 2,298 images per method.','Un detector. 2 298 imágenes por método.'),tr(69,66),'book',limit=1530)
    x.word('guide',194,240,tr('Each mark is one selected image, in score order.','Cada marca es una imagen elegida, ordenada por puntuación.'),34,'sans',faint)
    x.panel('dot',1195,254,17,17,'border-radius:50%;background:'+light)
    x.word('good',1236,237,tr('F1 ≥ 0.80','F1 ≥ 0,80'),32,'medium',light)
    x.panel('diamond',1480,254,16,16,'background:'+gold+';transform:rotate(45deg)')
    x.word('bad',1522,237,tr('F1 < 0.80','F1 < 0,80'),32,'medium',gold)
    # The displayed right-hand ordering is PixelFlow. Plain patches give the same total.
    p=plate['selection']
    for i,(arm,method,xx0,tt) in enumerate([('confidence',tr('Detector confidence','Confianza original'),194,.22),('pixelflow',tr('Patches + PixelFlow','Parches + PixelFlow'),984,x.beat(2,-.92))]):
        k=str(i);x.picture('map'+k,'grid-'+arm,xx0,389,368,tt,.87)
        x.word('model'+k,xx0,312,method,43,'medium',at=tt)
        col=xx0+408
        r=p[arm]
        x.word('kept'+k,col,384,num(r['passed']),82,'serif',light,at=tt+.48)
        x.word('over'+k,col,483,tr('meet the target','cumplen el objetivo'),31,'sans',faint,at=tt+.73,limit=289)
        delay=x.beat(1,.38) if i==0 else x.beat(2,.16)
        x.word('below'+k,col,560,str(r['failed']),82,'serif',gold,at=delay)
        x.word('fail'+k,col,664,tr('below target','por debajo'),32,'sans',faint,at=delay+.3)
    x.box('division',946,327,2,465,line)
    x.word('both',1726,781,tr('Plain patches also kept 4 below target.','Con parches simples también quedaron 4 por debajo.'),28,'sans',faint,'r',x.beat(2,.47))
    x.end()
def neighbours():
    x=Scene(3,tr('SIMULATION    /    AROUND ONE PEAK','SIMULACIÓN    /    ALREDEDOR DE UN PICO'))
    x.word('t',194,130,tr('The pixels around a peak','Los píxeles que rodean un pico'),68,'book',limit=1530)
    x.picture('crop','area',194,264,506)
    r=506*9/59
    x.panel('window',447-r/2,517-r/2,r,r,'border:4px solid '+gold+';box-shadow:0 0 0 2px #061219dd',1.47)
    t=x.beat(1,-.2)
    x.box('bridge',447+r/2,515,777-447-r/2,3,gold,t,.64)
    x.picture('zoom','patch',777,328,378,t+.45,.62)
    for j in range(1,9):
        x.panel('row'+str(j),777,328+42*j-1,378,2,'background:#071d25a6',t+.95)
        x.panel('col'+str(j),777+42*j-1,328,2,378,'background:#071d25a6',t+.95)
    x.panel('outline',777,328,378,378,'border:3px solid '+gold,t+.50)
    x.word('patch',777,740,tr('9 × 9 pixels','9 × 9 píxeles'),31,'mono',gold,at=t+.63)
    t2=x.beat(2,-.32)
    x.word('detail',1215,326,tr('Local patterns','Patrones locales'),47,'medium',light,at=t2,limit=509)
    x.word('measure1',1215,412,tr('Brightness and contrast','Brillo y contraste'),37,'sans',at=t2+.18,limit=507)
    x.word('measure2',1215,464,tr('at increasing distances','a distintas distancias'),37,'sans',at=t2+.35,limit=507)
    x.word('measure3',1215,516,tr('from the centre','del centro'),37,'sans',at=t2+.49)
    for j in range(4):
        b=42*(2*j+1)
        x.panel('rim'+str(j),966-b/2,517-b/2,b,b,'border:3px solid #87efd8;box-shadow:0 0 0 1px #041215aa',t2+.34+.47*j)
    x.word('model',1215,647,tr('Logistic regression','Regresión logística'),35,'medium',gold,at=t2+1.62)
    x.end()
def process():
    x=Scene(4,tr('SIMULATION    /    LOCAL STRUCTURE','SIMULACIÓN    /    ESTRUCTURA LOCAL'))
    x.word('hero',194,125,'PixelFlow',79,'book')
    x.word('tag',1726,166,tr('One step   /   3 thresholds   /   12 descriptors','Un paso   /   3 umbrales   /   12 descriptores'),34,'medium',faint,'r',x.beat(1,-.5))
    x.picture('original','patch',195,325,324)
    for j in range(1,9):
        x.panel('r'+str(j),195,325+36*j-1,324,2,'background:#071d2580')
        x.panel('c'+str(j),195+36*j-1,325,2,324,'background:#071d2580')
    x.panel('nbrs',303,433,108,108,'border:4px solid '+gold+';box-shadow:0 0 0 1px #081519',.6)
    x.panel('cell',339,469,36,36,'border:4px solid '+gold+';box-shadow:0 0 0 1px #081519',1.5)
    x.word('detail',195,681,tr('9 × 9 input','Entrada de 9 × 9'),34,'medium',gold)
    x.box('arrow',542,486,68,3,gold,x.beat(1,-1.2))
    x.panel('head',593,476,21,21,'border-top:3px solid '+gold+';border-right:3px solid '+gold+';transform:rotate(45deg)',x.beat(1,-1.05))
    for j,thr in enumerate(plate['patch']['thresholds']):
        k=str(j);xx0=656+380*j;t=x.beat(1,-.64+j*.95)
        x.picture('mask'+k,'mask'+k,xx0,332,310,t)
        x.word('threshold'+k,xx0,681,tr('Threshold ','Umbral ')+num(thr,2),34,'medium',light,at=t+.20)
    x.word('count',194,771,tr('Four concentric regions per threshold, read from the inner 7 × 7 pixels.','Cuatro regiones por umbral en los 7 × 7 píxeles interiores.'),34,'sans',faint,at=x.beat(2,-.33))
    x.end()

def review():
    x=Scene(5,tr('SIMULATION    /    REVIEWING PEAKS','SIMULACIÓN    /    REVISIÓN DE PICOS'))
    r=plate['review']
    n=r['flagged'];p=r['unmatched']
    x.word('hero',194,143,tr('Where to look first','Por dónde empezar'),75,'book')
    x.word('budget',194,266,tr('Review the lowest-scoring 10%','Revisamos el 10 % con menor puntuación'),42,'medium',gold,at=.48)
    x.word('n',194,343,tr('34,673 of 346,733 detections','34 673 de 346 733 detecciones'),35,'sans',faint,at=1.32)
    for i,(arm,method,delay) in enumerate([('confidence',tr('Detector confidence','Confianza original'),1.8),('patch',tr('Plain patches','Parches simples'),3.12),('pixelflow','PixelFlow',x.beat(1,-.38))]):
        y=426+i*129;k=str(i)
        x.word('model'+k,194,y,method,38,'medium',cream,at=delay)
        x.word('found'+k,918,y,num(p[arm]),40,'mono',light if i==2 else cream,'r',delay+.2)
        x.box('base'+k,194,y+70,724,12,'#233e43',delay)
        x.box('fraction'+k,194,y+70,724*p[arm]/n,12,light if i==2 else '#a7bfc3',delay+.37,1.14)
    t=x.beat(1,.34)
    x.word('precision',1060,295,num(p['pixelflow']/n*100,1)+tr('%',' %'),tr(136,122),'serif',light,at=t,limit=668)
    x.word('of',1068,485,tr('of PixelFlow alerts had','de los avisos de PixelFlow'),41,'medium',cream,at=t+.32)
    x.word('nomatch',1068,541,tr('no matching reference','sin referencia asociada'),41,'medium',cream,at=t+.52,limit=659)
    t2=x.beat(2,-.18)
    x.word('delta',1065,633,'+'+str(p['pixelflow']-p['patch']),72,'serif',gold,at=t2)
    x.word('versus',1068,732,tr('vs. plain patches at the same budget','frente a parches simples con igual cupo'),34,'sans',faint,at=t2+.36,limit=658)
    x.end()
def focus():
    x=Scene(6,tr('EXPERIMENT    /    A SEPARATE FILTER TEST','EXPERIMENTO    /    PRUEBA SEPARADA DEL FILTRO'),'wei')
    f=plate['focus']
    x.word('headline',194,129,tr('One column in the crystal','Una columna del cristal'),65,'book')
    x.word('which',1726,161,tr('Wei 0009   /   Reference 342','Wei 0009   /   Referencia 342'),32,'mono',faint,'r')
    # Both magnified displays have the same location, footprint, scale and transfer curve.
    sx,sy,b=f['close'];gx,gy=f['reference'];side=486
    coord=lambda u,v:((u-sx+.5)*side/b,(v-sy+.5)*side/b)
    for j,key in enumerate(('before','after')):
        left=194+783*j;top=287
        k=str(j);entry=f[key]
        t=.22 if not j else x.beat(1,.42)
        x.picture('micro'+k,'focus'+k,left,top,side,t,.91)
        u,v=coord(gx,gy)
        x.ring('truth'+k,left+u,top+v,21,t+.91,4)
        px,py=coord(*entry['xy'])
        tm=x.beat(2,-.84 if not j else 1.64)
        x.plus('peak'+k,left+px,top+py,15,tm)
        col=left+524
        title=tr('Raw','Original') if not j else tr('Gaussian','Gaussiano')
        x.word('title'+k,col,365,title,39,'medium',at=t+.12,limit=217)
        x.word('sigma'+k,col,423,'σ = '+str(j)+' px',29,'mono',faint,at=t+.24)
        x.word('metric'+k,col,551,num(entry['error'],2),65,'serif',gold if not j else light,at=tm+.16)
        x.word('unit'+k,col,652,tr('pixels','píxeles'),31,'sans',faint,at=tm+.47)
    x.end()
def evidence():
    x=Scene(7,tr('EXPERIMENT    /    GAUSSIAN FILTER','EXPERIMENTO    /    FILTRO GAUSSIANO'),'wei')
    r=plate['all_wei']
    for i in range(9):
        col=i%3;row=i//3
        px=1076+218*col;py=128+217*row
        x.picture('field'+str(i),'wei'+str(i),px,py,211,.13+.14*i,.9)
    x.word('label',1726,792,tr('Selected fields   ·   Individual scales','Campos seleccionados   ·   Escalas distintas'),27,'sans',faint,'r',1.45)
    x.word('n',194,133,tr('94 experimental images','94 imágenes experimentales'),tr(66,56),'book',limit=846)
    x.word('method',194,234,tr('Raw vs. Gaussian   /   σ = 1 px','Original y filtro gaussiano   /   σ = 1 px'),33,'medium',gold,at=.5)
    t=x.beat(1,-.54)
    x.word('cohort',194,340,tr('25,683 sites matched in both','25 683 puntos comunes'),40,'medium',at=t)
    x.word('mean',194,411,tr('Mean position error','Error medio de posición'),35,'sans',faint,at=t+.52)
    e0,e1=r['errors']
    x.word('values',194,467,num(e0,3)+'   →   '+num(e1,3)+' px',58,'medium',cream,at=t+1.23)
    x.word('gain',194,562,'−'+num(r['percent_reduction'],1)+tr('%',' %'),76,'serif',light,at=x.beat(2,-.16))
    t=x.beat(3,-.74)
    x.box('hairline',194,697,764,2,line,t)
    x.word('f1',194,739,tr('Pooled F1','F1 global'),38,'medium',faint,at=t+.18)
    x.word('scores',521,719,num(r['f1'][0],3)+'   →   '+num(r['f1'][1],3),56,'medium',light,at=t+.41)
    x.end()
def viewer():
    x=Scene(8,tr('THE INTERACTIVE VIEWER','EL VISOR INTERACTIVO'),'both')
    x.word('field',194,143,tr('Follow a column','Sigue una columna'),51,'book')
    x.word('rank',976,143,tr('Choose how many to keep','Elige cuántas conservar'),49,'book',limit=751,at=x.beat(1,-1.7))
    x.word('field-id',194,237,tr('Experimental   /   Reference 342','Experimento   /   Referencia 342'),30,'medium',gold)
    x.word('rank-id',976,237,tr('Simulations   /   PixelFlow','Simulaciones   /   PixelFlow'),30,'medium',gold,at=x.beat(1,-1.42))
    # CSS windows onto unmodified screenshots. Do not mix example data with the simulated cohort.
    x.capture('crop',1,194,300,683,492,-23,-148,718)
    # Use the graph only. The physical screen extent differed slightly between screenshots.
    for i,(name,iw,ih,xx0,yy0,crop) in enumerate([('screen2',1920,897,990,350,625),('screen3',1905,890,975,347,620)]):
        k=str(i);scale=752/crop
        x.capture('conditions'+k,2+i,976,300,752,372,-xx0*scale,-yy0*scale,iw*scale,
                  x.beat(1,-1.31) if not i else x.beat(2,-.73),.61 if not i else .24)
    x.word('coverage',976,713,tr('Images retained','Imágenes conservadas'),35,'medium',faint,at=x.beat(1,-.36))
    x.word('end',1726,698,tr('50%   →   75%','50 %   →   75 %'),51,'medium',light,'r',x.beat(2,-.85))
    x.end()
def replay():
    x=Scene(9,tr('REPRODUCIBILITY    /    CPU','REPRODUCIBILIDAD    /    CPU'),'study')
    x.word('title',194,153,tr('Can you repeat it?','¿Se puede repetir?'),76,'book')
    x.word('answer',190,327,'23 / 23',144,'serif',light,at=x.beat(1,-.95))
    x.word('result',194,538,tr('identical prediction files','archivos de predicciones idénticos'),tr(48,41),'medium',at=x.beat(1,-.25),limit=776)
    x.word('proof',194,629,tr('Verified byte for byte','Verificados byte a byte'),37,'sans',faint,at=x.beat(1,.58))
    entries=plate['replay']
    for i,(key,name) in enumerate(zip(entries,[tr('Pilot','Piloto'),tr('Held-out simulations','Simulaciones de prueba'),'ParticleLocSeg','Wei'])):
        k=str(i);py=218+i*143;t=.25+i*.85
        x.word('set'+k,1041,py,name,37,'medium',at=t)
        x.word('qty'+k,1726,py,str(entries[key])+' CSV',34,'mono',faint,'r',t+.26)
        for j in range(entries[key]):
            x.box('csv'+k+'-'+str(j),1041+j*116,py+77,102,12,light,t+.18+j*.101,.53)
    x.word('local',194,766,tr('Open code   ·   Runs offline','Código abierto   ·   Funciona sin conexión'),32,'mono',gold,at=2.27)
    x.end()
def closing():
    x=Scene(10,'','close',False)
    registered(x,True)
    x.word('overline',194,177,'AGNUXO1LAB   /   MIC HACKATHON 3   ·   1.18',29,'mono',light)
    x.box('hairline',196,283,88,4,gold,.06,.75)
    x.word('p1',192,330,tr('Follow the','Explora las'),tr(101,94),'book',at=.29)
    x.word('p2',192,452,tr('evidence.','mediciones.'),tr(101,94),'book',at=.7)
    x.word('link',194,644,'agnuxo.github.io/Trustworthy-Atoms/',42,'medium',light,at=1.05,limit=860)
    x.word('ref',194,734,'ORCID    0009-0001-1634-7063',28,'mono',faint,at=1.31)
    x.end()

def main():
    assert a['scenes']==383 and a['images']==4596
    assert a['methods']['pixelflow']['points_90']['flagged_unmatched']==33920
    for fn in (opening,selection,result,neighbours,process,review,focus,evidence,viewer,replay,closing):fn()
    for shot in T['scenes']:
        left=next(q for q in report if q[:2]==[shot['tag'],'credit'])
        right=next(q for q in report if q[:2]==[shot['tag'],'source'])
        assert left[2]+left[4]+50<right[2],(shot,left,right)
    duration=xx(T['duration'])
    shutil.copyfile(AUDIO/'audio'/f'voice-{LANG}.wav',D/'speech.wav')
    hosts.append(f'<audio id="speech" class="clip" data-start="0" data-duration="{duration}" data-track-index="2" data-track-kind="audio" src="assets/speech.wav" data-volume="1"></audio>')
    blocks='\n'.join(hosts)
    begin='<!doctype html>\n<html lang="'+LANG+'"><head><meta charset="UTF-8"><title>Can we trust the atoms? • Francisco Angulo de Lafuente</title><style>'+fonts+basecss+'</style><script src="assets/gsap.min.js"></script></head><body>\n'
    main=f'<div id="root" data-composition-id="main" data-start="0" data-duration="{duration}" data-fps="30" data-width="1920" data-height="1080">\n'+blocks+'</div>\n'
    end='<script>window.__timelines=window.__timelines||{};window.__timelines.main=gsap.timeline({paused:true}).to({},{duration:'+duration+'});</script></body></html>'
    (F/'index.html').write_text(begin+main+end,encoding='utf-8',newline='\n')
    (F/'hyperframes.json').write_text(json.dumps(dict(width=1920,height=1080,fps=30,authoringSkill='hyperframes'))+'\n')
    (F/'layout.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(len(report),'words in',len(hosts),'sequences,',duration,'s')
if __name__=='__main__':main()
