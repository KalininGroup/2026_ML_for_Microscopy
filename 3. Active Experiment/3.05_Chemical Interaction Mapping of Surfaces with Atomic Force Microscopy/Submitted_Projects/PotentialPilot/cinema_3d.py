from functools import lru_cache
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFilter

def ease(x):
    x=max(0,min(1,x)); return x*x*(3-2*x)
def pulse(f,a,b,r=.13):
    return ease((f-a)/r)*ease((b-f)/r)

@lru_cache(maxsize=72)
def mask(area,keep,alpha):
    m=Image.new('L',(1280,720),0)
    d=ImageDraw.Draw(m)
    d.rectangle(area,fill=alpha)
    for b in keep: d.rounded_rectangle(b,radius=18,fill=0)
    return m.filter(ImageFilter.GaussianBlur(13))

def spotlight(im,area,keeps,k):
    a=int(round((102*max(0,min(1,k)))/8)*8)
    if a>0: im.paste('#FFFFFF',(0,0,1280,720),mask(tuple(area),tuple(tuple(b) for b in keeps),a))

@lru_cache(maxsize=100)
def sphere(radius,theme):
    n=radius*2+3
    y,x=np.mgrid[0:n,0:n].astype('float32')
    x=(x-(n-1)/2)/radius
    y=(y-(n-1)/2)/radius
    q=x*x+y*y
    z=np.sqrt(np.clip(1-q,0,1))
    diffuse=np.clip(-.34*x-.40*y+.85*z,0,1)
    spec=np.clip(-.20*x-.25*y+.94*z,0,1)
    if theme=='gold':
        b=np.array([190,121,28]); shine=np.array([255,240,182])
        f=.28+.78*diffuse
        s=.46*spec**22
        rim=.08*(1-z)
    elif theme=='cobalt':
        b=np.array([33,101,119]);shine=np.array([212,232,235])
        f=.43+.57*diffuse;s=.19*spec**7;rim=.015*(1-z)
    elif theme=='nitrogen':
        b=np.array([53,83,138]);shine=np.array([192,208,229])
        f=.44+.56*diffuse;s=.16*spec**7;rim=.01*(1-z)
    else:
        b=np.array([99,110,121]);shine=np.array([212,222,229])
        f=.46+.54*diffuse;s=.19*spec**8;rim=.015*(1-z)
    rgb=np.clip(b[None,None,:]*f[:,:,None]*(1-s[:,:,None])+shine[None,None,:]*s[:,:,None]+40*rim[:,:,None],0,255)
    a=np.clip((1.025-q)*radius*8,0,1)*255
    return Image.fromarray(np.dstack([rgb,a]).astype('uint8'),'RGBA')

def scene(canvas,phase,which):
    pos=np.array([0.,0.,.88])
    angle=math.radians(-39+17*ease(phase))
    elev=math.radians(25+5*ease(phase))
    ca,sa,ce,se=math.cos(angle),math.sin(angle),math.cos(elev),math.sin(elev)
    # The view turns around actual 3-D positions. The tip oscillation is slowed for illustration.
    sx0,sy0=485,313
    sc=65+14*ease(phase)
    def project(p):
        x,y,z=np.asarray(p)-pos
        u=ca*x-sa*y
        depth=sa*x+ca*y
        v=ce*z-se*depth
        d=ce*depth+se*z
        k=1.0/(1-.035*d)
        return (round(sx0+sc*u*k,2),round(sy0-sc*v*k,2),round(d,4))
    heap=[]
    def poly(points,fill,edge='#455158',w=1):
        q=[project(p) for p in points]
        heap.append((sum(x[2] for x in q)/len(q),0,q,fill,edge,w))
    def ball(x,y,z,r,c):
        a,b,d=project((x,y,z))
        size=max(3,round(r*sc/(1-.035*d)))
        heap.append((d,1,(a,b,size),c,None,0))
    def line(a,b,c,w=3):
        span=np.linalg.norm(np.asarray(a)-np.asarray(b))
        n=max(1,int(span/.14))
        for j in range(n):
            l=np.asarray(a)+(np.asarray(b)-a)*j/n
            r=np.asarray(a)+(np.asarray(b)-a)*(j+1)/n
            u,v=project(l),project(r)
            heap.append(((u[2]+v[2])/2,2,(u,v),c,None,w))
    # Gold terraces are layers with alternating registry and visible sides.
    W,D=3.08,2.05
    poly([(-W,D,-.27),(W,D,-.27),(W,D,-.53),(-W,D,-.53)],'#AC7729','#8D682B',2)
    poly([(-W,-D,-.27),(-W,D,-.27),(-W,D,-.53),(-W,-D,-.53)],'#D4A54B','#8D682B',2)
    poly([(-W,-D,-.27),(W,-D,-.27),(W,D,-.27),(-W,D,-.27)],'#C79848','#9F7232',2)
    for meta,z in [(0,-.18),(1,.0)]:
        for j,y in enumerate(np.arange(-D+.16,D,.32)):
            for x in np.arange(-W+.20+.16*((j+meta)%2),W,.34):
                ball(float(x),float(y),z,.183,'gold')
    z=.37
    ball(0,0,z,.160,'cobalt')
    for k in range(4):
        a=.13+k*math.pi/2
        e=np.array([math.cos(a),math.sin(a)]);v=np.array([-e[1],e[0]])
        ps=[(*((e*rad+v*t).tolist()),z) for rad,t in [(.37,0),(.60,.22),(.91,.20),(1.19,.36),(1.47,.19),(1.47,-.19),(1.19,-.36),(.91,-.20),(.60,-.22)]]
        line((0,0,z),ps[0],'#313C46',4)
        for i in range(9):
            ball(*ps[i],.094 if i else .112,'nitrogen' if not i else 'plastic')
            line(ps[i],ps[(i+1)%9],'#3F4A54',4)
        line(ps[2],ps[7],'#3F4A54',3)
    osc=.14*math.sin(2*math.pi*phase*5)
    tipx=.15+.20*ease(phase);tipy=-.37+.16*ease(phase)
    zh=2.90+osc
    xt=tipx+.29;xf=tipx-2.67;yl=tipy-.21;yh=tipy+.25
    apex=(tipx,tipy,1.91+osc)
    poly([(xf,yl,zh),(xt,yl,zh),(xt,yh,zh),(xf,yh,zh)],'#DBE6EE','#617889',1)
    poly([(xf,yl,zh),(xt,yl,zh),(xt,yl,zh-.15),(xf,yl,zh-.15)],'#8699A9','#617889',1)
    poly([(xt,yl,zh),(xt,yh,zh),(xt,yh,zh-.15),(xt,yl,zh-.15)],'#63798C','#617889',1)
    poly([(tipx-.24,yl,zh-.15),(xt,yl,zh-.15),apex],'#637D92','#4B6575',1)
    poly([(xt,yl,zh-.15),(xt,yh,zh-.15),apex],'#AFBFCA','#4B6575',1)
    for depth,kind,p,color,edge,width in (heap[:3]+sorted(heap[3:],key=lambda q:q[0])):
        d=ImageDraw.Draw(canvas)
        if kind==0: d.polygon([(a,b) for a,b,_ in p],fill=color,outline=edge,width=width)
        elif kind==1:
            x,y,r=p; sp=sphere(r,color)
            canvas.paste(sp,(round(x-sp.width/2),round(y-sp.height/2)),sp)
        else: d.line([(a,b) for a,b,_ in p],fill=color,width=width)
    # The gap and axis arrows are diagram annotations, not part of the measured geometry.
    d=ImageDraw.Draw(canvas,'RGBA')
    a=project(apex);b=project((tipx,tipy,z+.19))
    show=round(141*pulse(phase,.20,1.16,.19))
    for t in np.arange(.08,.96,.14):
        u=((1-t)*a[0]+t*b[0],(1-t)*a[1]+t*b[1])
        d.ellipse((u[0]-2,u[1]-2,u[0]+2,u[1]+2),fill=(0,104,104,show))
    return (a[0],a[1]),(b[0],b[1])
