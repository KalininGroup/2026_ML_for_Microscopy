"""Synthetic tensile sequence on the public Inconel I01_01 reference."""
from pathlib import Path
import numpy as np, cv2 as cv, csv
from PIL import Image
root=Path(__file__).resolve().parent
out=root/'review'/'generated_inconel'
frames=out/'Images'
truth=out/'Ground truth'
for folder in [frames,truth]:folder.mkdir(exist_ok=True,parents=True)
ref=np.array(Image.open(root/'data/inconel/Inconel_SIM_000.tif'))
h,w=ref.shape
rng=np.random.default_rng(718)
def curve(step):
    return np.interp(np.arange(h),np.arange(0,h+step,step),rng.normal(size=len(np.arange(0,h+step,step)))).astype('f')
def path(ys,xs):
    base=np.interp(np.arange(h),ys,xs).astype('f')
    wobble=sum(curve(s)*a for s,a in [(35,7),(11,3.8),(4,1.9),(1,.65)])
    return base+wobble, np.clip(1+.15*curve(26)+.10*curve(6)+.06*curve(1),.54,1.42)
p,r=path([0,105,232,328,400,530,586,701,790,880,950,1080,1210,1320,1536],
[516,571,602,663,644,711,724,693,726,793,802,885,850,899,1004])
p+=724-p[586]
b,br=path([0,760,820,850,933,970,1080,1180,1536],[750,726,674,613,586,540,505,416,390])
b+=p[760]-b[760]
q,qr=path([0,470,591,700,780,853,967,1020,1100,1250,1536],[1710,1630,1510,1535,1476,1458,1408,1435,1413,1363,1284])
Y,X=np.indices((h,w),dtype='f')
def ramp(i,a,z):return float(np.clip((i-a)/(z-a),0,1))
def gauss(z):return np.exp(-z*z)
# Fixed rough surface inside the gap, independent of frame noise.
rough=rng.normal(size=ref.shape).astype('f')
walls=cv.GaussianBlur(rough,(0,0),1.2)*18+rough*3
def render(i):
    # Approximate inverse map in the co-moving, uniformly stretched frame.
    e=.004*min(i/8,1)+.022*ramp(i,8,35)
    x=(X-1024-2.7*np.sin(i*.18))/(1+e)+1024
    y=(Y-768-1.6*np.sin(i*.32))/(1-.38*e)+768
    x=x.astype("f");y=y.astype("f")
    u=np.zeros_like(x);v=u.copy();gap=u.copy();rim=u.copy();inside=u.copy()
    def zone(cx,cy,start,amp):
        sl=np.s_[:,cx-430:cx+430]
        dx=x[sl]-cx;dy=y[sl]-cy
        a=amp*ramp(i,start,start+12)
        for slope,weight in [(.87,1),(-1.04,.65)]:
            shear=a*weight*np.tanh((dx-slope*dy)/17)*gauss(dx/179)*gauss(dy/170)
            u[sl]+=shear;v[sl]+=slope*shear
    zone(724,586,4,1.85)
    zone(1458,853,13,1.35)
    def fissure(path,texture,cy,pre,onset,up,down,opening,span,branch=False):
        if i<=pre:return (0,0,0)
        g=ramp(i,onset-1,35)
        length=g**.78
        top=cy-up*length; bottom=cy+down*length
        width=opening*(.32*g**.55+.68*g**1.5)
        rows=slice(max(0,int(top)-260),min(h,int(bottom)+262))
        cols=slice(max(0,int(path[rows].min())-330),min(w,int(path[rows].max())+331))
        sl=rows,cols
        yy=y[sl];xx=x[sl]
        idx=yy[:,0].clip(0,h-1)
        def interp(z):return np.interp(idx,np.arange(h),z).astype('f')[:,None]
        dx=xx-interp(path)
        # Diffuse plastic zone before separation, broadening ahead of the moving tips.
        smooth=xx-interp(cv.GaussianBlur(path[:,None],(1,91),0, sigmaY=14).ravel())
        dist=np.maximum(0,np.maximum(top-yy,yy-bottom))
        a=ramp(i,pre,onset+1)*span
        plastic=a*gauss(dist/100)*np.tanh(smooth/20)*gauss(smooth/149)
        if branch:plastic*=np.clip((yy-cy)/74,0,1)
        u[sl]+=plastic
        if not g:return (0,0,0)
        z=(yy-cy)/np.where(yy<cy,max(up*length,1),max(down*length,1))
        profile=np.sqrt(np.clip(1-z*z,0,1))
        if branch:profile*=np.clip((yy-cy+1)/25,0,1)
        half=.5*width*profile*interp(texture)
        jump=np.sign(dx)*half*gauss(dx/168)
        u[sl]+=jump
        v[sl]+=jump*(.15 if not branch else .36)
        edge=abs(dx)-half
        active=np.clip(half*2,0,1)
        # Partial pixel coverage, bright broken lip and an occluded opposite wall.
        alpha=np.minimum(np.clip(.5-edge,0,1),active)
        gap[sl]=np.maximum(gap[sl],alpha)
        lip=(np.where(dx>0,31.,12.)+walls[sl])*gauss((edge-.75)/1.13)
        rim[sl]+=active*(lip-10*gauss((edge-2.5)/2.8))
        inside[sl]=np.maximum(inside[sl],active*(9+walls[sl]+np.where(dx>0,27,13)*np.exp(np.minimum(edge,0)/1.7)))
        return top,bottom,width
    params=[fissure(p,r,586,5,14,500,745,19,2.1),
            fissure(q,qr,853,14,23,340,393,10,1.65),
            fissure(b,br,760,20,26,0,405,6.8,.85,True)]
    img=cv.remap(ref,x-u,y-v,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101).astype('f')
    img=(img+rim)*(1-gap)+gap*inside
    img=cv.GaussianBlur(img,(3,3),.40)+rng.normal(0,1.45,img.shape).astype('f')
    return (np.clip(img,0,255).astype('u1') if i else ref),gap,e,params

def main():
    with (out/'force_displacement.csv').open('w',newline='') as f,(truth/'stages.csv').open('w',newline='') as t:
        test=csv.writer(f);stages=csv.writer(t)
        test.writerow(['file','timestamp_s','force_N','crosshead_mm'])
        stages.writerow(['file','nominal_strain','opening_pixels']+[k+'_'+v for k in ['main','secondary','branch'] for v in ['upper_y','lower_y','nominal_width_px']])
        for i in range(36):
            name=f'Inconel_SIM_{i:03}.tif'
            img,gap,e,params=render(i)
            Image.fromarray(img).save(frames/name)
            Image.fromarray(np.rint(gap*255).astype('u1')).save(truth/(name[:-4]+'.png'))
            force=np.interp(i,[0,8,11,13,14,19,22,23,25,26,29,32,35],[0,3100,3500,3640,3615,3830,3870,3800,3820,3650,3510,3130,2430])
            travel=e*25+force/62000
            test.writerow([name,i*15,round(force,2),round(travel,6)])
            stages.writerow([name,e,int((gap>=.5).sum()),*np.ravel(params)])
            print(i,round(force),int((gap>=.5).sum()),flush=True)
if __name__=='__main__':main()
