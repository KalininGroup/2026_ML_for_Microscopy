from shared import *
from types import SimpleNamespace
sys.path.insert(0,str(Path(os.environ["ED325"])/"payload/sem"))
from sem_twin.imaging import blur_ellipse,_to8
def run():
    n=256;pad=48
    y,x=np.mgrid[-pad:n+pad,-pad:n+pad]
    rows=[]; st=SimpleNamespace(contrast=50.,brightness=50.)
    for (i,j) in [(13,0),(12,5),(26,0),(24,10)]:
        k=(2*np.pi/n)**2*(i*i+j*j)
        beta=np.arctan2(j,i)
        for amp in (1.,.5):
            image=.4+.18*(np.cos(2*np.pi/n*(i*x+j*y))+amp*np.cos(2*np.pi/n*(i*y-j*x)))
            for A,phi in [(0,0)]+[(3,q) for q in sorted(set([0.,np.pi/2,2*beta,2*beta+np.pi/2]))]:
                z=np.arange(-12,13)/4
                c=np.cos(phi-2*beta)
                ref=np.array([np.exp(-k*(z*z+2*z*A*c)),amp**2*np.exp(-k*(z*z-2*z*A*c))])
                ideal=np.log(ref.sum(0));wp=z[ref.min(0).argmax()]
                def rho(a):return np.polyfit(z[10:15],a[10:15],2)[0]/k
                values=[];sigmas=[]
                for x0 in z:
                    su,sv=np.hypot(1,x0+A),np.hypot(1,x0-A)
                    sigmas.extend([su,sv])
                    b=blur_ellipse(image,su,sv,phi/2)
                    img=_to8(b,st)[pad:-pad,pad:-pad].copy()
                    assert img.min()>0 and img.max()<255
                    data=one(img)
                    values.append([energies(img)[1],data[17],data[0]])
                tr,w,m=np.array(values).T
                rows.append(dict(i=i,j=j,amp=amp,phi=np.degrees(phi),beta=np.degrees(beta),cos=c,A=A,
                    sig_min=min(sigmas),sig_max=max(sigmas),pred=rho(ideal),rho=rho(tr),
                    expected_wp=wp,wp=z[w.argmax()],mp=z[m.argmax()],peak_ratio=np.exp(tr.max()-tr[len(z)//2])))
    save('transfer.csv',rows)
if __name__=='__main__':validate();run()

