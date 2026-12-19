"""Independent check of axis rotation using EDMORE's numerical convolution on a planar sinusoidal test chart.
Use the central whole periods after reflection padding. Sigma in pixels, not calibrated for Hitachi.
"""
from shared import *
sys.path.insert(0,str(Path(os.environ["ED325"])/"payload/sem"))
from sem_twin.imaging import blur_ellipse
def run():
    n=256; pad=48
    pts=np.arange(-pad,n+pad)
    rows=[]
    for freq in [8,16,24]:
        omega=2*np.pi*freq/n
        g=np.cos(omega*pts)
        for amplitude in [1.,.5]:
            chart=(g[None,:]+amplitude*g[:,None]).astype('float64')
            for A,phi in [(0,0),(3,0),(3,45),(3,90),(3,180)]:
                c=np.cos(np.deg2rad(phi));k=omega**2
                predicted=2*k*A*A*c*c-1
                z=np.arange(-12,13)/4
                es=[]
                for x in z:
                    b=blur_ellipse(chart,np.hypot(1,x+A),np.hypot(1,x-A),np.deg2rad(phi/2))
                    # Evaluate gradient energy on the central 256 pixels, not the padded rims.
                    x1=cv2.GaussianBlur(b,(0,0),2)
                    dx,dy=[cv2.Sobel(x1,cv2.CV_64F,i,1-i)[pad:-pad,pad:-pad]for i in [1,0]]
                    eig=np.linalg.eigvalsh(np.array([[np.mean(dx*dx),np.mean(dx*dy)],[np.mean(dx*dy),np.mean(dy*dy)]]))
                    es.append(np.log([eig.min(),eig.sum()]))
                w,t=np.array(es).T
                curvature=np.polyfit(z[10:15],t[10:15],2)[0]/k
                analytical=np.log(np.minimum(np.exp(-k*(z*z+2*z*A*c)),amplitude**2*np.exp(-k*(z*z-2*z*A*c))))
                rows.append(dict(freq=freq,amplitude=amplitude,A=A,phi=phi,ideal_rho=predicted if amplitude==1 else None,observed_rho=curvature,
                    numerical_peak=z[np.argmax(w)],ideal_peak=z[np.argmax(analytical)],weak_error=max(abs(w-w[12]-analytical+analytical[12])),
                    side_higher=max(t)>t[12]+1e-6))
    save('rotation.csv',rows)
if __name__=='__main__':validate();run()

