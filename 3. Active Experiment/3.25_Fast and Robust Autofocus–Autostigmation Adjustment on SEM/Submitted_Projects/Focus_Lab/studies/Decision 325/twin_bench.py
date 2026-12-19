from common import *
from twin import frame as render,setup,STUBS,cv2
sys.path.insert(0,os.environ['KG_UP'])
from signals import one
import itertools,time
def field(idx,mag,output,step):
    cv2.setNumThreads(1)
    t=setup(idx,771+idx,mag)
    name=STUBS[idx][0]
    output=output/str(step)
    # Evaluator only. Centre from the renderer, not from a coarse 2D specimen proxy.
    _,truth=render(t,t.true_wd(),0,0,29004)
    wd=truth['true_wd_m'];sx=-t.st.hidden['stig_x'];sy=-t.st.hidden['stig_y']
    def image(p,seed):
        z,x,y=p
        assert abs(sx+2*step*x)<=100 and abs(sy+2*step*y)<=100 and 0<wd+z*step*1e-6<.05
        im,info=render(t,wd+z*step*1e-6,sx+2*step*x,sy+2*step*y,seed)
        assert info['stub']==name and abs(info['defocus_m']-step*1e-6*z)<0.05e-6
        return im
    zero=(0,0,0)
    diag=[]
    for p in (zero,(1,0,0),(0,1,0),(0,0,1)):
        ims=[image(p,k)for k in range(38911,38914)]
        diag.append([p,float(np.mean([im.std()for im in ims])),np.mean([one(im)[[0,17]]for im in ims],axis=0).tolist()])
    net=load('vol_01','date','full',325)
    mat=np.array(MATS['date']['vol_01'])
    print(name,mag,wd,diag,flush=True)
    (output/(name+str(mag)+'.json')).write_text(json.dumps(dict(diagnostic=diag,reference=[wd,sx,sy],field_seed=771+idx),indent=2))
    starts=list(itertools.product([-2,2],repeat=3))+list(itertools.product([-1,1],repeat=3))
    with (output/(name+str(mag)+'.csv')).open('x',newline='')as f:
        writer=csv.writer(f)
        writer.writerow(['field','mag','z','x','y','rule','outcome','requests','synthetic','error','path'])
        for j,start in enumerate(starts):
            cache={}
            def sample(p,i):
                key=p,i
                if key not in cache:cache[key]=one(image(p,idx*100000+mag+j*100+i))
                return cache[key]
            for arm in ['plain','agreement','combined','reverse']:
                r=compare(start,None,sample,net,25,'agreement'if arm=='reverse'else arm,-mat if arm=='reverse'else mat)
                writer.writerow([name,mag,*start,arm,*r])
            f.flush()
    return name,mag
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    output=D/'sim';output.mkdir(exist_ok=False)
    for k in ['instrument.py','column.py','imaging.py','specimen.py']:
        print(k,proof(Path(os.environ['ED325'])/'payload/sem/sem_twin'/k))
    for s in (3,1.5,4.5):(output/str(s)).mkdir()
    with ProcessPoolExecutor(3)as pool:
        futures=[pool.submit(field,i,m,output,s)for s in (3,1.5,4.5)for i in [0,1,2,3]for m in [250000,500000]]
        for x in futures:print('done',x.result(),flush=True)

