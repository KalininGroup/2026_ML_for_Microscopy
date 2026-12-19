from reliability import *
sys.path.insert(0,str(R.parent/'Paper visibility 325'))
from base import local
from signals import one
from sem_fastgym.features import steer_lmin
from sem_fastgym.oob_synth import GridImages
import cv2
def job(v):
    H=len(read(v))//2-2
    data=table(v).query("arm=='agreement' and split=='date' and cap==25")
    peaks=pd.read_csv(R/'results'/f'{v}_risk.csv.gz').query("split=='date' and peak==1")
    z=data.merge(peaks[['seed','z','x','y']],on=['seed','z','x','y'],validate='one_to_one')
    ends=np.array([np.sum([(r.z,r.x,r.y)]+decode(r.path),axis=0)for r in z.itertuples()]).reshape(-1,3)
    radius=np.abs(ends).max(axis=1)
    clean=(radius<H)&(z.synthetic.values==0)
    return dict(v=v,misses=len(z),unique=len(set(map(tuple,ends))),neighbour_requires_margin=int(sum(radius>=H)),z_edge=int(sum(abs(ends[:,0])==H)),clean_path_and_neighbours=int(clean.sum()),unique_clean=len(set(map(tuple,ends[clean]))))
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:df=pd.DataFrame(pool.map(job,VOLS))
    print(df.sum(numeric_only=True))
    df.to_csv(R/'edge_audit.csv',index=False)
    assert df.misses.sum()==6639
    for v in ['vol_14','vol_15','vol_24','vol_35']:
        gi=GridImages(Path(os.environ['SEM_DATA']),v,cache_size=2)
        for p in [(0,0,0),(1,0,1),(-1,1,1)]:
            im=gi.image(p);l=local(im)['full'][0]
            vals=[l,float(steer_lmin(im,2.0)),float(np.exp(one(im)[17]))]
            np.testing.assert_allclose(vals,vals[0],rtol=3e-5)
    print('12 images passed independent weak gradient energy check')

