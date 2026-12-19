"""On-demand raw image check. Never look up a score or jump from precomputed features."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import *
from learn import Fast
class RawEpisode(Recorded):
    def __init__(self,q,limits,images,predict,measure):
        super().__init__(q,limits,None,None,trace=True)
        self.images=images
        self.predict=predict
        self.measure=measure
        self.captured={}
        self.capture()
    def capture(self):
        assert self.allows(self.pos)
        pic=self.images.image(add(self._q,self.pos))
        self.pic=pic
        self.captured[self.pos]=image_features(pic)
    def go(self,x):
        super().go(x)
        self.capture()
    def val(self):
        f=self.captured[self.pos]
        if self.measure=='raw':return float(np.exp(f[0])+np.exp(f[1]))
        if self.measure=='half':return float(np.logaddexp(f[4],f[5]))
        if self.measure=='blur':return tune.smooth(self.pic)
        return float(np.logaddexp(f[::4],f[1::4]).mean())
    def jump(self,origin):
        lo,hi=(self.captured[displace(origin,0,inc)] for inc in (-1,1))
        return command(self.predict(pair(lo,hi)))
def verify_one(d):
    tr,te=partitions()['day'+d]
    predict=Fast(train(tr))
    logs=[]
    for v in te:
        grid=GridImages(Path(os.environ['SEM_DATA']),v,cache_size=48)
        for k in ('translated','wall'):
            configs=tune.chosen(d,k)
            with np.load(OUT/(v+'-'+k+'.npz'),allow_pickle=False)as data:
                names=data['arms'].tolist();cube=data['results']
            start=0
            for i,(c,qs,ref,shift) in enumerate(layouts(half(v),k)):
                j=seed(v,k,i,0)%len(qs);q=qs[j]
                for side,limits in enumerate((ref,shift)):
                    for arm in ('learn','search','safeH','safe','tuned','safeTuned'):
                        conf=configs['strict' if arm=='tuned' else 'known']if arm in ('tuned','safeTuned') else None
                        ep=RawEpisode(q,limits,grid,predict,conf[0] if conf else 'multi')
                        trial=run_arm(ep,arm,None,conf)
                        assert np.array_equal(trial,cube[side,names.index(arm),start+j])
                        assert len(ep.path)==trial[4]
                        assert all(ok(add(q,p),*limits) for p in ep.path[:-1])
                        logs.append(dict(v=v,kind=k,window=i,index=start+j,physical_start=q,side=side,arm=arm,
                             result=trial,path_relative_to_start=json.dumps(ep.path,separators=(',',':'))))
                start+=len(qs)
    print(d,len(logs),flush=True)
    return logs
if __name__=='__main__':
    from seal_window import check
    assert check()==load(OUT/'runs.json')['lock']
    with ProcessPoolExecutor(max_workers=4)as pool:logs=sum(pool.map(verify_one,days),[])
    assert len(logs)==40*14*2*6
    table(OUT/'raw_paths.csv',logs)
    print(len(logs),'raw trajectories matched')
