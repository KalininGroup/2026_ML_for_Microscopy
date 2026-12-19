"""Development only. Test accounting and image-only selector on the previously used tin centre."""
from trial import *
import acquisition_core as common,io
def test():
    saved=common.offsets
    common.offsets=lambda:[(0.,0.)]
    try:
        s=Field(1,0);s.j=0;s.cache={};s.writer=csv.writer(io.StringIO())
        q=positions(0)[0];net,m=loadmodel()
        s.acquire('wide',q,0)
        assert np.allclose([s.wd,s.sx,s.sy],json.loads((V/'sim/3/tin_balls250000.json').read_text())['reference'])
        snap=s.preview.copy()
        first=decisions(snap)
        assert set(first['choices'].values())<=set(arms)
        for arm in arms:
            steps=[]
            def get(mode,pos,i):
                steps.append((mode,pos,i))
                return s.acquire(mode,pos,i)
            r=navigate(arm,q,get,net,m)
            assert len(steps)==r['total']<=25 and list(steps[-1][1])==r['end']
            if arm.startswith(('gain','zoom','both')):
                assert steps[0][0]==steps[-1][0]=='wide' and steps[0][1]==steps[1][1] and steps[-2][1]==steps[-1][1]
            print(arm,'accounted')
        assert decisions(s.preview)==first
        for image in (np.zeros_like(snap),np.full_like(snap,255)):
            assert all(np.isfinite(v)for v in decisions(image)['features'].values())
        print('PASS. Unseen positions not used.')
    finally:common.offsets=saved
if __name__=='__main__':test()

