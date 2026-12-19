"""Policy checks on artificial scores. No imaging measurements are scored here."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import *
from run import run_arm
def main():
    checked=0
    for h in (3,4,5):
        m=h-1
        score={q:-sum(x*x for x in q) for q in box(*crop(h,Z))}
        jumps={q:tuple(-int(np.sign(v)) for v in q)for q in score}
        nblind=0
        for c,qs,ref,lim in layouts(h,'translated'):
            for q in qs:
                r=run_arm(Recorded(q,lim,score,jumps),'blind',None)
                nblind+=r[:3]==Z
                assert run_arm(Recorded(q,lim,score,jumps),'shortlist',None)[:3]==Z
            for q in qs[::max(1,len(qs)//25)]:
                for mode in ('learn','search'):
                    for steps in [(1,),(2,1)]:
                        for rule in ('camera','axes'):
                            # Matching legacy replay by mapping shifted support to its radius m.
                            origin=sub(q,c)
                            sc={sub(t,c):score[t]for t in box(*lim)}
                            js={sub(t,c):jumps[t]for t in box(*lim)}
                            legacy=Scope(origin,m-2,25,sc,js,rule=rule,trace=True)
                            x=call(legacy,fast,mode,steps)
                            fresh=Recorded(q,lim,score,jumps,rule,True)
                            y=call(fresh,fast,mode,steps)
                            assert y[:3]==add(tuple(x[:3]),c) and y[3:5]==tuple(x[3:5]) and REASONS[y[-1]]==x[5]
                            assert y[5:7]==(x[8],x[-1]) and legacy.path==[sub(b,a)for a,b in zip(fresh.path,fresh.path[1:])]
                            checked+=1
        assert nblind==enumerate_prior(h)[0]
    print('Archived policy matches on artificial scores',checked)
if __name__=='__main__':main()
