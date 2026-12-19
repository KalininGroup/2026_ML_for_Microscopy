"""Same off-grid sweeps and CPU replay as offfield, with HF instead of HF2."""
import offfield
original=offfield.plan
def plan():
    return [(t,e,r,'HF') for t,e,r,_ in original()]
if __name__=='__main__':
    offfield.plan=plan
    offfield.main()
