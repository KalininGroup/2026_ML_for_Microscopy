from .guarded import Detector as Guard,tau,np

def pending(p,c):
    if .5<p<tau:
        return .5,np.r_[.5,c[1:]*(.5/p)]
    return p,c

class Detector(Guard):
    def step(self,y,a,b):
        self.uncapped=super().step(y,a,b)
        return pending(*self.uncapped)
