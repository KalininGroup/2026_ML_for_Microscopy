from .duration_detector import Detector as Base
from .ghost import Ghost
tau=0.5704968608290116
cut=0.12168643742909388
from .double_assist import threshold
from .wear_assist import limits
import numpy as np

def accept(p,wear,double,temporal):
    return p>=0.85 or wear>=limits()[1] or double>threshold() or temporal>=0.95

class Detector(Base):
    def __init__(self,info):
        super().__init__(info)
        self.echo=Ghost(info)
        self.choice=None
        self.echo_choice=None
    def step(self,y,a,b):
        p,c=super().step(y,a,b)
        self.raw=p,c
        g=self.echo.step(y,a,b)[1]
        if self.echo_choice is None:
            if p>=tau:self.echo_choice='original'
            elif g>cut:self.echo_choice='echo'
        extra=(.9,np.array([.1,0.,0.,.9,0.]))
        self.unfiltered=extra if self.echo_choice=='echo' else self.raw
        if self.choice is None:
            if p>=tau and accept(p,self.best,self.best_double,self.network.peak):
                self.choice='original'
            elif g>cut:self.choice='echo'
        if self.choice=='echo':return extra
        if self.choice=='original' or p<tau:return p,c
        q=.5
        return q,np.r_[1-q,c[1:]*(q/p)]
