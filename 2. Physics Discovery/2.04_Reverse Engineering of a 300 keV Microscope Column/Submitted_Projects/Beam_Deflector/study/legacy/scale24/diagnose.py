import numpy as np,csv,json
from pathlib import Path
import sourcefit as S
import paraxial as P
from common import read,data
D=Path(__file__).resolve().parent
L=D.parent/'level324'
h=.125
def design(frames):
    f=S.Inputs(frames)
    f.h=h
    return f
def affine(q,x):
    a=P.MU+P.SD*q
    z0=224.2304352558187
    a[::4]=z0+(a[::4]-z0)*(1+x)
    a[1:12:4]*=1+x;a[2:12:4]/=1+x
    return (a-P.MU)/P.SD
