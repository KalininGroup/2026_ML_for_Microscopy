from types import SimpleNamespace
import numpy as np
from strain_maps.motion import Estimator
from strain_maps.residual import features
from b2.model import ROOT,B2,Correction
from b3.model import Update,unpack,infer

DATA=ROOT/'data'/'s1'
OUT=ROOT/'review'/'s1'
FIRST,SECOND,THIRD=[DATA/(name+'.npz') for name in ('spatial','context','localization')]


class Spatial:
    def __init__(self):
        self.head=unpack(FIRST,27)

    def __call__(self,a,b,u,cache=None):
        return u+infer(self.head,features(a,b,u,cache)).clip(-.7,.7)


class Localization(Update):
    def __init__(self):
        self.old=Correction(SECOND)
        self.head=unpack(THIRD,38)


class S1(B2):
    def __init__(self,fast=None):
        self.fast=True if fast is None else fast
        self.base=SimpleNamespace(base=Estimator('B'),correction=Spatial())
        self.update=Localization()

    def prepare(self,a):
        tracker=super().prepare(a)
        if self.fast:
            from .fast import CachedFeatures
            tracker.cache=CachedFeatures(tracker.a,tracker.ref,tracker.bands)
        return tracker
