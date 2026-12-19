"""Causal weak-change accumulation, selected on 150 development trajectories."""
from __future__ import annotations
import numpy as np
REFERENCE_BLOCKS=12
DECAY=.8
DRIFT=.01
THRESHOLD=3.960381
VERSION='cumulative-v1'
class CumulativeGate:
    def __init__(self, alarm_threshold):
        self.alarm_threshold=float(alarm_threshold)
        self.reference=[]
        self.baseline=None
        self.value=0.
        self.score=0.
        self.alarm=-1
    def update(self, line, base_block, texture_clean):
        # Same observable feature used in the recorded development replay.
        mean=float(np.asarray(base_block,dtype=np.float32).mean())
        v=.75*mean+.25*(1-float(texture_clean))
        if len(self.reference)<REFERENCE_BLOCKS:
            self.reference.append(v)
            if len(self.reference)==REFERENCE_BLOCKS:
                self.baseline=float(np.mean(self.reference,dtype=np.float32))
            return 0.
        self.value=max(0.,DECAY*self.value+v-self.baseline-DRIFT)
        self.score=min(1., self.alarm_threshold*self.value/THRESHOLD)
        if self.value>=THRESHOLD and self.alarm<0:
            self.alarm=int(line)
        return self.score

def first_alarm(*alarms):
    return min((int(a) for a in alarms if a>=0),default=-1)
