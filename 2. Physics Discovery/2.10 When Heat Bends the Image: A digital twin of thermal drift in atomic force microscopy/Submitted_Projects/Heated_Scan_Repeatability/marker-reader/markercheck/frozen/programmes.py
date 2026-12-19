"""New programmes specified in advance. Input times in seconds, rise in kelvin."""
import numpy as np
PROGRAMS={'cool': (39.0, 54.0, 123.0, 10.1), 'hold': (71.0, 93.0, 91.0, 11.6), 'ramp': (107.0, 58.0, 99.0, 10.35)}
def heat(key,t):
    a,b,c,q=PROGRAMS[key]
    return q*np.maximum(0,np.minimum(1,np.minimum(t/a,(a+b+c-t)/c)))
