"""per-frame distortion with the nominal calibration (no beam-position map), for figure 1b"""
import sys,os,pickle,glob,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import calibrate as c
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); files=sorted(glob.glob(H+'/data/raw/*.tiff'))
PK=[p for p in c.load(files) if 15<=len(p[2])<=200]; r=c.run(PK,0.00585,None,.012,70); g=[x for x in r if x and x['M']]
np.savez(H+'/results/distortion_before.npz',c=np.array([x['c'] for x in g]),D=np.array([x['D'] for x in g])); print(len(g))
