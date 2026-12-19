"""small facts quoted in README: search grid size, detector-cross factor, timing of the clean rerun"""
import sys,os,json,time,pickle,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import peaks,pipeline
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/results'; pipeline.load_cal(R+'/calibration.json'); I=pipeline.get()
F=pickle.load(open(R+'/index_true.pkl','rb')); pk=pickle.load(open(R+'/peaks_real.pkl','rb'))
t=time.time(); n=0
for i in range(0,664,33):
    cx,cy,p=pk[i]
    if len(p)>=8: I.index(p,cx,cy); n+=1
o=dict(beam_directions=len(I.D),direction_step_deg=pipeline.CFG['step'],detector_cross_factor=peaks.CROSS,index_seconds_per_frame_single_core=(time.time()-t)/n,n_timed=n)
if len(sys.argv)>1: o['clean_rerun_wall_seconds']=float(sys.argv[1])
json.dump(o,open(R+'/facts.json','w'),indent=1); print(o)
