"""index a folder with the true metric and with the decoy cell (same volume), store both"""
import sys,glob,pickle,time,pipeline; from cell import *
DECOY=(10.2,7.9,10.9,90.,102.,90.)
DECOY2=(12.6,6.2,11.2,90.,105.,90.)   # second equal-volume decoy, used as 'true' in the false-usable test
if __name__=='__main__':
    d,cal,out=sys.argv[1:4]; files=sorted(glob.glob(d+'/*.tiff')); pipeline.load_cal(cal)
    todo=(('true',CELL),('decoy',DECOY)) if len(sys.argv)<5 else (('decoy2',DECOY2),)
    for n,c in todo:
        t=time.time(); pipeline.IDX=None; F=pipeline.index_all(files,c); pickle.dump(F,open(f'{out}_{n}.pkl','wb')); print(n,len(F),'usable',sum(pipeline.usable(f) for f in F),'%.0fs'%(time.time()-t),flush=True)
