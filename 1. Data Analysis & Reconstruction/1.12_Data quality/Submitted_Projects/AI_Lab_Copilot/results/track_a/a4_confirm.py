import copilot.official.scoring
import numpy as np
from concurrent.futures import ProcessPoolExecutor
EV = {2:[301,706],12:[448,889],22:[641],32:[571],42:[700],52:[300,701],7:[307,440,582,705,834,981],17:[341,748],27:[319,760],37:[594,761],47:[326,533,844],57:[300,700]}
def fitwin(T,R,a,b,px):
    from copilot.detect import segment_tip as st
    from copilot.tip import villarrubia
    img = st.level_image(T[a:b].astype(float), R[a:b].astype(float))
    sig = float(np.median([st.combine_channels(x,y)[1] for x,y in zip(T[a:b],R[a:b])])); th=2*sig
    h=max(2,int(round(16/px))); tip,_=villarrubia.estimate_tip(img,2*h+1,th)
    rel=float(np.percentile(img,99.5)-np.percentile(img,0.5)); return st.fit_radius(tip,px,th,0.6*rel)
def one(entry):
    import copilot.official.scoring
    from copilot.tracker.tracker import two_event_scan
    s=two_event_scan(entry); T,R=s["trace"],s["retrace"]; px=s["header"].pixel_size_nm; out=[]
    for k,y in enumerate(EV[entry]):
        for M in (64,128):
            if y-M<0 or y+M>1024: continue
            fb,fa = fitwin(T,R,y-M,y,px), fitwin(T,R,y,y+M,px)
            # truth: was there a true change in (prev event, y]?
            prev = EV[entry][k-1] if k else 0
            true = any(prev < ch <= y for ch in (300,700))
            out.append((entry, s["kind"], px, y, M, "TRUE" if true else "false", round(fb[0],1), round(fa[0],1), round(np.log(fa[0]/fb[0]),2)))
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, EV):
            for row in r: print(*row, flush=True)
