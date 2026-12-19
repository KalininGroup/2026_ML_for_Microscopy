import json, subprocess, textwrap, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trustfield as tf
from study import policy
R=json.load(open("results/results.json")); T=R["test"]; a,g=T["adaptive"],T["gated16"]
q,k,tau=({int(i):j for i,j in R["calibration"][x].items()} for x in ("q","k","tau"))
NV,TE,OR="#0B1F33","#0F9D9A","#F28C28"; os.makedirs("fr",exist_ok=True); frames=[]
def slide(title,cap,sec,draw=None):
    f=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor="white")
    f.add_artist(plt.Rectangle((0,.85),1,.15,color=NV,transform=f.transFigure))
    f.text(.04,.91,title,color="white",fontsize=28,weight="bold")
    if draw: draw(f)
    f.text(.5,.09,"\n".join(textwrap.wrap(cap,82)),ha="center",va="center",fontsize=18,color=NV)
    p=f"fr/{len(frames):03d}.png"; f.savefig(p); plt.close(f); frames.append((p,sec))
def big(items):
    def d(f):
        for i,(v,l) in enumerate(items):
            x=(i+.5)/len(items); f.text(x,.52,v,ha="center",fontsize=62,weight="bold",color=TE); f.text(x,.4,l,ha="center",fontsize=17,color=NV)
    return d
def pic(p):
    def d(f):
        ax=f.add_axes([.05,.18,.9,.65]); ax.imshow(plt.imread(p)); ax.axis("off")
    return d
slide("TrustField","Hammam Abu Saleh. Challenge 3.20, Trust the field: when can we trust an electron-holography phase map?",10)
slide("The problem","A smooth phase map can hide an unreliable measurement: noise, drift, poor fringes, charging or a bad reference.",13,big([("?","Is this phase map right?")]))
slide("The workflow","Fixed-aperture Fourier reconstruction, drift removal, calibrated per-pixel uncertainty, then a decision.",15,big([("Accept","bound within 0.12 rad"),("Acquire","double the frames"),("Flag","cannot be trusted")]))
for seed,fault,msg in ((42,"nominal","A good scene: the calibrated bound is met early, so acquisition stops."),
                       (7,"low_visibility","Weak fringes: more frames cannot rescue this scene, so it is flagged early."),
                       (11,"phase_jump","The specimen changes during acquisition: frame scatter exposes it and the scene is flagged.")):
    sc=tf.make_scene(seed,fault); data=tf.process(sc); r=tf.evaluate_scene(sc); act,stop=policy(r,k,tau); t=tf.truth_phase(sc)
    for n in [x for x in (2,4,8,16) if x<=stop]:
        w,s,_=tf.reconstruct(*data,n)
        def d(f):
            for i,(im,cm,lim,name) in enumerate(((t,"twilight_shifted",(-2,2),"truth"),(t+tf.phase_error(w,t),"twilight_shifted",(-2,2),"reconstruction"),(np.minimum(q[n]*s,1),"magma",(0,1),"uncertainty (rad)"))):
                ax=f.add_axes([.05+i*.31,.23,.28,.5]); ax.imshow(im,cmap=cm,vmin=lim[0],vmax=lim[1]); ax.axis("off"); ax.set_title(name,fontsize=16)
            state=act.upper() if n==stop else "ACQUIRE MORE"
            f.text(.5,.79,f"{n} frame pairs  |  {state}",ha="center",fontsize=22,weight="bold",color=OR)
        slide("Replay: "+fault.replace("_"," "),msg,13 if n==stop else 3,d)
slide("Results: 600 unseen scenes","Compared with a fixed 16-pair baseline using the same quality gate.",17,big([(f"{g['frames']/a['frames']:.1f}x","fewer frames"),(f"{a['coverage']:.0%}",f"accepted (vs {g['coverage']:.0%})"),(f"{a['wrong']:.1%}",f"confidently wrong (vs {g['wrong']:.1%})")]))
slide("Safety, cost and calibration","90% intervals stay close to their target, also under domain shift.",13,pic("results/fig_metrics.png"))
slide("Honest limits","A stale reference is consistent across frames and goes undetected. It causes every confident error. Data are synthetic only.",14,big([("Next","verification references and real holograms")]))
slide("Thank you","TrustField: measure, quantify, and only then trust. Code and report are public.",7)
open("fr/l.txt","w").write("".join(f"file '{os.path.basename(p)}'\nduration {s}\n" for p,s in frames)+f"file '{os.path.basename(frames[-1][0])}'\n")
subprocess.run("ffmpeg -y -loglevel error -f concat -i fr/l.txt -vf fps=10,format=yuv420p -c:v libx264 -t %d TrustField_video.mp4"%sum(s for _,s in frames),shell=True,check=True)
print(sum(s for _,s in frames))
