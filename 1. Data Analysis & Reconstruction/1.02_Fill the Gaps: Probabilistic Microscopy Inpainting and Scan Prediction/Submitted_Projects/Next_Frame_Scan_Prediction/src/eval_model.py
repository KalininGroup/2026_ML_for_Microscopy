"""Evaluate a model / ensemble on the same benchmark as the baselines (official metrics, masked pixels).
usage: eval_model.py outname splits(comma) model1,model2,...  -> results/model_<outname>.csv"""
from model import *; from bench import bench_frames
from multiprocessing import Pool
def pre(a):
    r,p,f=a; g=images()[r["key"]].astype(float); m=bench_mask(r["key"],g.shape,p,f); x=np.where(m,0,g); return r,p,f,g,m,x,prepare(x,m)
def score(a):
    meta,g,r,m,s=a; return {**meta,**compute_metrics(g,r,m,s)}
def run(models,splits,tag):
    fr=bench_frames(); fr=fr[fr.split.isin(splits)]; J=[(r._asdict(),p,f) for r in fr.itertuples(index=False) for p,f in BENCH]
    def gen(po):
        for r,p,f,g,m,x,pr in po.imap(pre,J,chunksize=4):
            mean,al,ep=predict(models,x,m,r["modality"]=="STEM",pre=pr)
            yield dict(method=tag,split=r["split"],seq=r["seq"],key=r["key"],pattern=p,nominal=f),g,mean,m,np.sqrt(al**2+ep**2)
    with Pool(5) as po, Pool(4) as pq: return pd.DataFrame(pq.imap(score,gen(po),chunksize=4))
if __name__=="__main__":
    out,splits,names=sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(",")
    d=run([load(n) for n in names],splits,out); d.to_csv(ROOT/f"results/model_{out}.csv",index=False)
    b=pd.read_csv(ROOT/"results/baselines.csv"); a=pd.concat([b[b.split.isin(splits)],d])
    print(a.groupby(["split","method"])[["NRMSE","PSNR","SSIM","Pearson","gradient_Pearson","distribution_distance","spectrum_error","uncertainty_vs_error_Pearson","coverage_90"]].mean().round(4).to_string())
