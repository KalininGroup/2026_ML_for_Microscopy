import json, pathlib, re
import numpy as np
_PARAMS=json.loads((pathlib.Path(__file__).with_name("prior_params.json")).read_text())
def _parse(line):
 m=re.search(r"catalyst_nm\s*=\s*([\d.eE+-]+),\s*temperature_C\s*=\s*([\d.eE+-]+),\s*feed\s*=\s*([\d.eE+-]+),\s*time_min\s*=\s*([\d.eE+-]+)",line)
 if not m: raise ValueError("invalid reactor log line")
 return dict(zip(("catalyst_nm","temperature_C","feed","time_min"),map(float,m.groups())))
def prior_params(log_line):
 x=_parse(log_line); reg="small" if x["catalyst_nm"]<_PARAMS["regime_cutoff_nm"] else "large"; t=_PARAMS["templates"][reg]; s=sum(a["weight"] for a in t)
 return {"mixture":[{"weight":a["weight"]/s,"median_nm":_PARAMS["a_main"]*x["catalyst_nm"]*a["ratio"],"sigma":_PARAMS["sigma_median"]} for a in t]}
def prior_quantiles(log_line,n=2000):
 from scipy.special import ndtr
 p=prior_params(log_line)["mixture"]; w=np.array([x["weight"] for x in p],float); w/=w.sum(); med=np.array([x["median_nm"] for x in p]); sig=np.array([x["sigma"] for x in p]); q=(np.arange(n)+.5)/n
 left=np.full(n,.4); right=np.full(n,max(2.,float(np.max(med*np.exp(8*sig)))+1.))
 for _ in range(70):
  x=(left+right)/2; c=np.sum(w[:,None]*ndtr(np.log(x[None,:]/med[:,None])/sig[:,None]),axis=0); mask=c<q; left[mask]=x[mask]; right[~mask]=x[~mask]
 return (left+right)/2
