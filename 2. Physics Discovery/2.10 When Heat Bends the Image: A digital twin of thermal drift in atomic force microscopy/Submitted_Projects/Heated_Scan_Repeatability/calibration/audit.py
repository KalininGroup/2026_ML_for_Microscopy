"""One offline audit of a completed, fixed panel. No imports from the experiment."""
import os, sys, time
from pathlib import Path

if not __debug__: raise RuntimeError("Run the verifier without -O")
here = Path(__file__).resolve().parent
root = here
study = root / "protocol" / "study"
raw = root / "data"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import csv, struct, hashlib, json, math, zlib, statistics as st
import numpy as np

sha = lambda b: hashlib.sha256(b).hexdigest()
read = lambda p: json.loads(p.read_text())
def records(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def fingerprint(x):
    return sha(json.dumps(x, sort_keys=True, allow_nan=False).encode())


# Exact exceptions for local execution records and administrative text.
_DISTRIBUTION = {
  "protocol/launch.py": [
    "453be5ea7c1b18cf17a8a2caf2b9401faa3977270bc4ba7d44cd98fc6e0508a5",
    None
  ],
  "protocol/run.sh": [
    "e78bbdfdf2c4a74e4525bc7fe1eab3cd336aedb910b1415679b2108b7822e0f3",
    None
  ],
  "protocol/study/budget.json": [
    "c5823bca8734126d09f19bf956b31a9577ebb13c2cdf07babc3d7065042f7b77",
    None
  ],
  "protocol/study/grant.json": [
    "46c2c2fa7277dcc78688360099cb881fc887108f6594582a0fe18121375ae626",
    None
  ],
  "protocol/study/progress.log": [
    "e87607d70b4139a9b97a2ec336ee9eeec840ea8d4b8cbb8a1bc5ec1915e38fbb",
    None
  ]
}

def exported_record(path, expected):
    from hashlib import sha256
    base = Path(__file__).resolve().parents[0]
    key = path.resolve().relative_to(base).as_posix()
    if key not in _DISTRIBUTION:
        return False
    original, published = _DISTRIBUTION[key]
    if original != expected:
        raise ValueError("Unexpected historical digest for " + key)
    if published is None:
        if path.exists() or path.is_symlink():
            raise ValueError("Unexpected administrative file " + key)
    elif sha256(path.read_bytes()).hexdigest() != published:
        raise ValueError("Changed public text " + key)
    return True

digest = "b292fceb3e2475a4ba2c7ad4e8d7ec7a64fb0f737f066b93546e035eb0fc94ee"
assert sha((study/"complete.sha256").read_bytes()) == digest
for manifest, base in [("complete.sha256",study), ("trial.sha256",study), ("design.sha256",study.parent)]:
    for line in (study/manifest).read_text().splitlines():
        hashval, name = line.split()
        if not exported_record(base/name, hashval):
            assert sha((base/name).read_bytes()) == hashval
assert '9bc9a8d0547ca71e27cc66a9c4970025c1943f51d0d77349f2a56f262269997b' == sha((study/"design.sha256").read_bytes())
directory = here / "protocol" / "index.csv"
assert sha(directory.read_bytes()) == sha((study.parent/"index.csv").read_bytes())
index = [a for a in records(directory) if "/10_Calibrations/Calibration " in a["member"]]
assert len(index) == 50 and index == sorted(index, key=lambda a:a["member"])
events = iter(map(json.loads, (study/"sealed-prefixes.jsonl").read_text().splitlines()))
errors = {}

def equality(group,x,y):
    d = abs(float(x)-float(y))
    assert math.isfinite(d)
    errors[group] = max(errors.get(group,0.),d)

def event(i,stage):
    entry = next(events)
    assert (entry["i"],entry["stage"]) == (i,stage)
    return entry

def check_event(e,forecasts):
    assert set(e["forecasts"]) == set(forecasts)
    for name,pred in forecasts.items():
        observed, flag = e["forecasts"][name]
        assert not flag
        equality("forecast_"+name, observed,pred)

def extract(phase,first,end):
    metadata = read(raw/(phase+".json"))
    assert metadata["directory_sha256"]=="18c041dc8652d692616cd163895f92946c15be10651a0cbd03b3292c64f6b47c"
    assert metadata["range"] == ([98,280851] if phase=="setup" else [280852,1402679])
    buf=(raw/(phase+".bin")).read_bytes()
    assert sha(buf)==metadata["sha256"]
    assert len(buf)==1+metadata["range"][1]-metadata["range"][0]
    pos=0
    for n in range(first,end):
        item=index[n]
        assert pos+metadata["range"][0] == int(item["local_header_offset"])
        sig,ver,fl,method,t,d,crc,k,m,name_len,extra=struct.unpack_from("<4s5H3I2H",buf,pos)
        assert sig==b"PK\x03\x04" and (fl,method,extra)==(0,8,0)
        pos+=30
        assert buf[pos:pos+name_len].decode("ascii")==item["member"]
        pos+=name_len
        assert (k,m,crc)==(int(item["compressed_bytes"]),int(item["uncompressed_bytes"]),int(item["crc32"],16))
        data=zlib.decompress(buf[pos:pos+k],wbits=-15)
        assert m==len(data)==167352 and zlib.crc32(data)==crc
        pos+=k
        yield n+1,data
    assert pos == len(buf)

def row(line):
    data=tuple(map(float,line.split()))
    assert len(data)==6 and all(map(math.isfinite,data))
    return data[2],data[3]

def intercept(rows,level,base,offset):
    sel=[(a-level,(z-base)*1.e9,k) for k,(z,a) in enumerate(rows,offset+1) if abs(a-level)<2000]
    x,y,p=zip(*sel)
    assert len(x)>=45 and min(x)<=-1000 and max(x)>=1000
    reg=st.linear_regression(x,y)
    assert -.004<=reg.slope<=-.001
    return reg.intercept,reg.slope,len(x),min(p),max(p)

def past_predictions(central):
    z=central[-1]
    smooth=central[0]
    for x in central[1:]:
        smooth=st.fmean((x,smooth))
    reg=st.linear_regression(range(-5,0),central[-5:])
    return dict(no_change=0,last=z,median3=st.median(central[-3:]),secant=z+(z-central[-2]),
                median_velocity=z+st.median([b-a for a,b in zip(central[-4:-1],central[-3:])]),
                smooth=smooth,trend5=reg.intercept)

def early_predictions(high,slope,highs,central):
    shift=[c-h for h,c in zip(highs,central)]
    affine=st.linear_regression(highs[:10],central[:10])
    return dict(prefix_first=high+shift[0],prefix_setup=high+st.median(shift[:10]),
                prefix_recent=high+shift[-1],prefix_last5=high+st.median(shift[-5:]),
                prefix_running=high+st.median(shift),prefix_affine=affine.intercept+affine.slope*high,
                prefix_linear=high-8400*slope)

targets=records(study/"targets.csv")
assert len(targets)==50
highs,central,lows,windows,previous,answers,archive_history=[],[],[],[],[],[],[]
for phase,first,end in [("setup",0,10),("test",10,50)]:
    for i,data in extract(phase,first,end):
        if i>10:
            bef=past_predictions(central)
            b=event(i,"before")
            assert b["past_digest"]==fingerprint(archive_history)
            check_event(b,bef)
        lines=data.splitlines()
        assert len(lines)==1101
        front=list(map(row,lines[:450]))
        if i==1:
            base=front[0][0]
        hi=intercept(front,12000,base,0)
        if i>10:
            early=early_predictions(hi[0]-ref,hi[1],highs,central)
            p=event(i,"early")
            assert p["points"]==450 and p["prefix_digest"]==sha(b"\n".join(lines[:450]))
            check_event(p,early)
            answers.append({**bef,**early})
            previous.append(central[-1])
        back=list(map(row,lines[450:]))
        mid=intercept(back,3600,base,450)
        low=intercept(back,-4800,base,450)
        if i==1:
            ref=mid[0]
        highs.append(hi[0]-ref)
        central.append(mid[0]-ref)
        lows.append(low[0]-ref)
        step=(back[-1][0]-front[0][0])*1e9/1100
        windows.append((hi[3],hi[4],mid[3],mid[4],low[3],low[4],step,(front[-1][0]-front[0][0])*1e9))
        a=targets[i-1]
        assert (a["split"],int(a["i"]),a["sha256"])==(phase,i,sha(data))
        cast={key:(val if key in ("split","sha256") else int(val) if key=="i" or key.startswith("n_") else float(val))
              for key,val in a.items()}
        assert event(i,"grade")["target_digest"]==fingerprint(cast)
        archive_history.append([cast[key+"_nm"] for key in ("high","central","low")])
        for key,fitted in zip(("high","central","low"),(hi,mid,low)):
            equality("intercept",a[key+"_nm"],fitted[0]-ref)
            assert fitted[2]==int(a["n_"+key])
        equality("step",a["mean_step_nm"],step)
assert next(events,None) is None and len(answers)==40
windows=np.asarray(windows[10:])
assert np.all(windows[:,1]<=450) and np.all(windows[:,2]>450)
all_methods=list(answers[0])
assert len(all_methods)==14
paired=records(study/"paired.csv")
assert len(paired)==560
for a in paired:
    j=int(a["file"])-11
    y=central[j+10]
    pred=answers[j][a["method"]]
    assert a["fallback"]=="0" and a["valid"]=="1"
    for field,val in [("target_nm",y),("last_nm",previous[j]),("forecast_nm",pred),("loss_nm",abs(pred-y))]:
        equality("paired_"+field,a[field],val)
assert len(set((a["method"],a["file"]) for a in paired))==560
summary=read(study/"summary.json")
assert summary["data"]==read(raw/"test.json")
assert summary["valid_n"]==40 and summary["independent_sessions"]==1
secondary=st.median(l-h for h,l in zip(highs[:10],lows[:10]))
equality("side",summary["secondary_low_level_MAE_nm"],st.fmean(abs(l-h-secondary) for h,l in zip(highs[10:],lows[10:])))
losses,means,within,p90={},{},{},{}
table=records(study/"table.csv")
assert len(table)==14
for a in table:
    m=a["method"]
    preds=[ans[m] for ans in answers]
    err=[x-y for x,y in zip(preds,central[10:])]
    loss=list(map(abs,err))
    changes=[(p-z,y-z) for p,y,z in zip(preds,central[10:],previous) if abs(y-z)>.20]
    stats=dict(available=40,fallbacks=0,current_points=450 if m in early else 0,
               MAE_nm=st.fmean(loss),median_nm=st.median(loss),bias_nm=st.fmean(err),
               rms_nm=math.sqrt(st.fmean(e*e for e in err)),p90_nm=st.quantiles(loss,n=10,method="inclusive")[8],
               max_nm=max(loss),within_half_nm=sum(x<=.5 for x in loss),first20_nm=st.fmean(loss[:20]),
               last20_nm=st.fmean(loss[20:]),changes=len(changes),opposite=sum(x*y<0 for x,y in changes),
               no_direction=sum(x==0 for x,y in changes))
    assert set(stats)==set(a)-{"method"}
    for k,v in stats.items():
        equality("table_"+k,a[k],v)
    losses[m]=np.array(loss)
    means[m]=stats["MAE_nm"]
    within[m]=stats["within_half_nm"]
    p90[m]=stats["p90_nm"]
starts=np.random.Generator(np.random.PCG64(140635377831)).integers(0,40,size=(10000,8))
resampled={}
for m,v in losses.items():
    block_means=np.array([st.fmean((list(v)+list(v))[k:k+5]) for k in range(40)])
    resampled[m]=block_means[starts].mean(axis=1)
comp=[]
for c in summary["comparison"]:
    m=c["method"]
    group=bef if c["against"]=="before" else early
    rivals=[other for other in group if other!=m]
    best=min(rivals,key=means.get)
    assert c["strongest"]==best
    margin=losses[best]-losses[m]
    wins=sum(margin>0)
    ties=sum(margin==0)
    assert (c["wins"],c["losses"],c["ties"])==(wins,40-wins-ties,ties)
    rel=st.fmean(margin)/means[best]
    equality("advantage",c["average_advantage_nm"],st.fmean(margin))
    equality("relative",c["relative_advantage"],rel)
    delta=np.minimum.reduce([resampled[k] for k in rivals])-resampled[m]
    q=st.quantiles(delta,n=40,method="inclusive")
    interval=[float(q[0]),float(q[-1])]
    for v,w in zip(interval,c["block_interval_nm"]):
        equality("interval",v,w)
    passes=(rel>=.10 and p90[m]<=p90["last"]) if m=="median3" else (
        (rel>=.25 and within[m]>=within[best]) if group is bef else rel>=.10)
    assert c["passes"]==passes
    comp.append(dict(method=m,control=best,mean_gain_nm=st.fmean(margin),win_loss_tie=list(map(int,(wins,40-wins-ties,ties))),interval=interval,passed=passes))
print(json.dumps(dict(digest=digest,nice=(os.getpriority(os.PRIO_PROCESS,0) if hasattr(os,"getpriority") else None),methods=means,within=within,comparison=comp,
      min_max_test_windows_and_steps=np.vstack((windows.min(axis=0),windows.max(axis=0))).tolist(),
      max_abs_diff=errors,cpu=time.process_time()),indent=2),flush=True)
assert max(errors.values()) < 1e-6
print("PASS")
