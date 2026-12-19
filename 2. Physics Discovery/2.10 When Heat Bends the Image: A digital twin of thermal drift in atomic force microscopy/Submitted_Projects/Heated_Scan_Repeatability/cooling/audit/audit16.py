"""Verify released 16C tally records without trial, fit or policy imports."""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from hashlib import sha256
from io import StringIO,BytesIO
import argparse,csv,json,time,shutil,math
from functools import lru_cache
import numpy as np
from scipy.special import betainc

HERE=Path(__file__).resolve().parent
SRC=HERE.parent
TRIAL=SRC/"study"
CAP=1800
SCORES="fixed nom_wait nominal slope30 NE maximum ridge16 physics16 decay30 decay60 decay_history hybrid".split()
PRIOR="command NE_box four HF".split()
def guard():
    if time.process_time()>240:
        raise RuntimeError("Resource guard")

# Exact exceptions for local execution records and administrative text.
_DISTRIBUTION = {
  "launch.py": [
    "82a90363a1a8411927244fd884eb41b88db3fc3c80bf8c18e6b9c28d8973395a",
    None
  ],
  "run.sh": [
    "a4e0c80c8bafb1696bd46dc131746f321e82fe6f3043d718ddbe399846a8ccbe",
    None
  ],
  "study/budget.json": [
    "64435f4bc01863ec6d8b7b4531053b4f1fb2580a9228f5ec9a7238f3b7d4c252",
    None
  ],
  "study/grant.json": [
    "14c4ed040dc7c1d81101ed197347860900eb706e860ff03441eece80c7817568",
    None
  ],
  "study/progress.log": [
    "2f054d1117b29c0901ba2c7ee0e43cc04787b7dce871e8436211baf5ab9ba483",
    None
  ]
}

def exported_record(path, expected):
    from hashlib import sha256
    base = Path(__file__).resolve().parents[1]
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

def sealed(digest):
    book={}
    def read(path,target):
        if exported_record(path,target):return
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=target:
            raise ValueError(f"Changed record: {path.name}")
        if path.name.endswith(".sha256"):
            base=SRC if path.name=="design.sha256" else path.parent
            for line in raw.decode().splitlines():
                d,k=line.split(maxsplit=1)
                assert (base/k).resolve().is_relative_to(SRC.resolve())
                read(base/k,d)
        else:
            book[str(path.relative_to(SRC))]=raw
    read(TRIAL/"complete.sha256",digest)
    return book
def close(a,b,tol=1e-8):
    v=np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))
    assert v<tol,(v,a,b)
def csv_rows(book,k):
    return list(csv.DictReader(StringIO(book["study/"+k].decode())))
def get(book,k):
    return json.loads(book["study/"+k])
def archive(book,k):
    return np.load(BytesIO(book["study/"+k]),allow_pickle=False)
@lru_cache(None)
def upper(k,n,tail=.05):
    if k>=n:return 1.
    a,b=0.,1.
    for _ in range(60):
        m=(a+b)/2
        cdf=betainc(n-k,k+1,1-m)
        if cdf>tail:a=m
        else:b=m
    return b
def rank_check(book):
    lock=get(book,"rules.json")
    f=get(book,"fit.json")
    assert f["n"]==512 and f["fit"]["histories"]==512
    assert set(lock["thresholds"])==set(SCORES)
    # Lower-tail probabilities at the chosen rank and its successor.
    p=.99**2048;tail=p;k=1
    while True:
        p*=(2049-k)/k*(.01/.99)
        if (tail+p)*12>.05:break
        tail+=p;k+=1
    assert k==lock["rank"]
    close(tail*12,lock["alpha"])
    with archive(book,"calibration.npz") as rec:
        assert rec["scores"].tolist()==SCORES
        Z=rec["min_unsafe"]
        assert Z.shape==(2048,12) and not np.isnan(Z).any()
        for j,score in enumerate(SCORES):
            threshold=lock["thresholds"][score]
            assert threshold==sorted(Z[:,j])[k-1] and (Z[:,j]<threshold).sum()<k
    return lock

def panel(book,key,n,offset,locked,approved):
    guard()
    csv=csv_rows(book,key+"-waits.csv")
    audit=csv_rows(book,key+"-audit.csv")
    stats=csv_rows(book,key+"-outcomes.csv")
    settings=book["study/"+key+"-inputs.jsonl"].splitlines()
    assert len(csv)==len(audit)==len(settings)==n
    with archive(book,key+"-results.npz") as z:
        names=z["names"].tolist()
        d,eps,bad,duration=(z[k] for k in ("wait","errors_nm","invalid","duration_s"))
    index={x:i for i,x in enumerate(names)}
    assert len(index)==len(names)==(35 if key=="test" else 38)
    assert d.shape==eps.shape==bad.shape==duration.shape==(n,len(names))
    assert np.all(d>=0) and np.all(d<=CAP+1) and d.dtype.kind in "iu"
    assert [r["method"] for r in stats]==names
    truth=d[:,index["oracle"]]; obs=d[:,index["observer"]]; floor=d[:,index["mechanics_floor"]]
    pre=[]
    for j,raw in enumerate(settings):
        q=json.loads(raw);p=q["profile"]
        info=audit[j]
        assert q["i"]==int(info["i"])==int(csv[j]["i"])==j+offset
        assert p[-1][1]==p[0][1]==0 and p[0][0]==0 and p[-1][0]==int(info["duration_s"])
        assert all(b[0]>a[0] and b[1]>=0 for a,b in zip(p,p[1:]))
        assert .95<=q["rate"]<=1.05 and all(.95<=v<=1.05 for v in q["source"])
        assert all(.95<=v<=1.05 for row in q["loads"] for v in row)
        assert all(abs(v)<=.003 for v in q["bias"])
        if key=="shift":
            assert q["rate"]==(.95,1.05)[j%2]
            assert all(v==(.95,1.05)[j//2%2] for row in q["loads"] for v in row)
        assert [int(csv[j][s]) for s in names]==d[j].tolist()
        assert int(info["oracle"])==truth[j] and int(info["box"])==floor[j]
        assert float(info["box_upper"])<=1 and (not floor[j] or float(info["preceding_witness"])>1)
        pre.append(int(p[-1][0]))
    pre=np.array(pre)
    w=np.minimum(d,CAP)
    expect=w+pre[:,None]+256
    assert np.array_equal(expect,duration)
    assert np.array_equal(np.isnan(eps),d>CAP)
    expected=(d>CAP)|(eps>1.)|(d<truth[:,None])
    assert np.array_equal(expected,bad)
    assert not expected[:,index["oracle"]].any()
    assert np.all(floor>=truth)
    assert np.all(d[:,index["fixed414"]]==414)
    assert np.array_equal(d[:,index["insurance15"]],np.minimum(CAP+1,d[:,index["empirical15"]]+1))
    assert np.array_equal(d[:,index["HF"]],np.minimum(d[:,index["command"]],d[:,index["four"]]))
    for s in SCORES:
        assert np.array_equal(d[:,index["cap_"+s]],np.minimum(d[:,index["raw_"+s]],obs))
    first=math.floor(-locked["thresholds"]["fixed"])+1
    assert np.all(d[:,index["raw_fixed"]]==min(CAP+1,max(0,first)))
    # All policies use the same realized trajectory. Equal waits must have equal errors.
    ids=d.argsort(1)
    sortedw=np.take_along_axis(d,ids,1)
    sortede=np.take_along_axis(eps,ids,1)
    identical=(np.diff(sortedw,axis=1)==0)&(sortedw[:,1:]<=CAP)
    assert np.all(np.diff(sortede,axis=1)[identical]==0.)
    failures=expected.sum(0); valid=n-failures
    total=expect.sum(0); hz=3600*valid/total
    mean=w.mean(0)
    for k,name in enumerate(names):
        rec=stats[k];ne=int(failures[k]);m=int((d[:,k]>CAP).sum())
        vals=dict(n=n,mean_wait_s=mean[k],p95_s=sorted(w[:,k])[math.ceil(.95*(n-1))],
                  max_s=w[:,k].max(),fail=ne,deferred=m,upper95=upper(ne,n),
                  overrun_s=max(0,(truth-w[:,k]).max()),valid_per_hr=hz[k])
        if m<n:vals["worst_nm"]=np.nanmax(eps[:,k])
        if name.startswith("cap_"):vals["upper_family"]=upper(ne,n,.05/12)
        for t,v in vals.items():close(v,rec[t])
    hf=w[:,index["HF"]]
    check=dict(failed_conflicts=sum(int(r["conflicts"])>0 for r in audit),
          nonmonotone=sum(int(r["monotone"])==0 for r in audit),
          largest_release_excess=max(float(r["release_excess"])for r in audit),
          max_direct_gap_nm=max(float(r["direct_gap_nm"])for r in audit),
          max_batch_s=max(float(r["batch_s"])for r in audit),oracle_gap=(floor-truth).mean(),
          earlier_physical_gap=(hf-w[:,index["empirical15"]]).mean(),
          identified80_s=np.maximum(hf-np.maximum(floor,80),0).mean(),max_conditional_gain_s=(hf-floor).mean(),
          observer_overhead=(w[:,index["observer"]]-floor).mean(),earliest_box=floor.min(),
          at_floor=(floor==w[:,index["observer"]]).sum(),below_floor=(w[:,index["observer"]]<floor).sum())
    for t,v in check.items():close(v,approved[t])
    report=dict(n=n,methods=len(names),score_count=int(d.size),cap_identities=n*12,
        max_release_excess=check["largest_release_excess"],oracle_below_floor=int((truth<floor).sum()),
        fallback_wins={s:int((d[:,index["raw_"+s]]>obs).sum()) for s in SCORES},
        empirical_failure_ids={s:[int(j)+offset for j in np.flatnonzero(bad[:,index[s]])]
            for s in ["cap_hybrid","observer","cap_NE","cap_ridge16","empirical15","insurance15"]},
        total_deferrals=int((d>CAP).sum()),max_direct_gap_nm=check["max_direct_gap_nm"],
        actual_upper={name:upper(int(failures[j]),n,.05/12)for j,name in enumerate(names)if name.startswith("cap_")})
    return names, w, d, bad, duration, mean, hz, report


def comparisons(book,plan,panel_data,summary):
    guard()
    names,w,d,bad,duration,means,rates,_=panel_data
    records=csv_rows(book,"comparison.csv")
    pairs=[("observer",PRIOR),("observer",["fixed_rate"]),("observer",["mechanics_floor"]),
           ("observer",["empirical15"]),("observer",["cap_NE"]),
           ("cap_hybrid",["cap_"+s for s in SCORES if s!="hybrid"]),
           ("cap_hybrid",["observer"]),("cap_hybrid",["insurance15"]),
           ("cap_ridge16",["cap_NE"]),("cap_NE",["observer"])]
    assert len(pairs)==len(records)==10 and plan["bootstrap"]==10000
    # Reproduce exactly the registered index bank. No case generation, fit or calibration draws.
    rng=np.random.default_rng(plan["bseed"])
    n=len(w); probabilities=np.full(n,1/n)
    k=len(names)
    matrix=np.column_stack([w,duration,~bad]).astype(float)
    samples=np.empty((10000,3*k))
    digest=sha256()
    for start in range(0,10000,128):
        if start%1024==0:guard()
        ix=rng.multinomial(n,probabilities,size=min(128,10000-start))
        digest.update(ix.astype("<i2").tobytes())
        samples[start:start+len(ix)]=ix@matrix
    waits=samples[:,:k]/n
    speed=3600*samples[:,2*k:]/samples[:,k:2*k]
    checked=[]
    for t,((name,refs),rec) in enumerate(zip(pairs,records)):
        assert name==rec["candidate"] and refs==rec["refs"].split()
        own=names.index(name); controls=[names.index(r)for r in refs]
        closest=min(controls,key=lambda j:means[j]);productive=max(controls,key=lambda j:rates[j])
        assert names[closest]==rec["fastest"]
        delta=w[:,closest]-w[:,own]
        lo,hi=np.percentile(waits[:,controls].min(1)-waits[:,own],[2.5,97.5])
        vl,vh=np.percentile(speed[:,own]-speed[:,controls].max(1),[2.5,97.5])
        fields=dict(faster=int((delta>0).sum()),ties=int((delta==0).sum()),slower=int((delta<0).sum()),
                    seconds=float(delta.mean()),lo95=lo,hi95=hi,valid_gain_per_hr=rates[own]-rates[productive],
                    gain_lo=vl,gain_hi=vh)
        for key,val in fields.items():close(val,rec[key])
        risk=(upper(int(bad[:,own].sum()),n,.05/12)<=.01 and bad[:,own].sum()<=bad[:,closest].sum())
        assert str(bool(risk))==rec["empirical_risk_gate"] and str(bool(lo>5))==rec["over_five"]
        if t==0:
            passed=(lo>5 and not bad[:,own].any() and summary["largest_release_excess"]<=1.e-8 and
                    not summary["below_floor"] and not summary["failed_conflicts"])
            assert bool(passed)==summary["conditional_pass"]
        if t==5:
            assert bool(risk and lo>5 and vl>0 and not (d[:,own]>CAP).any())==summary["hybrid_pass"]
        checked.append(dict(candidate=name,fastest=names[closest],best_valid_rate=names[productive],
            raw_deferrals=int((d[:,own]>CAP).sum()),**fields))
    return checked,digest.hexdigest()


def run(seal):
    guard()

    b=sealed(seal)
    assert seal=="46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"
    assert sha256((SRC/"design.sha256").read_bytes()).hexdigest()=="b21a27f035c9ea0440ca026562ba926aa324bdbf19c1ad4af6c7b680cece938c"
    plan=json.loads(b["cool16.json"])
    assert [plan[k]for k in ("setup","calibrate","test","challenge","target","bseed","max_early_probability")]==[512,2048,4096,512,1,59488350187,.01]
    rules=rank_check(b)
    summary=get(b,"summary.json")
    assessment=panel(b,"test",4096,2560,rules,summary["primary"])
    stress=panel(b,"shift",512,6656,rules,summary["stress"])
    comp,digest=comparisons(b,plan,assessment,summary["primary"])
    guard()
    receipt=dict(complete_sha256=seal,script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        files_verified=len(b),calibration_rank=rules["rank"],calibration_union_upper=rules["alpha"],
        assessment=assessment[-1],stress=stress[-1],contrasts=comp,bootstrap_bank_sha256=digest,
        conditional_pass=summary["primary"]["conditional_pass"],hybrid_pass=summary["primary"]["hybrid_pass"],
        cpu_before_write_s=time.process_time())
    assert receipt["conditional_pass"] and not receipt["hybrid_pass"]
    print("PASS. Rank",rules["rank"],"assessment",assessment[-1]["score_count"],"shift",stress[-1]["score_count"],
          "conditional",receipt["conditional_pass"],"hybrid",receipt["hybrid_pass"],"CPU",time.process_time())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",default="46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257")
    if not __debug__:raise SystemExit("Require assertions")
    run(parser.parse_args().seal)
