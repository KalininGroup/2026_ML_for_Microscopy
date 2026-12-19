"""Aggregate every attempt and resample independent groups, never individual detections."""
from collections import defaultdict
import numpy as np
import compare

BOOT_SEED = 1927381
DRAWS = 10000
ARMS = ("direct", "completed")


def evaluate(record, truth, prices):
    """Evaluate only after the complete prediction ledger has been sealed."""
    rows = []
    for arm in ARMS:
        out = record[arm]
        withheld = out["status"] == "withheld"
        for rule in ("cutoff", "top40", "top150"):
            ranked = out["ranked"][:out["flags"] if rule == "cutoff" else int(rule[3:])]
            positions = [{"x_px": x, "y_px": y} for x, y, _ in ranked]
            m = compare.metrics(positions, truth)
            calls = len(ranked)
            if m["hits"] + m["false_calls"] != calls or m["hits"] + m["misses"] != len(truth):
                raise ArithmeticError("Matching totals disagree")
            ms = record["mask_ms"] + record["packet_ms"] + out["attempt_ms"]
            positive = bool(len(truth))
            quality = bool(positive and not withheld and calls and m["precision"] >= .90
                           and m["recall"] >= .75)
            price = (ms + prices["review"]*calls + prices["false"]*m["false_calls"]
                     + prices["miss"]*m["misses"] + prices["withdraw"]*int(withheld))
            shared = {k:record[k] for k in ("field_id","group","fraction","stress","positions",
                      "support_sha256","observed_sha256","mask_ms","packet_ms","first")}
            rows.append(dict(**shared, arm=arm, rule=rule, status=out["status"],
                reason=out.get("reason",""), calls=calls, **m, positive=int(positive),
                success=int(quality), blank=int(not positive),
                blank_alert=int(not positive and calls > 0),
                unresolved_blank=int(not positive and withheld),
                withheld=int(withheld), readout_ms=out["readout_ms"], attempt_ms=out["attempt_ms"],
                compute_ms=ms, priced_ms=price))
    return rows


def div(a,b):
    return a/b if b else None


def pool(rows):
    counts = {k:sum(r[k] for r in rows) for k in ("positions","truth","hits","false_calls","misses",
              "calls","positive","success","blank","blank_alert","unresolved_blank","withheld")}
    h,c,t = counts["hits"], counts["calls"], counts["truth"]
    timings = [r["compute_ms"] for r in rows]
    return dict(views=len(rows), groups=len({r["group"] for r in rows}), **counts,
        precision=div(h,c), recall=div(h,t), f1=div(2*h,c+t),
        mean_error_px=div(sum((r["mean_error_px"] or 0)*r["hits"] for r in rows),h),
        positive_pass_fraction=div(counts["success"],counts["positive"]),
        blank_incident_fraction=div(counts["blank_alert"]+counts["unresolved_blank"],counts["blank"]),
        mean_calls=float(c/len(rows)), mean_compute_ms=float(np.mean(timings)),
        median_compute_ms=float(np.median(timings)), p95_compute_ms=float(np.percentile(timings,95)),
        mean_readout_ms=float(np.mean([r["readout_ms"] for r in rows])),
        mean_priced_ms=float(np.mean([r["priced_ms"] for r in rows])))


def bootstrap(rows):
    """Percentile sensitivity for paired micro-F1. Weight each group once per draw."""
    groups = sorted({r["group"] for r in rows})
    if len(groups)<2:
        return None,None,0
    gidx={g:i for i,g in enumerate(groups)}
    totals=np.zeros((len(groups),2,3))
    for r in rows:
        totals[gidx[r["group"]], ARMS.index(r["arm"])] += [r["hits"], r["calls"], r["truth"]]
    rng=np.random.default_rng(BOOT_SEED)
    chunks=[]
    step=max(1,min(512,1000000//len(groups)))
    for i in range(0,DRAWS,step):
        n=min(step,DRAWS-i)
        weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=n)
        a=(weights@totals.reshape(len(groups),6)).reshape(n,2,3)
        den=a[:,:,1]+a[:,:,2]
        ok=np.all(den>0,axis=1)
        f=2*a[ok,:,0]/den[ok]
        chunks.append(f[:,0]-f[:,1])
    diff=np.concatenate(chunks)
    # Avoid conditioning the interval on a nonempty subset of resamples.
    if len(diff)!=DRAWS:
        return None,None,len(diff)
    lo,hi=np.percentile(diff,[2.5,97.5])
    return float(lo),float(hi),len(diff)


def summarize(views):
    buckets=defaultdict(list)
    for v in views:
        for condition in (v["stress"],"pooled"):
            buckets[(v["fraction"],condition,v["rule"])].append(v)
    summary=[];paired=[]
    for (pct,stress,rule),vs in buckets.items():
        key=dict(fraction=pct,stress=stress,rule=rule)
        tables=[]
        for arm in ARMS:
            tab=pool([v for v in vs if v["arm"]==arm])
            summary.append(dict(**key,arm=arm,**tab))
            tables.append(tab)
        x,y=tables
        if any(x[k]!=y[k] for k in ("positions","truth","views","groups","positive","blank")):
            raise ArithmeticError("Unpaired acquisition denominators")
        lo,hi,n=bootstrap(vs)
        diff={k:None if x[k] is None or y[k] is None else x[k]-y[k] for k in
              ("hits","misses","false_calls","calls","withheld","precision","recall","f1",
               "mean_error_px","mean_compute_ms","mean_priced_ms")}
        paired.append(dict(**key,**diff,groups=x["groups"],views=x["views"],
                           f1_low=lo,f1_high=hi,valid_bootstrap=n,
                           identical_review_count=all(r["calls"]==s["calls"] for r,s in zip(
                               [v for v in vs if v["arm"]=="direct"],[v for v in vs if v["arm"]=="completed"]))))
    return summary,paired


def joint(views):
    """Require both stresses on the same source field, summarize by group."""
    by_field=defaultdict(list)
    for r in views:
        if r['rule']=='cutoff':
            by_field[(r['fraction'],r['arm'],r['group'],r['field_id'])].append(r)
    result={}
    for (p,a,g,field_id),pair in by_field.items():
        if len(pair)!=2 or {r['stress'] for r in pair}!={'clean','read_noise'}:
            raise ArithmeticError('Missing stress partner')
        if pair[0]['support_sha256']!=pair[1]['support_sha256'] or pair[0]['truth']!=pair[1]['truth']:
            raise ArithmeticError('Inconsistent paired reference or support')
        d=result.setdefault((p,a,g),dict(fraction=p,arm=a,group=g,fields=0,positives=0,
            positive_pass_both=0,intact=0,blank_incident_either=0,withdrawn_either=0))
        d['fields']+=1
        d['positives']+=pair[0]['positive']
        d['positive_pass_both']+=int(all(r['success'] for r in pair))
        d['intact']+=pair[0]['blank']
        d['blank_incident_either']+=int(any(r['blank_alert'] or r['unresolved_blank'] for r in pair))
        d['withdrawn_either']+=int(any(r['withheld'] for r in pair))
    return list(result.values())
