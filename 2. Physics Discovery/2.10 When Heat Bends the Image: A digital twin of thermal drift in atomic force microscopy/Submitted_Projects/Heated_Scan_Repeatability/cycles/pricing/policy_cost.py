"""Saved-summary audit and loss sensitivity for heaters15. Pure standard library.

No twin, raw sensor data, trial scripts, randomness or external calls. The only
accepted archive is identified by the completed heater study's pinned digest.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ARCHIVE = Path(__file__).resolve().parent.parent/"histories"
PIN = "b1a933fd42a287fbfa71d1e0ce252a7a41c289e3766b07d98eaf09ab4fa48b35"
CYCLE = 256
N = 768
CAP = 1800
METHODS = ("fixed","fixed99","command","empirical_model","NE","four","four_now",
           "HF","empirical_NE","empirical_max","empirical_max_plus_one")
ALTERNATIVE = "empirical_max"
POSTHOC = "empirical_max_plus_one"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    require(path.is_file() and not path.is_symlink(), "Expected regular file "+path.name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(root):
    """Verify only explicitly authorized summaries and their receipt chain."""
    def check(name, expected):
        require(digest(root/name)==expected,"Heater archive mismatch: "+name)
    def records(name):
        return {line.split("  ",1)[1]:line.split("  ",1)[0]
                for line in (root/name).read_text(encoding="ascii").splitlines()}
    check("complete.sha256", PIN)
    check("trial.sha256", records("complete.sha256")["trial.sha256"])
    trial=records("trial.sha256")
    for name in ("actions.sha256","outcomes.csv","oracle.csv","comparison.csv","summary.json"):
        check(name,trial[name])
    actions=records("actions.sha256")
    for name in ("releases.csv","training.csv","trained.json"):
        check(name,actions[name])


def close(x, y, note):
    require(math.isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-10), note)


def load(root=ARCHIVE):
    root=Path(root)
    verify_archive(root)
    def table(name):
        with (root/name).open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))
    release=table("releases.csv")
    oracle=table("oracle.csv")
    setup=table("training.csv")
    reported={row["method"]:row for row in table("outcomes.csv")}
    comparison={row["group"]:row for row in table("comparison.csv")}
    cuts=json.loads((root/"trained.json").read_text(encoding="utf-8"))
    stats=json.loads((root/"summary.json").read_text(encoding="utf-8"))
    require(stats["n"]==len(release)==len(oracle)==N and stats["monotonicity_unproven"]==0,
            "Expected all archived safe-time proofs")
    require(all(int(x["id"])==int(y["case"])==k and y["monotone"]=="True"
                for k,(x,y) in enumerate(zip(release,oracle))),"Unmatched or unordered saved cases")
    require(len(setup)==512 and all(x["monotone"]=="True" for x in setup),"Unexpected setup")
    for key in (ALTERNATIVE,"empirical_NE","empirical_model"):
        minimum=min(float(row[key]) for row in setup)
        require(cuts["cuts"][key]==math.nextafter(minimum,-math.inf),"Unexpected setup threshold")
    require(cuts["maximum"]==max(int(row["required"]) for row in setup),"Unexpected fixed rule")
    prior=tuple(int(x["prior_s"])for x in release)
    boundary=tuple(int(x["first_safe_s"])for x in oracle)
    wait={name:tuple(int(x[name])for x in release)for name in METHODS if name!=POSTHOC}
    require(wait["four"]==wait["four_now"]==wait["HF"],"Four channel control differs")
    require(wait["empirical_NE"]==wait[ALTERNATIVE],"Empirical releases differ")
    # Exploratory replay of a one-tick delay from already monotone safe-time records.
    # No peak at the new tick is calculated or claimed.
    wait[POSTHOC]=tuple(w+1 for w in wait[ALTERNATIVE])
    bad={}
    for name,seq in wait.items():
        require(all(0<=w<=CAP for w in seq),"Unsupported censored wait")
        bad[name]=tuple(int(w<limit)for w,limit in zip(seq,boundary))
        if name==POSTHOC:continue
        old=reported[name]
        require(int(old["n"])==N and int(old["missing"])==0,"Missing archived launch")
        require(sum(bad[name])==int(old["early_or_missing"]),"Incorrect failure count")
        close(statistics.mean(seq),float(old["mean_wait_s"]),"Incorrect wait mean")
        close(3600*(N-sum(bad[name]))/(sum(prior)+sum(seq)+N*CYCLE),
              float(old["valid_pairs_h"]),"Incorrect archived throughput")
    gap=tuple(h-e for h,e in zip(wait["HF"],wait[ALTERNATIVE]))
    require(min(gap)>0,"Cost sensitivity assumes earlier empirical decisions in each pair")
    close(statistics.mean(gap),-float(comparison["adaptive"]["saved_mean_s"]),"Incorrect matched gain")
    return {"prior":prior,"wait":wait,"truth":boundary,"bad":bad,"reported":reported,
            "gap":gap,"setup_n":len(setup),"comparison":comparison}


def price(record, name, cooldown, reject=1., retry_failure=0., other=0.):
    """Each rejected first scan incurs one replacement and independent possible further retries.

    Adjustments are deterministic scenarios. No follow-up scan was observed.
    """
    require(all(math.isfinite(z) for z in (cooldown,reject,retry_failure,other)) and
            cooldown>=0 and other>=0 and 0<=reject<=1 and 0<=retry_failure<1,
            "Expected nonnegative seconds and valid retry probabilities")
    n=len(record["prior"])
    misses=sum(record["bad"][name])
    wait=record["wait"][name]
    first_total=sum(record["prior"])+n*CYCLE+sum(wait)
    additional=misses*reject/(1.-retry_failure)
    complete_total=first_total+additional*(CYCLE+cooldown+other)
    old=record["reported"].get(name)
    return dict(policy=name,status="posthoc_saved_boundary_only" if old is None else "archived",
                histories=n,mean_wait_s=sum(wait)/n,early=misses,
                upper95_archived=float(old["upper95"]) if old is not None else None,
                mean_first_pair_s=first_total/n,valid_pairs_per_h_no_rework=3600*(n-misses)/first_total,
                cooldown_s=cooldown,rejected_fraction=reject,retry_failure=retry_failure,
                other_cost_s=other,
                mean_extra_pixels_per_job=16384*additional/n,
                mean_completed_job_s=complete_total/n,pairs_per_h_if_recovered=3600*n/complete_total)


def sensitivity(record,cooldown,reject=1.,retry_failure=0.,other=0.):
    p=lambda name:price(record,name,cooldown,reject,retry_failure,other)
    h=p("HF")
    e=p(ALTERNATIVE)
    one=p(POSTHOC)
    f=p("fixed")
    penalty=reject*(CYCLE+cooldown+other)/(1.-retry_failure)
    gap=statistics.mean(record["gap"])
    return dict(cooldown_s=cooldown,extra_per_premature_s=penalty,
                excess_premature_break_even_pct=None if penalty==0 else 100*gap/penalty,
                empirical_seconds_saved_vs_HF=h["mean_completed_job_s"]-e["mean_completed_job_s"],
                empirical_seconds_saved_vs_plus_one=one["mean_completed_job_s"]-e["mean_completed_job_s"],
                empirical_jobs_h=e["pairs_per_h_if_recovered"],
                plus_one_jobs_h_posthoc=one["pairs_per_h_if_recovered"],
                HF_or_four_jobs_h=h["pairs_per_h_if_recovered"],
                fixed_jobs_h=f["pairs_per_h_if_recovered"])


def audit(record):
    """Paired descriptive effects; no new population-level selection claims."""
    bad=record["bad"]
    wait=record["wait"]
    e,h=bad[ALTERNATIVE],bad["HF"]
    surplus=sum(e)-sum(h)
    gains=record["gap"]
    incident=[i for i,(u,v) in enumerate(zip(e,h)) if u and not v]
    n=len(h)
    n0=record["setup_n"]
    one_tick_avoided=sum(e)-sum(bad[POSTHOC])
    require(surplus>0 and one_tick_avoided>0,"No positive break-even denominator")
    base_HF=price(record,"HF",0)["mean_first_pair_s"]
    base_empirical=price(record,ALTERNATIVE,0)["mean_first_pair_s"]
    require(sum(h)==0,"Throughput ratio crossovers here assume no HF rework")
    flags=[dict(empirical_wait_s=wait[ALTERNATIVE][i],earliest_safe_s=record["truth"][i],
                HF_wait_s=wait["HF"][i]) for i in incident]
    return dict(archive_complete_sha256=PIN,n=n,setup=n0,prior_mean_s=statistics.mean(record["prior"]),
                observed_wait_saving_per_job=statistics.mean(gains),
                observed_total_wait_saving_s=sum(gains),
                wait_saving_range_s=[min(gains),max(gains)],
                identical_HF_four_four_now=wait["HF"]==wait["four"]==wait["four_now"],
                identical_empirical_max_NE=wait[ALTERNATIVE]==wait["empirical_NE"],
                empirical_only_early=len(incident),HF_only_early=sum(v and not u for u,v in zip(e,h)),
                empirical_only_cases=flags,
                empirical_first_run_max_peak_nm=float(record["reported"][ALTERNATIVE]["max_peak_nm"]),
                one_replacement_break_even_total_s=sum(gains)/surplus,
                one_replacement_break_even_cooldown_s=sum(gains)/surplus-CYCLE,
                ten_second_advantage_boundary_cooldown_s=(sum(gains)-10*n)/surplus-CYCLE,
                one_percent_throughput_boundary_cooldown_s=n*(base_HF/1.01-base_empirical)/surplus-CYCLE,
                no_retry_excess_failure_break_even=statistics.mean(gains)/base_HF,
                exploratory_one_tick_break_even_cooldown_s=n/one_tick_avoided-CYCLE,
                setup_rank_marginal_premature_cap=1./(n0+1),
                setup_rank_conditional_upper95=1.-.05**(1/n0),
                setup_rank_both_rules_bonferroni_upper95=1.-.025**(1/n0))


def emit(rows):
    wr=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    wr.writeheader()
    for row in rows:
        wr.writerow({k:format(x,".12g") if isinstance(x,float) else x for k,x in row.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    parser.add_argument("--cooldown",type=float,default=414.,help="extra cooling, seconds")
    parser.add_argument("--reject",type=float,default=1.,help="fraction of early releases rejected")
    parser.add_argument("--retry-failure",type=float,default=0.,help="conditional failure probability per retry")
    parser.add_argument("--other",type=float,default=0.,help="additional penalty per replacement, seconds")
    parser.add_argument("--mode",choices=("policies","sensitivity","audit"),default="policies")
    a=parser.parse_args()
    r=load(a.archive)
    if a.mode=="audit":
        print(json.dumps(audit(r),indent=2,allow_nan=False))
    elif a.mode=="sensitivity":
        emit([sensitivity(r,c,a.reject,a.retry_failure,a.other)
              for c in (0,60,120,256,300,414,512,600,900,1200,1800,3600,7200,7866,10800)])
    else:
        emit([price(r,k,a.cooldown,a.reject,a.retry_failure,a.other)for k in METHODS])


if __name__=="__main__":
    main()
