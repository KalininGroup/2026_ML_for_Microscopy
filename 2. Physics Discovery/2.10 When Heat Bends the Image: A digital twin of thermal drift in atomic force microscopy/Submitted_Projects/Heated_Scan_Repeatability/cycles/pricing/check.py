"""Unit checks from signed summary arithmetic. No trial or resampling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy_cost as pc
import gate

def main():
    data=pc.load()
    a=pc.audit(data)
    assert a["observed_total_wait_saving_s"]==8122
    assert a["one_replacement_break_even_cooldown_s"]==7866
    assert a["ten_second_advantage_boundary_cooldown_s"]==186
    assert a["exploratory_one_tick_break_even_cooldown_s"]==512
    assert a["empirical_only_cases"]==[dict(empirical_wait_s=368,earliest_safe_s=369,HF_wait_s=380)]
    close=pc.close
    close(pc.sensitivity(data,7866)["empirical_seconds_saved_vs_HF"],0,"crossing")
    close(pc.sensitivity(data,186)["empirical_seconds_saved_vs_HF"],10,"10 s threshold")
    u=pc.sensitivity(data,a["one_percent_throughput_boundary_cooldown_s"])
    close(u["empirical_jobs_h"]/u["HF_or_four_jobs_h"],1.01,"1% threshold")
    close(pc.sensitivity(data,512)["empirical_seconds_saved_vs_plus_one"],0,"one tick")
    close(pc.sensitivity(data,414)["empirical_seconds_saved_vs_HF"],9.703125,"point")
    close(pc.sensitivity(data,414,reject=0.)["empirical_seconds_saved_vs_HF"],8122/768,"free")
    close(pc.sensitivity(data,414,retry_failure=.5)["empirical_seconds_saved_vs_HF"],
          (8122-2*670)/768,"repeated retries")
    close(pc.sensitivity(data,414,reject=.5,retry_failure=.5)["empirical_seconds_saved_vs_HF"],
          (8122-670)/768,"fractions")
    for kw in (dict(cooldown=-1),dict(cooldown=0,retry_failure=1),dict(cooldown=0,reject=2)):
        try:pc.sensitivity(data,**kw)
        except ValueError:pass
        else:raise AssertionError(kw)
    assert gate.exact_zero_events_n(.01)==299
    assert gate.mean_lower([-3,0,1],3)==-3
    close(gate.mean_lower([1]*20,3),4*.05**(1/20)-3,"mean lower identity")
    for c in (0,186,414,7866):
        val=gate.illustration(data,c)
        close(val["paired_mean_s"],pc.sensitivity(data,c)["empirical_seconds_saved_vs_HF"],
              "paired and aggregate values disagree")
    print("PASS paired thresholds, elapsed times, delayed-release screen, retry costs, risk rules and invalid-input checks")

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    main()
