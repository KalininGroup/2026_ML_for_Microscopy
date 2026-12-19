#!/usr/bin/env python3
"""Replay conditional brass follow-up using a frozen plan; no instrument connection."""
import argparse
import csv
import json
from pathlib import Path
from afmflow.adaptive_replay import read_run, replay, digest


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True,help='Assistant run folder with frozen plan and retrospective reveal')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--credits',type=int,default=10)
    p.add_argument('--eds-cost',type=int,default=1)
    p.add_argument('--afm-cost',type=int,default=2)
    p.add_argument('--step',action='store_true',help='Pause before each historical evidence query')
    a=p.parse_args()
    if a.out.exists(): p.error('Output directory already exists; choose a fresh path')
    plan,audit,hashes=read_run(a.plan)
    print('HISTORICAL REPLAY ONLY | provisional registration | no stage moves')
    print('Illustrative action credits; not instrument runtime, dose or validated cost.')
    def before(row,action,cost,remaining):
        input(f"ROI {row['priority']} | {action} | cost {cost}, remaining {remaining}. Enter to reveal: ")
    def after(e):
        print(f"ROI {e['priority']:2} | {e['action']:16} | {e['outcome']} | {e['remaining_credits']} credits left\n  {e['detail']}")
    ev,res,stats=replay(plan,audit,credits=a.credits,eds_cost=a.eds_cost,afm_cost=a.afm_cost,before=before if a.step else None,after=after)
    a.out.mkdir(parents=True,exist_ok=False)
    save_csv(a.out/'event_log.csv',ev);save_csv(a.out/'roi_outcomes.csv',res)
    manifest=dict(status='PROVISIONAL HISTORICAL REPLAY; HUMAN REVIEW ONLY',policy='Fixed frozen ROI order; adaptive conditional follow-up only',eds_cost=a.eds_cost,afm_cost=a.afm_cost,**stats,input_sha256=hashes,output_sha256={n:digest(a.out/n) for n in ('event_log.csv','roi_outcomes.csv')},limitations=['Historical joint audit gates chemistry on common AFM coverage; untested is not a negative result.','Credits are user-set illustrative weights, not time or dose; charged even for unavailable evidence queries.','No prospective validation, adaptive reranking, live data acquisition or instrument control.','31.45 nm is an exploratory coarse height-range screen, not roughness.','Registration and stage units remain provisional.'])
    (a.out/'adaptive_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2));print('Saved:',a.out)

if __name__=='__main__':main()
