"""Where does each attempt end? Runs the stored controller from every start of some fields, with the kit's rules, and saves the last setting.
python where_it_stops.py WORKERS FIELD ...      needs the dataset and the stored networks in outputs/3.25/ ; writes results/stops.csv. About 0.6 s for one start."""
import csv, json, sys
from multiprocessing import Pool
import torch
from controller import PICK, ROOT, Controller

FOLDS = {v: f["fold"] for f in json.load(open("../../ext/SEM-FASTGym/configs/folds_cv5.json"))["folds"] for v in f["val"]}
KEEP = {}


def one(a):
    from sem_fastgym.simulator import EpisodeDone, SEMSimulator
    torch.set_num_threads(1); v, s = a
    if v not in KEEP: KEEP.clear(); KEEP[v] = SEMSimulator(ROOT, volume_id=v, max_steps=50, open_world_margin=2), Controller(f"../../outputs/3.25/belief2_lite_f{FOLDS[v]}.pt", PICK[FOLDS[v]])
    sim, ctl = KEEP[v]; sim.reset(volume_id=v, start=s)
    try: ctl(sim)
    except EpisodeDone: pass
    r = sim.result; return [v, *s, *r.final_offset, r.outcome, r.steps]


if __name__ == "__main__":
    from sem_fastgym.simulator import SEMSimulator
    jobs = [(f"vol_{int(k):02d}", tuple(map(int, s))) for k in sys.argv[2:] for s in SEMSimulator(ROOT, volume_id=f"vol_{int(k):02d}").start_offsets(f"vol_{int(k):02d}")]
    with Pool(int(sys.argv[1])) as p, open("results/stops.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("field,start_focus,start_stig_x,start_stig_y,end_focus,end_stig_x,end_stig_y,outcome,images".split(",")); w.writerows(p.imap(one, jobs, chunksize=20))
    print("STOPS DONE", len(jobs))
