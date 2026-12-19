"""Batch evaluation for agent v2 (calibration tool). Same layouts/processes as agent_eval.py plus the new 'freshC' process and layout seeds 400-403.

    python agent_eval_v2.py --offline --process freshC --layouts new      # calibration-only, no API key
    python agent_eval_v2.py --model claude-sonnet-5-5 --process freshC --layouts new
Layout sets: held (seeds 100-103), fresh (300-303), new (400-403, used to debug v2), new2 (500-503, clean).
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np, torch
from agent_loop_v2 import *

SETS = {'held': range(100, 104), 'fresh': range(300, 304), 'new': range(400, 404), 'new2': range(500, 504)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--process', default='freshC', choices=list(PROCESSES)); ap.add_argument('--offline', action='store_true')
    ap.add_argument('--model', default='claude-sonnet-5-5'); ap.add_argument('--weights', default='weights/unet_nominal.pt')
    ap.add_argument('--layouts', default='new', choices=list(SETS)); ap.add_argument('--budget', type=int, default=6)
    ap.add_argument('--run', default='', help='suffix for repeat runs, e.g. r2'); ap.add_argument('--out', default='results/agent_runs_v2'); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    net = UNet(); net.load_state_dict(torch.load(a.weights)); net.eval()
    cases = [(f, s) for f in ('lines', 'dots', 'rings') for s in SETS[a.layouts]]
    tag = f"{'calibonly' if a.offline else a.model}_{a.process}_{a.layouts}{('_' + a.run) if a.run else ''}"; out = Path(a.out) / tag; out.mkdir(parents=True, exist_ok=True)
    agent = CalibOnlyAgent() if a.offline else ClaudeAgentV2(a.model); rows = []
    for fam, seed in cases:
        ep = EpisodeV2(fam, seed, PROCESSES[a.process], net, a.budget); lines = []
        def say(s): lines.append(s)
        t0 = time.time()
        try: diag = agent.run(ep, say)
        except Exception as e: sys.exit(f'API error on {fam}:{seed}: {type(e).__name__}: {e}')
        ious = [e['out']['IoU'] for e in ep.log]
        rows.append(dict(family=fam, seed=seed, open_loop_IoU=ious[0], best_IoU=max(ious), final_IoU=ious[-1], exposures=len(ious),
                         seconds=round(time.time() - t0, 1), trajectory=json.dumps(ious)))
        (out / f'{fam}{seed}.md').write_text('\n'.join(lines + [f'\nIoU per exposure: {ious}', f'Diagnosis: {diag}']), encoding='utf-8')
        save_figure(ep, out / f'{fam}{seed}.png')
        print(f"{fam:6}{seed:>4}  first {ious[0]:.3f} -> final {ious[-1]:.3f} (best {max(ious):.3f})", flush=True)
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    ol, bs, fi = (np.mean([r[k] for r in rows]) for k in ('open_loop_IoU', 'best_IoU', 'final_IoU'))
    print(f'\n{agent.name} | process={a.process} layouts={a.layouts} n={len(rows)}\nmean IoU: first exposure {ol:.3f}  best-of-loop {bs:.3f}  FINAL (last exposure) {fi:.3f}')
    if hasattr(agent, 'usage'): print('tokens', agent.usage)
