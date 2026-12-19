"""Batch closed-loop evaluation: run the agent on the 12 held-out layouts under a hidden shifted process.

    python agent_eval.py --offline --process public                       # rule-based reference, no API key
    python agent_eval.py --model claude-sonnet-5-5 --process public       # Claude (key from anthropic_key.txt or ANTHROPIC_API_KEY)
    python agent_eval.py --model claude-sonnet-5-5 --process hidden

Writes agent_runs/<tag>/summary.csv, one transcript .md per layout and a figure per layout. Everything is virtual.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np, torch
from agent_loop import *

HELD = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
FRESH = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(300, 304)]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--process', default='public', choices=list(PROCESSES)); ap.add_argument('--offline', action='store_true')
    ap.add_argument('--model', default='claude-sonnet-5-5'); ap.add_argument('--weights', default='weights/unet_nominal.pt')
    ap.add_argument('--budget', type=int, default=6); ap.add_argument('--out', default='results/agent_runs')
    ap.add_argument('--only', default=None, help='comma list like dots:101,rings:100 (default: all 12)')
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--fresh-layouts', action='store_true', help='use fresh layout seeds 300-303 instead of 100-103')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    net = UNet(); net.load_state_dict(torch.load(a.weights)); net.eval()
    cases = (FRESH if a.fresh_layouts else HELD) if not a.only else [(x.split(':')[0], int(x.split(':')[1])) for x in a.only.split(',')]
    tag = f"{'offline' if a.offline else a.model}_{a.process}" + ('_freshlayouts' if a.fresh_layouts else ''); out = Path(a.out) / tag; out.mkdir(parents=True, exist_ok=True)
    agent = RuleAgent() if a.offline else ClaudeAgent(a.model)
    rows = []
    for fam, seed in cases:
        ep = Episode(fam, seed, PROCESSES[a.process], net, a.budget); lines = []
        def say(s): lines.append(s)
        t0 = time.time()
        try:
            diag = agent.run(ep, say)
        except Exception as e:
            sys.exit(f'API error on {fam}:{seed}: {type(e).__name__}: {e}\nCheck anthropic_key.txt (or ANTHROPIC_API_KEY) and the --model name.')
        ious = [e['out']['IoU'] for e in ep.log]
        rows.append(dict(family=fam, seed=seed, open_loop_IoU=ious[0], best_IoU=max(ious), final_IoU=ious[-1],
                         exposures=len(ious), exposures_to_best=int(np.argmax(ious)) + 1, seconds=round(time.time() - t0, 1),
                         trajectory=json.dumps(ious)))
        (out / f'{fam}{seed}.md').write_text('\n'.join(lines + [f'\nIoU per exposure: {ious}', f'Diagnosis: {diag}']), encoding='utf-8')
        save_figure(ep, out / f'{fam}{seed}.png')
        print(f"{fam:6}{seed:>4}  open-loop {ious[0]:.3f} -> best {max(ious):.3f} (exposure {int(np.argmax(ious))+1}/{len(ious)})", flush=True)
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    ol, bs, fi = (np.mean([r[k] for r in rows]) for k in ('open_loop_IoU', 'best_IoU', 'final_IoU'))
    print(f'\n{agent.name} | process={a.process} | n={len(rows)}\nmean IoU: open-loop (1st exposure) {ol:.3f}  best-of-loop {bs:.3f}  final {fi:.3f}')
    if hasattr(agent, 'usage'): print('tokens', agent.usage)
