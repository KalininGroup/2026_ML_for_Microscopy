"""Closed-loop agent v2: adds a twin-calibration tool.

v1 (agent_loop.py) made Claude guess the hidden gain and blur from a few summary numbers. v2 adds `calibrate_twin`, which fits the twin's
drift, gain and core blur to the developed patterns already measured (calib.py), then Claude replans. Nothing else about the protocol changes:
same budget of 6 exposures, same nominal-trained U-Net, the score is still the IoU of the LAST exposure.

    python agent_loop_v2.py --layout rings:300 --process freshC --model claude-sonnet-5-5
    python agent_loop_v2.py --layout rings:300 --process freshC --offline        # calibration-only baseline, no API key
Everything is virtual. No hardware commands are produced or sent.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from agent_loop import *                      # Episode, ClaudeAgent, save_figure, load_api_key, PROCESSES ...
from calib import fit_belief
from twin_torch import soft_pattern, to_t
import torch.nn.functional as F


def refine_sharp(dose0, target, twin, steps, lr=0.1, k0=20.0, k1=60.0, w_mse=0.1, w_bce=0.5, w_dose=0.004):
    """Same projected-Adam dose optimiser as evaluate.refine, but the development sigmoid is sharpened k0 -> k1 over the steps (continuation), so the
    optimiser ends close to the true hard-threshold pattern instead of a soft one. Used only by the v2 closed loop; the official baselines are unchanged."""
    dose = dose0.clone().requires_grad_(); opt = torch.optim.Adam([dose], lr=lr)
    for i in range(steps):
        k = k0 + (k1 - k0) * i / max(steps - 1, 1)
        e = twin.forward(dose); p = soft_pattern(e, k)
        inter = (p * target).sum((1, 2, 3)); union = (p + target - p * target).sum((1, 2, 3))
        bce = F.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), target, reduction='none').mean((1, 2, 3))
        loss = (1 - (inter + 1e-3) / (union + 1e-3) + w_bce * bce + w_mse * ((e - 1.4 * target) ** 2).mean((1, 2, 3)) + w_dose * dose.mean((1, 2, 3))).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dose.clamp_(0, CAP)
    return dose.detach()

FRESH_C = replace(NOMINAL, dx=-3, dy=-2, gain=0.85, core=1.40)     # declared before it was ever run (new, never used for any design choice)
FRESH_D = replace(NOMINAL, dx=3, dy=2, gain=0.78, core=1.55)      # declared before it was ever run; clean test for v2 (freshC was used to debug v2)
PROCESSES['freshC'] = FRESH_C; PROCESSES['freshD'] = FRESH_D

SYSTEM_V2 = """You are the control agent for a *virtual* electron-beam lithography digital twin (80x80 px, 0.5 nm/px).
Goal: make the developed pattern match the target (maximise IoU) within the exposure budget. The score is the IoU of your LAST exposure, so use
exposures to improve the twin, and do not spend the final one on a speculative change.

You cannot see the true process, only the developed pattern after each exposure. Process model: exposure = gain * shift(PSF * dose, drift);
the pattern develops where exposure >= 1. The planner's belief starts at nominal (drift dx=2, dy=-1 px, gain 1.0, core 1.10 nm).

Workflow (use it every round):
1. measure_current_exposure -> read IoU, shift_px, area_ratio.
2. calibrate_twin -> fits drift, gain and core blur to ALL developed patterns measured so far and sets the twin's belief to the fit. It is accurate once
   something has developed. Prefer it over guessing numbers by hand. It returns the fitted belief and how many pixels of the observed patterns it still misses.
3. replan (use 60 steps; 80 if the belief changed a lot) -> then measure again.
If NO exposure so far has developed anything, calibration has nothing to fit: lower the believed gain (about x0.8) and widen core_nm (about x1.15) with
update_twin_belief, replan, measure. As soon as any exposure has developed something, use calibrate_twin every round, even if the latest exposure came out empty (it uses all exposures).
You may still use update_twin_belief to override a value if the fit looks implausible (e.g. mismatch stays high). Keep each reasoning step to 2-3 sentences.
Name the error you see (drift, underexposure, blur mismatch). Call finish after your last measurement."""

TOOLS_V2 = [TOOLS[0],
    {"name": "calibrate_twin",
     "description": "Fit the twin's drift (dx, dy), gain and core blur to ALL developed patterns measured so far, set the belief to the fit, and return it. "
                    "Needs at least one exposure in which something developed.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    TOOLS[1],
    {"name": "replan",
     "description": "Re-optimise the dose map through the twin using the CURRENT belief (projected Adam from the current dose). Does not expose. Use 60 steps.",
     "input_schema": {"type": "object", "properties": {"steps": {"type": "integer", "minimum": 5, "maximum": 100}}, "required": []}},
    TOOLS[3]]


class EpisodeV2(Episode):
    def calibrate_twin(self):
        pairs = [(e['dose'], e['developed']) for e in self.log]          # empty exposures are informative too (they bound gain and blur)
        if not any(e['developed'].any() for e in self.log):
            return {'error': 'nothing has developed in any exposure yet, so there is nothing to fit. Lower believed gain / widen core and re-measure.'}
        b, mis = fit_belief([p[0] for p in pairs], [p[1] for p in pairs], NOMINAL, prior=NOMINAL, prior_weight=0.01)
        self.belief = b
        return {'fitted_from_exposures': len(pairs), 'believed': {'dx': b.dx, 'dy': b.dy, 'gain': round(b.gain, 3), 'core_nm': round(b.core, 3)},
                'unexplained_pixels_in_observed_patterns': int(round(mis)), 'next': 'replan, then measure'}

    def replan(self, steps=40):
        steps = min(int(steps), 100)
        self.dose = refine_sharp(self.dose, self.t, TorchTwin(self.belief), steps)
        return {'replanned': True, 'steps': steps, 'mean_dose': round(float(self.dose.mean()), 3)}


class CalibOnlyAgent:
    """No LLM: measure -> calibrate -> replan. Reference for what the calibration tool alone achieves."""
    name = 'calibration-only (no LLM)'
    def run(self, ep, say):
        for i in range(ep.max_exposures):
            m = ep.measure(); say(f"[exposure {m['exposure_index']}] IoU {m['IoU']} shift {m['shift_px']} area_ratio {m['area_ratio']}")
            if i == ep.max_exposures - 1: break
            if not any(e['developed'].any() for e in ep.log):
                b = ep.belief; say('nothing developed -> believed gain x0.8, core x1.15')
                ep.update_twin_belief(gain=max(0.5, b.gain * 0.8), core_nm=min(2.5, b.core * 1.15))
            else:
                say('calibrate: ' + json.dumps(ep.calibrate_twin()))
            ep.replan(40)
        return 'calibration-only loop finished'


class ClaudeAgentV2(ClaudeAgent):
    def run(self, ep, say):
        task = (f"Target layout: {ep.fam} (seed {ep.seed}), {int(ep.target.sum())} target pixels. The current dose was planned at the nominal belief. "
                f"You have {ep.max_exposures} virtual exposures; the score is the IoU of the last one. Start by measuring.")
        msgs = [{'role': 'user', 'content': task}]; diagnosis = ''
        for _ in range(self.max_turns):
            resp = self.client.messages.create(model=self.model, max_tokens=1200, system=SYSTEM_V2, tools=TOOLS_V2, messages=msgs)
            self.usage['input'] += resp.usage.input_tokens; self.usage['output'] += resp.usage.output_tokens
            msgs.append({'role': 'assistant', 'content': resp.content}); results, done = [], False
            for block in resp.content:
                if block.type == 'text' and block.text.strip():
                    say('CLAUDE: ' + block.text.strip())
                elif block.type == 'tool_use':
                    args = dict(block.input or {}); say(f"TOOL {block.name}({json.dumps(args)})")
                    if block.name == 'measure_current_exposure': res = ep.measure()
                    elif block.name == 'calibrate_twin': res = ep.calibrate_twin()
                    elif block.name == 'update_twin_belief': res = ep.update_twin_belief(**args)
                    elif block.name == 'replan': res = ep.replan(**args)
                    elif block.name == 'finish': res = {'ok': True}; diagnosis = args.get('diagnosis', ''); done = True
                    else: res = {'error': 'unknown tool'}
                    say('  -> ' + json.dumps(res))
                    results.append({'type': 'tool_result', 'tool_use_id': block.id, 'content': json.dumps(res)})
            if resp.stop_reason != 'tool_use' or done: break
            msgs.append({'role': 'user', 'content': results})
        return diagnosis


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default='rings:300'); ap.add_argument('--process', default='freshC', choices=list(PROCESSES))
    ap.add_argument('--model', default='claude-sonnet-5-5'); ap.add_argument('--offline', action='store_true')
    ap.add_argument('--weights', default='weights/unet_nominal.pt'); ap.add_argument('--out', default='results/agent_runs_v2'); ap.add_argument('--budget', type=int, default=6)
    a = ap.parse_args(); torch.set_num_threads(2)
    fam, seed = a.layout.split(':'); net = UNet(); net.load_state_dict(torch.load(a.weights)); net.eval()
    ep = EpisodeV2(fam, int(seed), PROCESSES[a.process], net, a.budget)
    agent = CalibOnlyAgent() if a.offline else ClaudeAgentV2(a.model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tag = f"{fam}{seed}_{a.process}_{'offline' if a.offline else a.model}"
    lines = []
    def say(s): print(s, flush=True); lines.append(s)
    say(f'# {agent.name} | layout {a.layout} | hidden process: {a.process}')
    try: diag = agent.run(ep, say)
    except Exception as e: sys.exit(f'\nAPI error: {type(e).__name__}: {e}')
    ious = [e['out']['IoU'] for e in ep.log]; say(f'\nIoU per exposure: {ious}\nDiagnosis: {diag}')
    if hasattr(agent, 'usage'): say(f"tokens: {agent.usage}")
    (out / f'{tag}.md').write_text('\n'.join(lines), encoding='utf-8'); save_figure(ep, out / f'{tag}.png'); print(f'saved to {out}/{tag}.*')
