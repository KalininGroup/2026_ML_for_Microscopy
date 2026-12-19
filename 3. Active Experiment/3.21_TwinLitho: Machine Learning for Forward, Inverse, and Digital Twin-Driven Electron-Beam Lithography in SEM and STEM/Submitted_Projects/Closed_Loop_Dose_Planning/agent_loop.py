"""Closed-loop Claude agent for virtual e-beam lithography (TwinLitho challenge 3.21 extension).

The planner only knows a *nominal* process. The "microscope" (a hidden, shifted process) is only reachable
through measurements of the developed pattern. Claude diagnoses the error from those measurements
(drift / gain loss / blur / corner overdose), updates the digital twin's belief about the process, asks for a
re-plan through the differentiable twin, and re-exposes. Every step is logged for the video.

    Put the key in anthropic_key.txt (git-ignored) or set ANTHROPIC_API_KEY.
    python agent_loop.py --layout dots:101 --process public --model claude-sonnet-5-5
    python agent_loop.py --layout dots:101 --process public --offline      # rule-based stand-in, no API key

Everything is virtual. No hardware commands are produced or sent.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.signal import fftconvolve
from scipy.ndimage import binary_dilation
from twin_torch import (NOMINAL, PUBLIC_SHIFT, HIDDEN_SHIFT, FRESH_A, FRESH_B, TorchTwin, TwinLitho, geometry, metrics, to_t, replace)
from train import UNet, plan, CAP
from evaluate import refine

PROCESSES = {'public': PUBLIC_SHIFT, 'hidden': HIDDEN_SHIFT, 'freshA': FRESH_A, 'freshB': FRESH_B}
SYSTEM = """You are the control agent for a *virtual* electron-beam lithography digital twin (80x80 px, 0.5 nm/px).
Goal: make the developed pattern match the target (maximise IoU) using as few virtual exposures as possible.

You cannot see the true process. You only see measurements of the developed pattern after each exposure.
The process model is: exposure = gain * shift(PSF * dose, drift); the pattern develops where exposure >= 1.
PSF = (1-f)*Gauss(core) + f*Gauss(halo), f=0.18, halo=13 nm. The planner's belief starts at the nominal process
(drift dx=2, dy=-1 px, gain 1.0, core 1.10 nm). Conventions: +x is to the right, +y is increasing row; drift is in whole pixels.

How to read the measurements
- shift_px (sx, sy): the developed pattern is displaced from the target by (sx, sy) px. If the plan was made assuming drift b,
  the true drift is about b + s, so set believed drift = believed drift + shift_px.
- area_ratio < 1: pattern too thin or missing (gain lower than believed, or core wider than believed). area_ratio > 1: overexposed.
- extra_px mostly near the target edge (extra_near_edge_fraction high) with saturated_px > 0 = edge/corner overdose from proximity effect or a
  wider core than believed; missed_px high with area_ratio < 1 = underexposure (true gain below believed, or true core wider than believed).
- iou_after_shift_fix tells you how much of the error is pure drift: if it is much higher than IoU, fix the drift first.
You never edit the dose by hand. To change the dose you update the twin's belief and call replan. If the true gain is lower than believed,
set the believed gain lower so the re-plan raises the dose; if the true core is wider, raise the believed core_nm.
Change one or two beliefs per step so you can tell what helped.
If pattern_present is false, nothing developed, so there is no shift to measure. Raise the dose first: lower the believed gain (about x0.85) and widen the
believed core_nm (about x1.1), replan, and measure again. Once something develops, correct the drift from shift_px, then refine gain and core.

Tools: measure_current_exposure (virtually expose the current dose, returns measurements), update_twin_belief (set the twin's drift/gain/core),
replan (re-optimise the dose through the updated twin), finish. Typical loop: measure -> diagnose -> update_twin_belief -> replan -> measure.
Stop when IoU stops improving or after the budget. Keep each reasoning step to 2-4 sentences. Name the error type you diagnose."""

TOOLS = [
    {"name": "measure_current_exposure",
     "description": "Virtually expose the current dose map on the (hidden) process, develop it, and return measurements of the developed pattern vs the target.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "update_twin_belief",
     "description": "Set the digital twin's belief about the process. Drift in whole pixels, gain (dimensionless), core PSF sigma in nm. Omit a field to keep it.",
     "input_schema": {"type": "object", "properties": {
         "dx": {"type": "integer"}, "dy": {"type": "integer"},
         "gain": {"type": "number", "minimum": 0.5, "maximum": 1.5},
         "core_nm": {"type": "number", "minimum": 0.6, "maximum": 2.5}}, "required": []}},
    {"name": "replan",
     "description": "Re-optimise the dose map through the twin using the CURRENT belief (projected Adam on a threshold-aware loss, starting from the current dose). Does not expose.",
     "input_schema": {"type": "object", "properties": {"steps": {"type": "integer", "minimum": 5, "maximum": 60}}, "required": []}},
    {"name": "finish",
     "description": "End the episode with a one-paragraph diagnosis of what was wrong and what fixed it.",
     "input_schema": {"type": "object", "properties": {"diagnosis": {"type": "string"}}, "required": ["diagnosis"]}},
]


class Episode:
    def __init__(self, family, seed, true_proc, net, max_exposures=6):
        self.fam, self.seed = family, seed
        self.target = geometry(family, seed)
        self.t = to_t(self.target)
        self.truth = TwinLitho(true_proc)                      # hidden from the agent
        self.belief = NOMINAL
        self.net = net
        self.max_exposures = max_exposures
        self.dose = plan(net, self.t, TorchTwin(NOMINAL)).detach()          # hybrid plan at the nominal belief
        self.log, self.n_exposures, self.last = [], 0, None

    # ---- tools -----------------------------------------------------------------------------------------
    def measure(self):
        if self.n_exposures >= self.max_exposures:
            return {'error': f'exposure budget of {self.max_exposures} used up; call finish'}
        self.n_exposures += 1
        d = self.dose[0, 0].numpy().astype(float)
        dev = self.truth.forward(d) >= 1
        tgt = self.target.astype(bool)
        m = metrics(dev, tgt, 0.5)
        sx, sy = best_shift(dev, tgt)
        fixed = shift_np(dev, -sx, -sy)
        near = binary_dilation(tgt, iterations=2) & ~binary_dilation(~tgt, iterations=2)  # band around edges
        extra = dev & ~tgt
        out = {'exposure_index': self.n_exposures,
               'IoU': round(float(m['IoU']), 4), 'Dice': round(float(m['Dice']), 4),
               'edge_nm': None if not np.isfinite(m['edge_nm']) else round(float(m['edge_nm']), 3),
               'pattern_present': bool(dev.any()),
               'missed_px': int((tgt & ~dev).sum()), 'extra_px': int(extra.sum()), 'target_px': int(tgt.sum()),
               'area_ratio': round(float(dev.sum() / max(tgt.sum(), 1)), 3),
               'shift_px': {'sx': int(sx), 'sy': int(sy)} if dev.any() else None,
               'iou_after_shift_fix': round(float(metrics(fixed, tgt, 0.5)['IoU']), 4) if dev.any() else None,
               'extra_near_edge_fraction': round(float((extra & near).sum() / max(extra.sum(), 1)), 3),
               'saturated_px': int((d >= CAP - 1e-3).sum()), 'mean_dose': round(float(d.mean()), 3),
               'believed': {'dx': self.belief.dx, 'dy': self.belief.dy, 'gain': round(self.belief.gain, 3),
                            'core_nm': round(self.belief.core, 3)}}
        self.last = dict(out=out, dose=d.copy(), developed=dev.copy())
        self.log.append(self.last)
        return out

    def update_twin_belief(self, dx=None, dy=None, gain=None, core_nm=None):
        kw = {k: v for k, v in dict(dx=dx, dy=dy, gain=gain, core=core_nm).items() if v is not None}
        self.belief = replace(self.belief, **kw)
        return {'believed': {'dx': self.belief.dx, 'dy': self.belief.dy, 'gain': self.belief.gain,
                             'core_nm': self.belief.core}}

    def replan(self, steps=30):
        twin = TorchTwin(self.belief)
        self.dose = refine(self.dose, self.t, twin, int(steps))
        return {'replanned': True, 'steps': int(steps), 'mean_dose': round(float(self.dose.mean()), 3)}


def shift_np(a, dx, dy):
    out = np.zeros_like(a); H, W = a.shape
    ys, xs = slice(max(0, dy), min(H, H + dy)), slice(max(0, dx), min(W, W + dx))
    ys0, xs0 = slice(max(0, -dy), min(H, H - dy)), slice(max(0, -dx), min(W, W - dx))
    out[ys, xs] = a[ys0, xs0]; return out


def best_shift(dev, tgt, radius=6):
    """Integer (sx, sy) in [-radius, radius] maximising overlap of dev with tgt shifted by (sx, sy): dev ~ shift(tgt, sx, sy)."""
    if not dev.any():
        return 0, 0
    c = fftconvolve(dev.astype(float), tgt[::-1, ::-1].astype(float), mode='full')   # cross-correlation
    H, W = tgt.shape
    best, arg = -1, (0, 0)
    for sy in range(-radius, radius + 1):
        for sx in range(-radius, radius + 1):
            v = c[H - 1 + sy, W - 1 + sx]
            if v > best + 1e-9 or (abs(v - best) <= 1e-9 and abs(sx) + abs(sy) < abs(arg[0]) + abs(arg[1])):
                best, arg = v, (sx, sy)
    return arg


# ---- agents ----------------------------------------------------------------------------------------------
class RuleAgent:
    """Offline stand-in for Claude: applies the same diagnosis rules a person would. Used for testing and as a baseline."""
    name = 'rule-based (no LLM)'

    def run(self, ep: Episode, say):
        for i in range(ep.max_exposures):
            m = ep.measure(); say(f"[exposure {m['exposure_index']}] IoU {m['IoU']} shift {m['shift_px']} area_ratio {m['area_ratio']}")
            if i == ep.max_exposures - 1:
                break
            s = m['shift_px'] or {'sx': 0, 'sy': 0}; b = ep.belief; moved = False
            if not m['pattern_present']:
                say('diagnosis: nothing developed -> raise dose: believed gain x0.85, core x1.1')
                ep.update_twin_belief(gain=max(0.5, b.gain * 0.85), core_nm=min(2.5, b.core * 1.1)); moved = True
            elif s['sx'] or s['sy']:
                say(f"diagnosis: drift -> believed drift ({b.dx},{b.dy}) + ({s['sx']},{s['sy']})")
                ep.update_twin_belief(dx=b.dx + s['sx'], dy=b.dy + s['sy']); moved = True
            elif m['pattern_present'] and m['area_ratio'] < 0.9:
                say('diagnosis: underexposure -> believed gain x0.95'); ep.update_twin_belief(gain=b.gain * 0.95); moved = True
            elif m['pattern_present'] and m['area_ratio'] > 1.1:
                say('diagnosis: overexposure -> believed gain x1.05'); ep.update_twin_belief(gain=b.gain * 1.05); moved = True
            if not moved and i > 0 and ep.log[-1]['out']['IoU'] <= ep.log[-2]['out']['IoU'] + 1e-3:
                break
            ep.replan(30)
        return 'rule-based loop finished'


def load_api_key():
    """Key from anthropic_key.txt next to this script (preferred), else the ANTHROPIC_API_KEY environment variable. Never printed."""
    f = Path(__file__).resolve().parent / 'anthropic_key.txt'
    if f.is_file():
        for line in f.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip().strip('"\'')
            if line.upper().startswith('ANTHROPIC_API_KEY='):
                line = line.split('=', 1)[1].strip().strip('"\'')
            if line and not line.startswith('#'):
                return line
    return os.environ.get('ANTHROPIC_API_KEY') or None


class ClaudeAgent:
    def __init__(self, model, max_turns=24, client=None):
        import anthropic
        key = load_api_key()
        if client is None and not key:
            sys.exit('No API key found: put it in anthropic_key.txt next to agent_loop.py, or set ANTHROPIC_API_KEY.')
        self.client = client or anthropic.Anthropic(api_key=key)
        self.model, self.max_turns = model, max_turns
        self.name = f'Claude ({model})'
        self.usage = {'input': 0, 'output': 0}

    def run(self, ep: Episode, say):
        task = (f"Target layout: {ep.fam} (seed {ep.seed}), {int(ep.target.sum())} target pixels. The current dose was planned at the nominal belief. "
                f"You have {ep.max_exposures} virtual exposures. Start by measuring.")
        msgs = [{'role': 'user', 'content': task}]
        diagnosis = ''
        for _ in range(self.max_turns):
            resp = self.client.messages.create(model=self.model, max_tokens=1200, system=SYSTEM, tools=TOOLS, messages=msgs)
            self.usage['input'] += resp.usage.input_tokens; self.usage['output'] += resp.usage.output_tokens
            msgs.append({'role': 'assistant', 'content': resp.content})
            results, done = [], False
            for block in resp.content:
                if block.type == 'text' and block.text.strip():
                    say('CLAUDE: ' + block.text.strip())
                elif block.type == 'tool_use':
                    args = dict(block.input or {})
                    say(f"TOOL {block.name}({json.dumps(args)})")
                    if block.name == 'measure_current_exposure': res = ep.measure()
                    elif block.name == 'update_twin_belief': res = ep.update_twin_belief(**args)
                    elif block.name == 'replan': res = ep.replan(**args)
                    elif block.name == 'finish': res = {'ok': True}; diagnosis = args.get('diagnosis', ''); done = True
                    else: res = {'error': 'unknown tool'}
                    say('  -> ' + json.dumps(res))
                    results.append({'type': 'tool_result', 'tool_use_id': block.id, 'content': json.dumps(res)})
            if resp.stop_reason != 'tool_use' or done:
                break
            msgs.append({'role': 'user', 'content': results})
        return diagnosis


def save_figure(ep: Episode, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(ep.log)
    fig, ax = plt.subplots(n, 4, figsize=(10, 2.6 * n), squeeze=False, constrained_layout=True)
    for i, e in enumerate(ep.log):
        tgt, dev = ep.target.astype(bool), e['developed']
        err = np.zeros(tgt.shape); err[tgt & ~dev] = -1; err[dev & ~tgt] = 1
        for a, im, title, cm in zip(ax[i], [tgt, e['dose'], dev, err],
                                    ['target', 'dose', f"developed (IoU {e['out']['IoU']})", 'error: blue missed / red unintended'],
                                    ['gray', 'viridis', 'gray', 'coolwarm']):
            a.imshow(im, origin='lower', cmap=cm, vmin=-1 if cm == 'coolwarm' else None, vmax=1 if cm == 'coolwarm' else None)
            a.set_title(title, fontsize=8); a.axis('off')
    fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default='dots:101'); ap.add_argument('--process', default='public', choices=list(PROCESSES))
    ap.add_argument('--model', default='claude-sonnet-5-5'); ap.add_argument('--offline', action='store_true')
    ap.add_argument('--weights', default='weights/unet_nominal.pt'); ap.add_argument('--out', default='results/agent_runs')
    ap.add_argument('--budget', type=int, default=6)
    a = ap.parse_args(); torch.set_num_threads(2)
    fam, seed = a.layout.split(':'); net = UNet(); net.load_state_dict(torch.load(a.weights)); net.eval()
    ep = Episode(fam, int(seed), PROCESSES[a.process], net, a.budget)
    agent = RuleAgent() if a.offline else ClaudeAgent(a.model)
    out = Path(a.out); out.mkdir(exist_ok=True); tag = f"{fam}{seed}_{a.process}_{'offline' if a.offline else a.model}"
    lines = []
    def say(s): print(s, flush=True); lines.append(s)
    say(f'# {agent.name} | layout {a.layout} | hidden process: {a.process}')
    try:
        diag = agent.run(ep, say)
    except Exception as e:                              # most common: missing key / wrong model name
        sys.exit(f'\nAPI error: {type(e).__name__}: {e}\nCheck anthropic_key.txt (or ANTHROPIC_API_KEY) and the model name.')
    ious = [e['out']['IoU'] for e in ep.log]
    say(f'\nIoU per exposure: {ious}\nDiagnosis: {diag}')
    if hasattr(agent, 'usage'): say(f"tokens: {agent.usage}")
    (out / f'{tag}.md').write_text('\n'.join(lines), encoding='utf-8')
    (out / f'{tag}.json').write_text(json.dumps([e['out'] for e in ep.log], indent=1), encoding='utf-8')
    save_figure(ep, out / f'{tag}.png'); print(f'saved to {out}/{tag}.*')
