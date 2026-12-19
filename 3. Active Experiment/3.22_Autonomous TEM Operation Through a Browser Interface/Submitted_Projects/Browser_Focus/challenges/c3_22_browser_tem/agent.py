"""An agent that carries out a lab step of the browser TEM simulator by what it sees.

It reads the instruction of the lab on the screen, finds the knob by its printed label, turns it with the mouse wheel,
reads the value on the screen after every action, and asks the simulator's own lab text whether the step was passed.

    python agent.py demo [SEED]          # one run of lab 03-au-hrtem, step 1, recorded as runs/demo.gif
    python agent.py trials N SEED [PX]   # N random starts: closed loop, open loop (baseline), no action (control)
                                         # PX: size of one wheel event in pixels (default 100)
"""
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from temsee import NUM, Sim, norm

cv2.setNumThreads(2)
OUT = Path(__file__).parent / "runs"
KNOB_OF = {"focus": "FOCUS", "defocus": "FOCUS"}             # word in the instruction -> label printed on the desk


# ------------------------------------------------------------------------------------------------ reading
def read_step(sim, img=None):
    """The lab instruction shown on the screen: (step number, number of steps, title, all text) or None."""
    lines = [l[4] for l in sim.ocr(img, box=(0, 84, 720, 150), scale=1.5)]
    text = " ".join(lines)
    m = re.search(r"Step\s*(\d+)\s*of\s*(\d+)\s*:?\s*(.*)", text)
    if not m:
        return None, text
    title = m.group(3)
    if ")" in title:                                           # the title line ends with its goal in brackets
        title = title[:title.index(")") + 1]
    return (int(m.group(1)), int(m.group(2)), title), text


def parse_goal(title):
    """'Scherzer focus (-60 +/- 20 nm)' -> knob label, target, tolerance, unit."""
    m = re.search(r"\(\s*(%s)\s*(?:\+/-|\+-|±)\s*(%s)\s*([a-zA-Zµμ]+)\s*\)" % (NUM, NUM), title.replace("−", "-"))
    if not m:
        return None
    knob = next((lab for word, lab in KNOB_OF.items() if word in title.lower()), None)
    if knob is None:
        return None
    return dict(knob=knob, target=float(m.group(1)), tol=float(m.group(2)), unit=m.group(3))


def read_knob(sim, label, xy, tries=3):
    """Value shown next to the knob under the mouse (tooltip 'FOCUS -25.0 nm'); if it is read twice, both must agree."""
    x, y = xy
    for _ in range(tries):
        vals = []
        for x0, y0, x1, y1, text in sim.ocr(box=(x - 120, y - 140, x + 420, y + 110), scale=2.0):
            t = text.replace("−", "-").replace(" ", "")
            m = re.match(r"%s(%s)(nm|um|µm|μm)" % (re.escape(norm(label)), NUM), t, flags=re.I)
            if m:
                vals.append(float(m.group(1)))
        if vals and (len(vals) == 1 or max(vals) - min(vals) < 1e-6):
            return vals[0]
        sim.wait(0.4)
    return None


# ------------------------------------------------------------------------------------------------ finding
def ensure_help(sim):
    """The simulator's own help lines (and the lab instruction) are toggled with F1, or may open by themselves: look
    twice before pressing, and look again after."""
    for _ in range(3):
        for _ in range(2):
            if sim.find_text("WHEEL", box=(0, 0, 400, 60)):
                return True
            sim.wait(1.0)
        sim.key("F1")
    return bool(sim.find_text("WHEEL", box=(0, 0, 400, 60)))


def lab_list(sim, name, shown):
    """Open or close the list of labs (F9 toggles it) and check it on the screen: a key press can be lost."""
    for _ in range(5):
        hits = sim.find_text(name, box=(1250, 60, 1600, 520), exact=False)
        if bool(hits) == shown:
            return hits
        sim.key("F9")
        sim.wait(1.0)
    return sim.find_text(name, box=(1250, 60, 1600, 520), exact=False)


def load_lab(sim, name):
    ensure_help(sim)
    hits = lab_list(sim, name, True)
    if not hits:
        raise RuntimeError("lab %s not found on the screen" % name)
    x0, y0, x1, y1, text = hits[0]
    t = text.replace(" ", "")
    i = t.find(name)                                           # two lab names can be read as one line
    fx = (i + len(name) / 2) / max(len(t), 1) if i >= 0 else 0.5
    sim.click(x0 + fx * (x1 - x0), (y0 + y1) / 2)
    sim.wait(2.0)
    lab_list(sim, name, False)
    sim.move(800, 960)
    ensure_help(sim)


def find_knob(sim, label):
    """Find the knob above its printed label; accept it only if hovering shows a tooltip with that label."""
    img = sim.shot()
    for x0, y0, x1, y1, _ in sim.find_text(label, img, box=(0, 540, 1600, 900)):
        for dy in (40, 55, 25):
            xy = ((x0 + x1) / 2, y0 - dy)
            sim.move(*xy)
            if read_knob(sim, label, xy, tries=2) is not None:
                return xy
    return None


# ------------------------------------------------------------------------------------------------ acting
def reach(sim, label, xy, target, tol, closed=True, max_moves=14):
    """Turn the knob until the value on the screen is within tol of target.

    closed=True: after every turn the value is read again; the effect of one notch is re-estimated from what was
    seen, and a turn that went the wrong way or overshot is corrected. closed=False (baseline): one probe notch to
    learn the direction and size, then a single turn computed from it, with no further look.
    """
    sim.move(*xy)
    v = read_knob(sim, label, xy)
    if v is None:
        return dict(ok=False, why="value not readable", trace=[])
    trace = [dict(n=0, mod=None, value=v)]
    gain = {None: None, "Shift": None}                         # value change per notch, learned
    aim = tol * 0.25
    if not closed:
        sim.wheel(1)                                           # probe: direction and size of one notch
        v1 = read_knob(sim, label, xy)
        trace.append(dict(n=1, mod=None, value=v1, note="probe"))
        n = int(round((target - v1) / (v1 - v))) if v1 not in (None, v) else 0
        if n:
            sim.wheel(n)                                       # the whole remaining distance, not checked
        v = read_knob(sim, label, xy)
        trace.append(dict(n=n, mod=None, value=v, note="open loop"))
        sim.say("   probe -> %s, then wheel %+d without looking -> %s %s" % (v1, n, label, v))
        return dict(ok=v is not None and abs(target - v) <= tol, value=v, trace=trace)
    for _ in range(max_moves):
        err = target - v
        if abs(err) <= aim:
            break
        mod = "Shift" if (gain[None] is not None and abs(err) > 12 * abs(gain[None])) else None
        if gain[mod] is None:
            n = 1                                              # probe: one notch, direction unknown
        else:
            n = int(np.clip(round(err / gain[mod]), -12, 12))
            if n == 0:
                if mod is None:
                    break
                mod, n = None, int(np.clip(round(err / gain[None]), -12, 12)) or int(np.sign(err * gain[None]))
        sim.wheel(n, mod)
        v2 = read_knob(sim, label, xy)
        if v2 is None:
            return dict(ok=False, why="value not readable", trace=trace)
        note = ""
        if v2 != v:
            g = (v2 - v) / n
            if gain[mod] is not None and g * gain[mod] < 0:
                note = "direction changed"
            gain[mod] = g
        if abs(target - v2) > abs(target - v) + 1e-9:
            note = (note + "; " if note else "") + ("moved away from the goal: reversing" if gain[mod] else "no effect")
        trace.append(dict(n=n, mod=mod, value=v2, note=note))
        sim.say("   wheel %+d%s -> %s %g%s" % (n, " (Shift)" if mod else "", label, v2, "   [" + note + "]" if note else ""))
        v = v2
    return dict(ok=v is not None and abs(target - v) <= tol, value=v, trace=trace)


def scramble(sim, xy, rng):
    """A random start that the agent is not told: a few coarse and fine notches in a random direction."""
    sim.move(*xy)
    sim.wheel(int(rng.choice([-1, 1]) * rng.integers(1, 5)), "Shift")
    sim.wheel(int(rng.integers(-6, 7)))


# ------------------------------------------------------------------------------------------------ one lab step
def run_step(sim, closed=True, rng=None):
    step, text = read_step(sim)
    if step is None:
        return dict(ok=False, why="no lab instruction on the screen: " + text[:80])
    goal = parse_goal(step[2])
    sim.say("instruction read: step %d of %d: %s" % step)
    if goal is None:
        return dict(ok=False, why="instruction not understood: " + step[2])
    sim.say("goal understood: %(knob)s = %(target)g +/- %(tol)g %(unit)s" % goal)
    xy = find_knob(sim, goal["knob"])
    if xy is None:
        return dict(ok=False, why="knob %s not found" % goal["knob"])
    sim.say("knob %s found at (%d, %d): its tooltip answers to the mouse" % (goal["knob"], xy[0], xy[1]))
    if rng is not None:
        scramble(sim, xy, rng)
    start = read_knob(sim, goal["knob"], xy)
    sim.say("start value %s" % start)
    t0, a0 = time.time(), sim.n_actions
    if closed is None:                                         # control: touch nothing, wait as long as a run takes
        sim.wait(25)
        v = read_knob(sim, goal["knob"], xy)
        res = dict(ok=v is not None and abs(goal["target"] - v) <= goal["tol"], value=v, trace=[0])
    else:
        res = reach(sim, goal["knob"], xy, goal["target"], goal["tol"], closed)
    sim.wait(3.5)                                              # the lab wants the value held
    img = sim.shot()
    after, _ = read_step(sim, img)
    for _ in range(3):                                         # an unreadable text is no verdict: look again
        if after is None:
            sim.wait(1.0)
            img = sim.shot()
            after, _ = read_step(sim, img)
    passed = after is not None and after[0] > step[0]          # the simulator moved on: its own verdict
    sim.say("simulator's lab text after the step: %s -> %s" % (after, "PASSED" if passed else "not passed"))
    return dict(ok=bool(passed), by_readout=res.get("ok"), start=start, final=res.get("value"), goal=goal,
                moves=len(res.get("trace", [])) - 1, actions=sim.n_actions - a0, seconds=round(time.time() - t0, 1),
                trace=res.get("trace"), next_step=after[2] if after else None, why=res.get("why"))


def save_gif(frames, path, width=900):
    """The recorded run as an animation: one screenshot per message, with the message written below."""
    out = []
    for img, msg in frames:
        im = Image.fromarray(img[:, :, ::-1])
        im = im.resize((width, round(width * im.height / im.width)), Image.LANCZOS)
        page = Image.new("RGB", (width, im.height + 26), "black")
        page.paste(im, (0, 0))
        ImageDraw.Draw(page).text((8, im.height + 7), msg.strip().encode("ascii", "replace").decode(), fill="white")
        out.append(page.quantize(96))
    out[0].save(path, save_all=True, append_images=out[1:], duration=[2500] * (len(out) - 1) + [5000], loop=0)


def main():
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    px = int(sys.argv[4]) if mode == "trials" and len(sys.argv) > 4 else 100
    sim = Sim(notch_px=px)
    try:
        if mode == "demo":
            load_lab(sim, "03-au-hrtem")
            sim.frames = []
            r = run_step(sim, closed=True, rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1))
            save_gif(sim.frames, OUT / "demo.gif")
            (OUT / "demo.json").write_text(json.dumps(dict(result=r, log=sim.log), indent=1))
        else:
            n, seed = int(sys.argv[2]), int(sys.argv[3])
            rows = []
            for k in range(n):
                for closed in (True, False, None):
                    sim.say("== trial %d, %s" % (k, {True: "closed loop", False: "open loop", None: "no action"}[closed]))
                    load_lab(sim, "03-au-hrtem")
                    r = run_step(sim, closed, np.random.default_rng(seed * 1000 + k))   # same start commands for all
                    if r.get("why"):
                        sim.say("   stopped: " + r["why"])
                    r.update(trial=k, closed=closed)
                    rows.append(r)
                    (OUT / ("trials_seed%d%s.json" % (seed, "" if px == 100 else "_px%d" % px))).write_text(json.dumps(rows, indent=1))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
