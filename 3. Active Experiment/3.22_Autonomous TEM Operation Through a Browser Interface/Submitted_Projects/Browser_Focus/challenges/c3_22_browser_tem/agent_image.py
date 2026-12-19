"""Focus the browser TEM by its picture: from a random focus to Scherzer focus, without reading the focus value.

The program sees the camera picture on the screen, measures the defocus from the fringes at the edge of the gold particle
(focus_image.py), turns FOCUS, looks again, learns from the pictures what a notch does, and stops when two looks agree.
The focus label and the step counter of the simulator are read only by the test around it, before and after.

    python agent_image.py demo [SEED]        # one recorded run: runs/demo_image.gif
    python agent_image.py lab N SEED         # N random starts, both steps of the lab: runs/lab_seedSEED.json
    python agent_image.py rival N SEED       # N random starts, least contrast and then a blind turn: runs/rival_seedSEED.json
    python agent_image.py trials N SEED      # N random starts, five methods from the same starts: runs/image_seedSEED.json
"""
import json
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image

from agent import OUT, find_knob, load_lab, parse_goal, reach, read_knob, read_step, scramble
from focus_image import FocusEye, picture_contrast
from temsee import NUM, Sim

LAB = "03-au-hrtem"
PIC = 397                                                      # side of the camera picture on the screen, pixels
HEIGHT = 24.0    # nm. The simulator counts focus from the top of the support film; the far side of the particle lies lower,
#                  so the picture is this much more under focus than the label. Measured once against the label, in the sweeps.
TOL = 8.0        # nm; the steps of our mouse wheel are 10 and 15 nm
MAX_LOOKS = 14


# ------------------------------------------------------------------------------------------------ the camera picture
def open_camera(sim):
    """Open the camera window (F8) and drag it to the left, off the FOCUS knob."""
    for _ in range(4):
        h = sim.find_text("CONTROL PC AND CAMERA", box=(0, 40, 1600, 300), exact=False)
        if h:
            break
        sim.key("F8")
        sim.wait(1.0)
    cx, cy = (h[0][0] + h[0][2]) / 2, (h[0][1] + h[0][3]) / 2
    if cx > 480:
        m = sim.page.mouse
        m.move(cx, cy)
        m.down()
        m.move(cx - 240, cy + 50, steps=5)
        m.move(cx - 480, cy + 100, steps=5)
        m.up()
        sim.wait(0.8)
    h = sim.find_text("CONTROL PC AND CAMERA", box=(0, 40, 1000, 300), exact=False)[0]
    return int(round((h[0] + h[2]) / 2)) - 402, int(round((h[1] + h[3]) / 2)) + 65


def picture(sim, box, seconds=3.0):
    """Wait for a fresh exposure (1 s) and cut the camera picture out of the screenshot; nothing else is passed on."""
    x, y = box
    sim.wait(seconds)
    for _ in range(6):
        pic = sim.shot()[y:y + PIC, x:x + PIC + 5]
        if pic[:, -3:].mean() < 60 < pic[:, :PIC].mean():      # the dark gap right of the picture: usual layout
            return pic[:, :PIC]
        sim.wait(1.0)
    raise RuntimeError("camera picture not found")


def read_scale(sim, box):
    """nm per pixel from the scale bar drawn in the picture ('2 nm' over a white line); two readings must agree."""
    last = None
    for k in range(8):
        part = picture(sim, box, 1.0)[int(0.87 * PIC):, :int(0.3 * PIC)]
        length = 0
        for row in part.mean(2) > 250:
            d = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
            length = max([length] + [b - a for a, b in zip(d[::2], d[1::2])])
        words = sorted(sim.ocr(part, scale=(3.0, 4.0, 2.0)[k % 3]))     # number and unit may be read as two words
        m = re.match(r"(%s)nm" % NUM, "".join(w[4] for w in words).replace(" ", ""))
        if m and length > 30:
            now = float(m.group(1)) / length
            if last is not None and abs(now / last - 1) < 0.03:
                return now
            last = now
    raise RuntimeError("scale bar not readable")


# ------------------------------------------------------------------------------------------------ deciding
def focus_by_picture(sim, box, eye, target):
    """Turn FOCUS (mouse already on the knob) until the picture shows the wanted defocus. Uses pictures only."""
    looks, pos = [], 0                                         # (notches turned so far, defocus seen, match)

    def look():
        pic = picture(sim, box)
        d, q = eye.defocus(pic)
        if sim.frames is not None:
            sim.seen = (pic, d) + eye.curve(pic, d)            # for the recorded run
        looks.append((pos, d, q))
        return d, q

    d, q = look()
    sim.say("   picture: defocus %+.0f nm (%s focus), match %.2f" % (d, "under" if d < 0 else "over", q))
    gain = None                                                # nm per notch, learned from the pictures
    while len(looks) < MAX_LOOKS:
        if gain is None:
            n = 4                                              # a trial turn
        else:
            if abs(d - target) <= TOL:
                d2, _ = look()                                 # a second exposure must agree
                sim.say("   second look: defocus %+.0f nm" % d2)
                d = (d + d2) / 2
                if abs(d - target) <= TOL:
                    return dict(seen=d, looks=looks, gain=gain, agreed=True)
            n = int(np.clip(round((target - d) / gain), -40, 40)) or int(np.sign((target - d) * gain))
        sim.wheel(n)
        pos += n
        old = d
        d, q = look()
        good = [(p, e) for p, e, m in looks if m > 0.85]
        if len({p for p, _ in good}) > 1:
            p, e = np.array(good, float).T
            gain = float(np.polyfit(p, e, 1)[0])               # all clear looks so far
            if abs(gain) < 2:
                gain = None
        sim.say("   wheel %+d -> picture: defocus %+.0f nm, match %.2f%s" % (
            n, d, q, "  [further away: the knob turns the other way]" if abs(d - target) > abs(old - target) + TOL else ""))
    return dict(seen=d, looks=looks, gain=gain, agreed=False)


def most_contrast(sim, box):
    """Rival: the plain autofocus. Walk towards more picture contrast, halve the step when it drops."""
    looks, pos, step = [], 0, 4
    best = picture_contrast(picture(sim, box))
    looks.append((0, best))
    fails = 0
    while len(looks) < MAX_LOOKS and abs(step) >= 1:
        sim.wheel(step)
        c = picture_contrast(picture(sim, box))
        looks.append((pos + step, c))
        if c > best:
            pos, best, fails = pos + step, c, 0
        else:
            sim.wheel(-step)
            fails += 1
            step = -step if fails % 2 else -int(step / 2)      # other direction first, then a smaller step
    sim.say("   contrast %.3f after %d looks" % (best, len(looks)))
    return dict(looks=looks)


def least_contrast(sim, box):
    """Rival that needs no computed edges: find the focus with the least contrast, then turn 5 notches (about 60 nm) to
    under focus without looking. Contrast does not show the side, so it is told the direction and the size of a notch."""
    seen, pos, i, step = {}, 0, 0, 16

    def contrast_at(p):
        nonlocal pos
        if p not in seen:
            if p != pos:
                sim.wheel(p - pos)
                pos = p
            seen[p] = picture_contrast(picture(sim, box))
        return seen[p]

    while step >= 2 and len(seen) < 40:
        best = min((i - step, i, i + step), key=contrast_at)
        if best == i:
            step //= 2
        else:
            i = best
    sim.wheel(i - pos)
    sim.wheel(-5)
    sim.say("   least contrast at notch %+d after %d looks, then -5 notches" % (i, len(seen)))
    return dict(minimum_at_notch=i, n_looks=len(seen))


# ------------------------------------------------------------------------------------------------ second step of the lab
def spread_beam(sim, max_turns=12):
    """'Spread for coherence': turn INTENSITY so that the current density on the screen (status line) falls, one notch at
    a time, until the instruction says that the step is done. The wanted angle alpha_s is shown nowhere on the screen."""
    def density():
        for _ in range(5):
            t = "".join(w[4] for w in sorted(sim.ocr(box=(0, 972, 900, 1000), scale=2.0))).replace(" ", "")
            m = re.search(r"screen(\d+\.\d+)", t)
            if m:
                return float(m.group(1))
            sim.wait(0.7)
        return None

    if sim.find_text("CONTROL PC AND CAMERA", box=(0, 40, 1600, 300), exact=False):
        sim.key("F8")                                          # the camera window covers this knob
        sim.wait(0.8)
    hit = sim.find_text("INTENSITY", box=(0, 540, 1600, 900))
    if not hit:
        return dict(why="knob not found")
    sim.move((hit[0][0] + hit[0][2]) / 2 + 20, hit[0][1] - 38)
    i0, turn, trace = density(), 1, []
    sim.say("   second step: screen current %s pA/cm2" % i0)
    for _ in range(max_turns):
        sim.wheel(turn)
        sim.wait(2.0)
        i1 = density()
        step, text = read_step(sim)
        trace.append((turn, i1))
        sim.say("   INTENSITY %+d -> screen current %s pA/cm2; instruction: %s" % (
            turn, i1, "step %d of %d" % step[:2] if step else text[:60]))
        if step is None or step[0] != 2:
            return dict(trace=trace, text=text[:200])
        if i0 is not None and i1 is not None and i1 > i0:
            turn = -turn                                       # brighter: the beam got narrower
        i0 = i1
    return dict(trace=trace, why="not reached")


# ------------------------------------------------------------------------------------------------ the test around it
METHODS = ("picture", "picture, height not corrected", "label", "most contrast", "no action")


def read_label(sim, knob, xy):
    for _ in range(4):
        v = read_knob(sim, knob, xy)
        if v is not None:
            return v
        sim.move(1000, 930)
        sim.move(*xy)
    return None


def run(sim, method, rng):
    load_lab(sim, LAB)
    step, _ = read_step(sim)
    goal = parse_goal(step[2])
    sim.say("instruction read: %s" % step[2])
    xy = find_knob(sim, goal["knob"])
    box = open_camera(sim)
    eye = FocusEye(read_scale(sim, box))
    sim.move(*xy)
    scramble(sim, xy, rng)
    start = read_label(sim, goal["knob"], xy)                  # for the record only; the method does not get it
    if sim.frames is not None:
        sim.frames = []
    t0 = time.time()
    if method.startswith("picture"):
        target = goal["target"] - (HEIGHT if method == "picture" else 0)
        sim.say("wanted in the picture: defocus %+.0f nm" % target)
        res = focus_by_picture(sim, box, eye, target)
    elif method == "label":
        r = reach(sim, goal["knob"], xy, goal["target"], goal["tol"])
        res = dict(trace=r.get("trace"), why=r.get("why"))
    elif method == "most contrast":
        res = most_contrast(sim, box)
    elif method == "least contrast":
        res = least_contrast(sim, box)
    else:
        sim.wait(25)
        res = {}
    secs = time.time() - t0
    sim.wait(3.5)
    after = None
    for _ in range(4):                                         # the simulator's own verdict
        after, _ = read_step(sim)
        if after:
            break
        sim.wait(1.0)
    final = read_label(sim, goal["knob"], xy)
    pic = picture(sim, box)
    d, q = eye.defocus(pic)
    passed = bool(after and after[0] > step[0])
    sim.say("check: label %s nm, simulator %s" % (final, "PASSED" if passed else "not passed"))
    res.update(method=method, passed=passed, start_label=start, label=final, seen_after=d, match_after=q, seconds=round(secs, 1),
               nm_per_px=eye.px)
    return res, pic


class Recorder(Sim):
    """Keeps a page per message: the screen, and beside it what the program measured in the last picture."""

    def say(self, msg):
        self.log.append(msg)
        print(msg, flush=True)
        if self.frames is None:
            return
        shot = cv2.resize(self.shot(), (960, 600), interpolation=cv2.INTER_AREA)
        page = np.full((640, 1330, 3), 255, np.uint8)
        page[:600, :960] = shot

        def write(text, x, y, size=0.5, color=(0, 0, 0), thick=1):
            cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)

        if getattr(self, "seen", None) is not None:
            pic, d, r, p, fit = self.seen
            page[10:310, 995:1295] = cv2.resize(pic, (300, 300), interpolation=cv2.INTER_AREA)
            write("last focus picture", 995, 328, 0.45)
            lo, hi = min(p.min(), fit.min()), max(p.max(), fit.max())
            m = (r > -3) & (r < 2)

            def line(v, color, w):
                q = np.stack([995 + (r[m] + 3) / 5 * 300, 530 - (v[m] - lo) / (hi - lo) * 180], 1)
                cv2.polylines(page, [np.int32(q * 8)], False, color, w, cv2.LINE_AA, 3)
            line(p, (120, 120, 120), 3)
            line(fit, (40, 40, 220), 1)
            write("brightness across the edge (5 nm wide):", 975, 552, 0.45)
            write("grey = picture, red = computed", 975, 570, 0.45)
            write("defocus in the picture: %+.0f nm" % d, 975, 594, 0.55, (40, 40, 220), 2)
        write(msg.strip(), 8, 626, 0.55, (0, 0, 0), 1)
        self.frames.append((page, ""))


def save_gif(frames, path):
    pages = [Image.fromarray(f[:, :, ::-1]).quantize(128) for f, _ in frames]
    pages[0].save(path, save_all=True, append_images=pages[1:], duration=[3000] * (len(pages) - 1) + [6000], loop=0)


def main():
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if mode == "demo":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        sim = Recorder()
        try:
            sim.frames = []
            r, _ = run(sim, "picture", np.random.default_rng(seed))
            if r["passed"]:
                r["second_step"] = spread_beam(sim)
            save_gif(sim.frames, OUT / "demo_image.gif")
            (OUT / "demo_image.json").write_text(json.dumps(dict(result=r, log=sim.log), indent=1))
        finally:
            sim.close()
        return
    n, seed = int(sys.argv[2]), int(sys.argv[3])
    if mode in ("lab", "rival"):
        rows = []
        for k in range(n):
            sim = Sim()
            try:
                sim.say("== start %d" % k)
                r, _ = run(sim, "picture" if mode == "lab" else "least contrast", np.random.default_rng(seed * 1000 + k))
                if r["passed"] and mode == "lab":
                    r["second_step"] = spread_beam(sim)
                r["lab_complete"] = "complete" in r.get("second_step", {}).get("text", "").lower()
            except Exception as e:
                r = dict(lab_complete=False, error=repr(e)[:200])
            finally:
                sim.close()
            if mode == "lab":
                sim.say("lab complete: %s" % r["lab_complete"])
            rows.append(dict(r, start_no=k))
            (OUT / ("%s_seed%d.json" % (mode, seed))).write_text(json.dumps(rows, indent=1))
        return
    path = OUT / ("image_seed%d.json" % seed)
    rows = []
    for k in range(n):
        sim = Sim()                                            # a fresh page per start, closed after it
        try:
            for method in METHODS:
                sim.say("== start %d, %s" % (k, method))
                try:
                    r, pic = run(sim, method, np.random.default_rng(seed * 1000 + k))
                    cv2.imwrite(str(OUT / ("final_%d_%d_%s.png" % (seed, k, method.split(",")[0].replace(" ", "_") + (
                        "_raw" if "," in method else "")))), pic)
                except Exception as e:                         # a run that breaks is a failed run, and is kept
                    r = dict(method=method, passed=False, error=repr(e)[:200])
                    sim.say("   broke: " + r["error"])
                r["start_no"] = k
                rows.append(r)
                path.write_text(json.dumps(rows, indent=1))
        finally:
            sim.close()


if __name__ == "__main__":
    main()
