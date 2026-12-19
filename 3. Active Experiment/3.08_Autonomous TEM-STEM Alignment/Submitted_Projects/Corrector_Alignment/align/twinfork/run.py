# Head-to-head on our TEM-view fork (source size honoured, 4D scan available), official challenge seeds,
# scored by the twin's own score(). Both arms see shot noise (5 counts/px Ronchigrams, 320 counts per 8x8 bin
# in scans): the stock twin has none (audit finding 4).
#   ring : our leaderboard corrector (align/submission.py), its submitted image cap
#   scan : probe-shift coarse stage (4 rounds at 60 nm, frames from 2x2 scans 1.5 A apart: the twin's 99 A
#          probe box rules out the 150 nm rounds of exp36), then 3 parallax rounds (64x64 scan, 0.39 A step,
#          10 nm deliberate defocus), as exp42
# The episode code never reads hidden values: knobs, acquisitions and scans only; score() runs after it.
# usage: python align/twinfork/run.py SEEDS SRCS ARMS     e.g. 1-6 1,2 ring,scan
import sys, time
sys.path.insert(0, "align")
import numpy as np, twinfork as F, measure as M, submission as SUB
import exp38_parallax_sim as P
from exp33_probe_shift import fit_shift

import os
# NOISE: seed of the shot-noise stream (one stream for the whole run, so a seed's noise depends on what ran
# before it; a different NOISE is an independent draw)
rng = np.random.default_rng(int(os.environ.get("NOISE", 0)))
# fine stage: scan points per side, step (twin px), rounds, search radius. Default is the 13 min/episode run;
# FINE=32,4,2,12 keeps the field of view and halves the shifts in scan px.
import os
NS, ST, ROUNDS, P.RAD = map(int, os.environ.get("FINE", "64,2,3,24").split(","))


# RDOSE: counts/px per Ronchigram for the ring arm. 5 matches the real Weizmann frames; commercial tuning
# likely uses more, so the ring arm's failure is tested against dose too.
RDOSE = float(os.environ.get("RDOSE", 5))
# KV: beam energy for the episodes (the challenge default is 200). FLIP=coarse or fine inverts that calibrated sign,
# to see what a mis-calibrated instrument does.
KV = float(os.environ.get("KV", 200)); FLIP = os.environ.get("FLIP", "")
# PDS: polish defoci (nm, each +-); the submitted polish uses all five
PDS = tuple(int(x) for x in os.environ.get("PDS", "40,60,80,100,120").split(","))


class Noisy:
    """The microscope with Poisson noise on every Ronchigram (RDOSE counts/px), for the ring arm."""
    def __init__(self, m): self.m = m
    def __getattr__(self, k): return getattr(self.m, k)
    def acquire(self):
        a = self.m.acquire(); img = rng.poisson(RDOSE * np.clip(a.image, 0, None)) / RDOSE
        return type("A", (), {"image": img})()


# DRIFT: specimen drift in A per fine-stage scan, random direction (exp41 used 5). CAL=1: on the last fine round
# a second scan at a known +10 nm calibrates the scan map, as exp41 (the corrector is the ruler)
# MID=ns,step,rounds: scan rounds at a coarser step between the probe-shift coarse stage and the fine stage, as
# exp39b's scan coarse stage (which reached 11/12 at 5 A in simulation where probe shifts handed over too far out)
MID = tuple(map(int, os.environ["MID"].split(","))) if os.environ.get("MID") else None
DRIFT, CAL = float(os.environ.get("DRIFT", 0)), os.environ.get("CAL") == "1"
# DOSE: mean counts per 8 x 8 binned detector pixel per scan frame. 320 = 5 counts/px, the Ronchigram's dose per
# image. A 24 x 24, 2-round fine stage is 1,152 frames against the Ronchigram entry's 28 images, so ~8 gives the
# same total dose. A comma list gives one dose per fine round (the last value repeats), to put the dose where the
# shifts are smallest.
DOSES = [float(x) for x in os.environ.get("DOSE", "320").split(",")]
DOSE = DOSES[0]


def scan(m, ns, step, bin, dose=None, drift=(0, 0)):
    d4, stepA = F.scan4d(m, ns=ns, step=step, bin=bin, drift=drift)
    if dose:
        d4 = rng.poisson(d4 / d4.mean() * dose).astype(np.float32)
    return d4, stepA


def scan_tuner(m, sign_c, sign_f):
    knob = np.zeros(10)
    for _ in range(4):
        SUB.set_knob(m, knob, 60)
        d4, stepA = scan(m, 2, 8, 1)
        f = [rng.poisson(5 * np.clip(d4[i, j], 0, None)) / 5 for i, j in ((0, 0), (0, 1), (1, 0))]
        pairs = []
        for b, s in ((f[1], (sign_c * stepA, 0.0)), (f[2], (0.0, sign_c * stepA))):
            t1, t2, w = M.match(f[0], b, half=24, up=50)
            pairs.append((t1, t2, w, s))
        c = fit_shift(pairs); c[0] -= 600
        knob = knob - c
    if MID:
        for _ in range(MID[2]):
            SUB.set_knob(m, knob, 10)
            d4, P.STEP = scan(m, MID[0], MID[1], 8, dose=DOSE)
            s, th, q = P.raw(d4, sign_f)
            c = P.fit_c(s, th, q); c[0] -= 100
            knob = knob - c
    for r in range(ROUNDS):
        dr = rng.normal(size=2); dr = dr / np.linalg.norm(dr) * DRIFT / 0.193  # grid px over the scan
        SUB.set_knob(m, knob, 10)
        d4, P.STEP = scan(m, NS, ST, 8, dose=DOSES[min(r, len(DOSES) - 1)], drift=dr)
        s, th, q = P.raw(d4, sign_f)
        if CAL and r == ROUNDS - 1:
            SUB.set_knob(m, knob, 20)
            d4b, _ = scan(m, NS, ST, 8, dose=DOSES[min(r, len(DOSES) - 1)], drift=dr)
            s2, _, q2 = P.raw(d4b, sign_f)
            dL = P.fit_c(s2, th, q2, True) - P.fit_c(s, th, q, True)
            s = s @ np.linalg.inv(dL / 100).T
        c = P.fit_c(s, th, q); c[0] -= 100
        knob = knob - c
    SUB.set_knob(m, knob)
    return knob


def polished_entry(tem):
    """The entry (SUB.corrector's steps, 28 images) then joint_polish on 10 more: submission_polish.py's corrector."""
    from joint_polish import joint_polish
    def image_at(k, dc=0):
        SUB.set_knob(tem, k, dc)
        return np.asarray(tem.acquire().image, dtype=float)
    knob = np.zeros(10)
    for _ in range(4):
        t1, t2, w = SUB.match(image_at(knob, SUB.D), image_at(knob, SUB.D + SUB.DNM), half=24, up=50)
        c, _ = SUB.fit_robust(t1, t2, SUB.DNM * 10, w); c[0] -= SUB.D * 10
        knob = knob - c
    used = 8
    while used + 2 * len(SUB.DS) <= SUB.IMAGES - 1:
        knob = knob - np.median([SUB.fit_pair(image_at(knob, d), image_at(knob, -d), d * 10)[0] for d in SUB.DS], 0)
        used += 2 * len(SUB.DS)
    SUB.set_knob(tem, knob - joint_polish(image_at, knob, PDS))


def calibrate(m):
    """Signs of the two shift measurements, from a pure defocus with no challenge running (no hidden state)."""
    m.set(mode="ronch", kV=200, corrector=True); m.aberrations(Cs_um=0)
    # signs do not depend on the source; the minimum source keeps the fine scan off the exact-blur path (14 min)
    m.set_profile(dict(m.profile(), sourceSize=0.05))
    m.set(defocus_nm=60); d4, stepA = scan(m, 2, 8, 1)
    t1, t2, w = M.match(d4[0, 0], d4[0, 1], half=24, up=50)
    c = fit_shift([(t1, t2, w, (stepA, 0.0))])
    sc = 1 if c[0] > 0 else -1
    m.set(defocus_nm=10); d4, P.STEP = scan(m, NS, ST, 8)
    s, th, q = P.raw(d4, 1); sf = 1 if P.fit_c(s, th, q)[0] > 0 else -1
    m.set(defocus_nm=0)
    if FLIP == "coarse": sc = -sc
    if FLIP == "fine": sf = -sf
    return sc, sf


if __name__ == "__main__":
    a, b = map(int, sys.argv[1].split("-")); seeds = range(a, b + 1)
    srcs = [float(x) for x in sys.argv[2].split(",")]; arms = sys.argv[3].split(",")
    m = F.connect(); prof = m.profile()
    sc, sf = calibrate(m)
    print(f"signs: coarse {sc}, fine {sf}", flush=True)
    for src in srcs:
        for arm in arms:
            res = []
            for s in seeds:
                m.set(kV=KV)
                m.challenge("corrector-ronch", seed=s)
                m.set_profile(dict(prof, sourceSize=src)); m.aberrations(Cs_um=0)
                t0 = time.time()
                if arm == "ring":
                    SUB.corrector(Noisy(m), SUB.IMAGES)  # the submitted entry: 28 images (was 60 before eval06)
                elif arm == "polish":
                    polished_entry(Noisy(m))
                elif arm == "scanpolish":
                    # the scan tuner, then the polish on Ronchigrams at its result (images from Noisy, like the entry's)
                    from joint_polish import joint_polish
                    knob = scan_tuner(m, sc, sf); tem = Noisy(m)
                    def image_at(k, dc=0):
                        SUB.set_knob(tem, k, dc)
                        return np.asarray(tem.acquire().image, dtype=float)
                    SUB.set_knob(tem, knob - joint_polish(image_at, knob, PDS))
                else:
                    scan_tuner(m, sc, sf)
                dt = time.time() - t0
                r = m.score(); m.end_challenge(); res.append(r)
                print(f"  src {src} {arm:4s} seed {s}: score {r['score']:3d}  success {r['success']}  {dt:.0f} s", flush=True)
            print(f"src {src} {arm}: mean score {np.mean([r['score'] for r in res]):.1f}, aligned {sum(r['success'] for r in res)}/{len(res)}", flush=True)
