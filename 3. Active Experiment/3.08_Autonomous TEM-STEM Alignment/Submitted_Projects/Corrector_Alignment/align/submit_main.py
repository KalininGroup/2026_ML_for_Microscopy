# align(tem, task) for challenge 3.8. corrector: two-image fit at a known defocus offset, 4 rounds,
# then Sawada rounds (segment autocorrelation at
# +-D, median over 5 defoci per round, 2 rounds: 28 images of the 150 allowed). TEM task: our Thon-ring series fit (tem_thon.py), with the
# organizers' baseline as the fallback when the final ring fit is weak.
D, DNM = 60, 5
# Sawada defoci. Was 40-130 step 10 at 60 images. On random films (exp46, 16 draws) 5 defoci and 2 rounds give
# median E 2.10 and 12/16 aligned against 2.45 and 11/16, with half the images; more rounds only wander at the
# film-texture bias floor (5 defoci: 2.35 at 40 images, 2.48 at 60). Twin held-out seeds 101-120: 96.2 vs 91.8,
# partly the twin's one fixed film (exp45), which is why the choice rests on random films.
DS = range(40, 121, 20)
IMAGES = 30


def set_knob(tem, k, dc=0):
    ab = to_ab(k)
    tem.set(defocus_nm=float(ab["C1"] + dc))
    tem.aberrations(A1=(ab["A1"], ab["A1a"]), B2=(ab["B2"], ab["B2a"]), A2=(ab["A2"], ab["A2a"]),
                    A3=(ab["A3"], ab["A3a"]), Cs_um=float(ab["C3"]))


def corrector(tem, budget):
    def image_at(k, dc=0):
        set_knob(tem, k, dc)
        return np.asarray(tem.acquire().image, dtype=float)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = match(image_at(knob, D), image_at(knob, D + DNM), half=24, up=50)
        c, u = fit_robust(t1, t2, DNM * 10, w)
        c[0] -= D * 10
        knob = knob - c
    used = 8
    while used + 2 * len(DS) <= budget - 1:
        cs = [fit_pair(image_at(knob, d), image_at(knob, -d), d * 10)[0] for d in DS]
        used += 2 * len(DS)
        knob = knob - np.median(cs, 0)
    set_knob(tem, knob)


def align(tem, task):
    if task["id"] == "corrector-ronch":
        corrector(tem, min(task["budget"], IMAGES))
    else:
        # A good fit correlates about 0.4 with the rings; the wrong-basin fits seen in exp23 sat near 0.1.
        if tem_thon(tem, task) > -0.25:
            tem_focus(tem, task)
