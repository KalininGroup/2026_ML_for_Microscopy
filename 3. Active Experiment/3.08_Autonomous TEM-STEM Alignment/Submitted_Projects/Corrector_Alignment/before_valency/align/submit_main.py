# align(tem, task) for challenge 3.8. corrector: two-image fit at a known defocus offset, 4 rounds,
# then the staged polish. TEM task: the organizers' baseline approach is kept for now.
D, DNM = 60, 5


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
    knob, used = staged(image_at, knob, budget - 8 - 1)
    set_knob(tem, knob)


def align(tem, task):
    if task["id"] == "corrector-ronch":
        corrector(tem, task["budget"])
    else:
        tem_focus(tem, task)
