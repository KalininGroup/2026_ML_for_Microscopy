"""Stand-ins for the simulator, shared by the smoke tests."""

import numpy as np

from tem_align.aberrations import FOLD, sample_prior


class FakeMicroscope:
    """Knob + hidden semantics of the simulator; defocus rounded to 0.1 nm as the real one does."""

    def __init__(self):
        self.hidden = sample_prior(np.random.default_rng(1))
        self.defocus, self.cs = 0.0, 0.0
        self.ab = {k: (0.0, 0.0) for k in FOLD}
        self.acquired_at = []

    def set(self, **kw):
        if "defocus_nm" in kw:
            self.defocus = round(kw["defocus_nm"], 1)

    def aberrations(self, **kw):
        self.cs = kw.pop("Cs_um", self.cs)
        self.ab.update(kw)

    def state(self):
        ab = {}
        for k, (mag, ang) in self.ab.items():
            ab[k], ab[k + "a"] = mag, ang
        return {"defocus_nm": self.defocus, "aberrations": ab, "Cs_um": self.cs + self.hidden.c3_um}

    def challenge(self, task, seed):
        self.__init__()

    def reveal(self):
        h = self.hidden
        return {"hidden": {"mis": {"df": h.c1_nm, "C3": h.c3_um, "A1": h.a1_nm, "B2": h.b2_nm,
                                   "A2": h.a2_nm, "A3": h.a3_um}}}

    def end_challenge(self):
        pass

    def acquire(self):
        self.acquired_at.append(self.defocus)
        return type("Acq", (), {"image": np.full((8, 8), self.defocus, dtype=np.float32)})()
