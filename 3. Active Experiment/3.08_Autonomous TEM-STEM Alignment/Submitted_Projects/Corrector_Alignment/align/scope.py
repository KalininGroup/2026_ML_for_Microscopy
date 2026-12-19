# instrument layer: the alignment code talks to a Microscope and never to the simulator directly, so the same
# loop runs on the GPU sim now and on hardware later (the RL_STEM --mock pattern). a real backend needs three
# calls: ronchigram at a defocus offset, apply a corrector change, and the knob vector it has applied so far.
# the hackathon offers no real instrument (site and MLM3_Challenges read Dec 15: twins only), so SimScope is
# the only backend; RealScope is the stub to fill in once the API (AutoScript, CEOS, Nion Swift) is known.
#
# SafeScope wraps any backend. exp27 showed why it has to watch the coarse stage too: with a 1-5 A source the
# coarse shadow-shift fit diverges (median E after it 127 at 1 A, 546 at 5 A, from 14.5 for a point source)
# before any ring fit runs. limits, all in units of TU (one pi/4 at 30 mrad per term):
#   STEP: largest change per term in one command. a step past it is cut down, and logged.
#   TOTAL: largest distance per term from the starting state. a step past it is refused.
# every applied step is kept, so undo() walks back exactly; dry_run logs commands without sending them, for
# the first minutes on a real column.
import numpy as np
import ronchsim as R, measure as M, lupini as L, draws

STEP = 200.0   # sim draws start up to 186 per term (E 127-311); a real column starts far closer, tighten there
TOTAL = 300.0


class SimScope:
    # GPU sim with partial coherence and Poisson noise. truth_E is for scoring only; a real scope has none
    def __init__(self, k, src=0.0, dC1=0.0, dose=5, grid=2048):
        import ronchsim_torch as RT
        R.N = RT.N = grid
        self.RT = RT
        rng = np.random.default_rng(2000 + k)
        self.hid = M.to_vec(draws.draw(rng))
        self.ph = R.film(R.geometry(45)[1], rng=rng)
        self.nrng = np.random.default_rng(7000 + k)
        self.src, self.dC1, self.dose = src, dC1, dose
        self.knob = np.zeros(10)
        self.images = 0

    def ronchigram(self, dc_nm=0.0):
        ab = M.to_ab(self.hid + self.knob)
        a = self.RT.ronch_pc(dict(ab, C1=ab["C1"] + dc_nm), self.src, self.dC1, phase=self.ph, rng=self.nrng)
        self.images += 1
        return (self.nrng.poisson(self.dose * a) / self.dose).astype(np.float32)

    def apply(self, dc):
        self.knob = self.knob + dc

    def state(self):
        return self.knob.copy()

    def truth_E(self):
        return R.phase_error(M.to_ab(self.hid + self.knob))


class RealScope:
    # fill in for the instrument: same three methods, units as SimScope (Angstrom coefficients, nm defocus)
    def ronchigram(self, dc_nm=0.0):
        raise NotImplementedError("camera acquisition at C1 + dc_nm")

    def apply(self, dc):
        raise NotImplementedError("corrector change, cartesian coefficients in Angstrom (measure.to_vec order)")

    def state(self):
        raise NotImplementedError("corrector knobs applied so far")


class SafeScope:
    def __init__(self, scope, dry_run=False):
        self.s, self.dry_run = scope, dry_run
        self.start = scope.state()
        self.steps, self.log = [], []

    def ronchigram(self, dc_nm=0.0):
        return self.s.ronchigram(dc_nm)

    def apply(self, dc, why=""):
        u = dc / L.TU
        cut = np.clip(u, -STEP, STEP)
        if np.any(cut != u):
            self.log.append(("clamped", why, float(np.abs(u).max())))
        after = (self.s.state() - self.start) / L.TU + cut
        if np.any(np.abs(after) > TOTAL):
            self.log.append(("refused", why, float(np.abs(after).max())))
            return False
        step = cut * L.TU
        if not self.dry_run:
            self.s.apply(step)
        self.steps.append(step)
        self.log.append(("applied", why, float(np.abs(cut).max())))
        return True

    def undo(self, n=1):
        for _ in range(min(n, len(self.steps))):
            step = self.steps.pop()
            if not self.dry_run:
                self.s.apply(-step)
            self.log.append(("undone", "", float(np.abs(step / L.TU).max())))
