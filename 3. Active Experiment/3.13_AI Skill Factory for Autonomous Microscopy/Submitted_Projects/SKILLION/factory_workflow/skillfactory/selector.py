"""Block `selector`: keeps the best candidate (train success, then a safe margin, then speed), so a bad repair never
loses a good skill, and decides what happens next: repair, harden, tune, or freeze.

Freeze rule: 100 % on train is not enough. A skill whose worst train seed ends close to the success limit fails on
new seeds, so it is frozen only when the worst seed used at most `max_worst_error` of the tolerance. Otherwise the
LLM gets up to `harden_iterations` extra calls to widen the margin ("harden"); after that the best is frozen anyway.
Every start condition is covered by the train seeds when they were picked by the seed survey (--select-seeds)."""
from __future__ import annotations

from . import bus, feedback


class Selector:
    def __init__(self, cfg, task: str):
        self.cfg, self.task = cfg, task
        self.best = None                                     # {"it", "path", "code", "ev", "stage", "worst"}
        self.hardened = 0                                    # harden iterations spent

    def _robust(self, worst) -> bool:
        return worst is None or worst <= self.cfg.budget.max_worst_error

    def _key(self, ev, worst, stage):
        """Train evidence (all train seeds) beats smoke evidence (2 seeds), then success, margin, worst error, speed
        (analysis 16 Dec: a 1/2 smoke draft was kept over a 3/6 train one because it was faster)."""
        # then the worst seed's error before speed (analysis 16 Dec, run 273c: at 50 % everywhere a draft whose worst
        # seed was 299x the tolerance was kept over one at 2.1x because it was faster)
        return (stage == "train", ev["success_rate"], self._robust(worst),
                -(worst if worst is not None else float("inf")), -ev["mean_seconds"])

    def offer(self, it, path, code, ev, stage) -> bool:
        worst, seed = feedback.worst(ev, self.task)
        better = self.best is None or (self._key(ev, worst, stage)
                                       > self._key(self.best["ev"], self.best["worst"], self.best["stage"]))
        if better:
            self.best = {"it": it, "path": path, "code": code, "ev": ev, "stage": stage, "worst": worst,
                         "worst_seed": seed}
        b = self.best
        bus.status("selector", "ok" if better else "idle",
                   "best: it%d %.0f%%%s" % (b["it"], 100 * b["ev"]["success_rate"],
                                            "" if b["worst"] is None else ", worst seed %.0f%% of tol." % (100 * b["worst"])),
                   best_it=b["it"], best_success=b["ev"]["success_rate"], best_score=round(b["ev"]["score"], 3),
                   best_worst_error=b["worst"])
        return better

    def _passes_train(self) -> bool:
        b = self.best
        return bool(b and b["stage"] == "train" and b["ev"]["success_rate"] >= self.cfg.budget.target_success)

    def done(self) -> bool:
        return self._passes_train() and (self._robust(self.best["worst"])
                                         or self.hardened >= self.cfg.budget.harden_iterations)

    def decide(self) -> str:
        """repair | harden | tune | freeze."""
        b = self.best
        if self.done():
            nxt = "freeze"
        elif self._passes_train():                         # 100 % but too close to the limit on some seed
            nxt = "harden"
            self.hardened += 1
        elif b and b["ev"]["success_rate"] >= 0.6:
            nxt = "tune"
        else:
            nxt = "repair"
        dst = {"freeze": "freezer", "tune": "optimizer", "repair": "orchestrator", "harden": "orchestrator"}[nxt]
        extra = {"worst_error_frac": b["worst"], "worst_seed": b["worst_seed"]} if b and nxt in ("freeze", "harden") else {}
        bus.emit("selector", dst, nxt, **extra)
        return nxt

    def harden_note(self) -> str:
        """What the LLM is told when the best skill passes every train seed with too thin a margin."""
        b = self.best
        return ("Every train seed passes, but the margin is too thin to freeze: the worst seed (%s) ends at %.0f%% of "
                "the success tolerance; a skill is frozen only below %.0f%%, because the official bench uses new seeds. "
                "Tolerance used per seed (best skill, it%d): %s.\n"
                "Make the best skill more robust on its hardest seeds: find why they end close to the limit (start "
                "condition, signal, step size, stopping rule) and fix that case, without slowing the others much. "
                "Start from the best skill, not from scratch."
                % (b["worst_seed"], 100 * b["worst"], 100 * self.cfg.budget.max_worst_error, b["it"],
                   feedback.margin_text(b["ev"], self.task)))
