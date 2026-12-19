"""Sequential per-region session: shared tools for the LLM agent and the rule_policy.

ReplaySession: real test. Images ONLY via the starter's `Replay`; segmentation with the fold's
               ensemble (trained without the held-out). Never touches labels.
TableSession:  simulation over cross-fit predictions of TRAINING specimens (to
               tune the rule's thresholds without looking at the held-out).
Both expose: available_views, cost, budget, request_view(view), segment(view), compare_views(a,b),
decide(action, fraction, confidence, rationale) and trace.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reliable_sem.core import Replay  # noqa: E402
from seg.common import ROOT, train_set_tag  # noqa: E402

ACTIONS = ("accept", "abstain")


def view_cost(region, view):
    """Starter proxy cost: dwell µs × pixels of the registered crop."""
    h, w = region["crop_yxhw"][-2:]
    return float(region["views"][view]["dwell_s"]) * 1e6 * h * w


class _Base:
    def __init__(self, region, budget=float("inf")):
        self.region = region
        self.roi = region["roi"]
        self.budget = float(budget)
        self.available_views = {v: view_cost(region, v) for v in region["views"]}
        self.trace = []
        self.decision = None
        self._seg = {}

    def _log(self, tool, args, result):
        self.trace.append({"step": len(self.trace), "tool": tool, "args": args, "result": result,
                           "cost_after": self.cost})

    def compare_views(self, a, b):
        if a not in self._seg or b not in self._seg:
            raise ValueError("Segmenta ambas vistas antes de compararlas")
        sa, sb = self._seg[a], self._seg[b]
        res = {"views": [a, b], "fraction_diff_pp": round(100 * abs(sa["fraction"] - sb["fraction"]), 3)}
        ma, mb = self._mask(a), self._mask(b)
        if ma is not None and mb is not None:
            inter, union = np.count_nonzero(ma & mb), np.count_nonzero(ma | mb)
            res["mask_iou"] = round(inter / union, 4) if union else 1.0
        self._log("compare_views", {"a": a, "b": b}, res)
        return res

    def _mask(self, view):
        return None

    def decide(self, action, fraction=None, confidence=None, rationale=""):
        if action not in ACTIONS:
            raise ValueError(f"action debe ser una de {ACTIONS}")
        if action == "accept" and (fraction is None or not 0 <= fraction <= 1):
            raise ValueError("accept requiere fraction en [0,1]")
        self.decision = {"action": action, "fraction": fraction, "confidence": confidence,
                         "rationale": rationale, "cost": self.cost, "views": list(self.requested)}
        self._log("decide", self.decision, None)
        return self.decision


class ReplaySession(_Base):
    def __init__(self, region, image_loader, cfg_name, train_specimens, ensemble=None,
                 budget=float("inf"), cache=True):
        super().__init__(region, budget)
        self._replay = Replay(region, image_loader, budget)
        self.train_tag = train_set_tag(train_specimens)
        self.cfg_name = cfg_name
        self._ensemble = ensemble
        self._train_specimens = train_specimens
        self._obs = {}
        self._probs = {}
        self._cache_dir = ROOT / "results/seg" / cfg_name / "cache" if cache else None
        assert region["specimen"] not in train_specimens, "fuga: el ensemble vio el espécimen held-out"

    @property
    def cost(self):
        return self._replay.cost

    @property
    def requested(self):
        return list(self._replay.requested)

    def request_view(self, view):
        obs = self._replay.request(view)  # charges cost and validates budget
        self._obs[view] = obs
        res = {"view": view, "dwell_us": obs.dwell_s * 1e6, "cost_charged_total": self.cost,
               "shape": list(obs.image.shape)}
        self._log("request_view", {"view": view}, res)
        return obs

    def image(self, view):
        if view not in self._obs:
            raise ValueError(f"Vista {view} no adquirida; usa request_view primero")
        return self._obs[view].image

    def segment(self, view):
        if view not in self._obs:
            raise ValueError(f"Vista {view} no adquirida; usa request_view primero")
        if view not in self._seg:
            key = f"{self.train_tag}__{self.roi}__{view}"
            cj = self._cache_dir / f"{key}.json" if self._cache_dir else None
            cn = self._cache_dir / f"{key}.npz" if self._cache_dir else None
            if cj is not None and cj.exists():
                summ = json.loads(cj.read_text())
                prob = np.load(cn)["prob"]
            else:
                if self._ensemble is None:
                    from seg.common import Ensemble
                    self._ensemble = Ensemble(self.cfg_name, self._train_specimens)
                r = self._ensemble.predict(self._obs[view].image)
                summ, prob = r.summary(), r.prob
                if cj is not None:
                    cj.parent.mkdir(parents=True, exist_ok=True)
                    cj.write_text(json.dumps(summ))
                    np.savez_compressed(cn, prob=prob, std=r.member_std_map)
            self._seg[view] = summ
            self._probs[view] = prob
        out = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in self._seg[view].items()}
        self._log("segment", {"view": view}, out)
        return out

    def _mask(self, view):
        return self._probs[view] > 0.5 if view in self._probs else None


class TableSession(_Base):
    """Reproduces the session from cross-fit prediction rows (no images or masks).

    `rows` = {view: dict(fraction, fraction_std, fraction_soft, uncertain_px)} of ONE ROI of a
    training specimen, predicted by a model that did not see it.
    """

    def __init__(self, region, rows, budget=float("inf")):
        super().__init__(region, budget)
        self._rows = rows
        self._cost = 0.0
        self._requested = []

    @property
    def cost(self):
        return self._cost

    @property
    def requested(self):
        return list(self._requested)

    def request_view(self, view):
        if view not in self._requested:
            c = self.available_views[view]
            if self._cost + c > self.budget + 1e-8:
                raise ValueError("Acquisition budget exceeded")
            self._cost += c
            self._requested.append(view)
        self._log("request_view", {"view": view}, {"view": view, "cost_charged_total": self._cost})

    def segment(self, view):
        if view not in self._requested:
            raise ValueError(f"Vista {view} no adquirida")
        r = self._rows[view]
        self._seg[view] = {k: float(r[k]) for k in ("fraction", "fraction_std", "fraction_soft", "uncertain_px")}
        self._log("segment", {"view": view}, self._seg[view])
        return self._seg[view]
