"""Claude looks at the scan and names the defect. It never changes the numeric score."""
import base64
import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from afm_trust import picture, picture_for_claude, score
from simulate import scan, surface

MODEL = "claude-opus-5-5"
# US$ per million tokens (input, output), checked 16 Dec 2026
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0)}
LABELS = ("clean", "noise", "line_jumps", "scars", "interference", "slow_feedback", "blunt_tip")
PROMPT = """You are an expert in atomic force microscopy. The six panels show one scan of a nominally flat,
silicon-like surface with fine rounded grains.
A: trace as acquired, only one plane removed (jumps between lines are visible here).
B and C: trace and retrace, with the mean and slope of every line removed. D: their difference, same scale.
E and F: zooms on B and C at the same place.

Name the single main problem:
- clean: the passes agree and no defect stands out
- noise: random grain that differs between the passes
- line_jumps: neighbouring lines sit at different heights (panel A)
- scars: isolated bright or dark streaks along single lines
- interference: a regular ripple along the scan lines
- slow_feedback: detail smeared along the scan direction, in opposite senses in the two passes
- blunt_tip: both passes agree, but grains look wide and dome-like with narrow dark valleys between them, in all directions

Defects can be mild. Say what you see, not what you expect. Use low confidence when two answers are plausible."""


class Diagnosis(BaseModel):
    main_problem: Literal["clean", "noise", "line_jumps", "scars", "interference", "slow_feedback", "blunt_tip"]
    confidence: Literal["low", "medium", "high"]
    evidence: str = Field(description="One or two sentences on what is visible in the image")
    next_action: str = Field(description="One concrete change the operator should try on the next scan")
    usable_for_roughness: bool = Field(description="Could a roughness value from this scan be trusted?")


def features(r):
    """Scale-free measurements, the input of the decision tree."""
    s = r["raw_rms"] + 1e-12
    res = r["resolution_px"] if r["resolution_px"] < 64 else 64.0
    z = r["images"][0] + r["images"][1]
    skew = float((z ** 3).mean() / (z ** 2).mean() ** 1.5)
    ratio = r["corr_along_px"] / r["corr_across_px"] if r["corr_across_px"] > 0 else 1.0
    return [r["agreement"], r["continuity"], res, r["line_jitter"] / s, r["scar_fraction"], r["periodic_share"],
            r["isotropy"], ratio if ratio == ratio else 1.0, skew]


def train_tree(per_label=80, seed=900):
    """A fair classical rival: a small decision tree trained on other simulated scans (different seed)."""
    from sklearn.tree import DecisionTreeClassifier
    data = blind_set(per_label, seed=seed)
    return DecisionTreeClassifier(max_depth=7, min_samples_leaf=5, random_state=0).fit(
        [features(r) for _, r in data], [l for l, _ in data])


def wilson(k, n, z=1.96):
    """95% interval of a success rate."""
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * ((p * (1 - p) + z * z / 4 / n) / n) ** 0.5 / d
    return m - h, m + h


def by_rules(r):
    """Fixed thresholds on the measurements. They have no rule for a blunt tip."""
    if r["line_jitter"] > 0.4 * r["raw_rms"]:
        return "line_jumps"
    if r["scar_fraction"] > 0.015:
        return "scars"
    if r["periodic_share"] > 0.1:
        return "interference"
    if r["isotropy"] < 0.5:
        return "slow_feedback"
    return "noise" if r["agreement"] < 0.8 else "clean"


class Judge:
    def __init__(self, api_key=None, model=MODEL, cache="claude_cache.json", client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"], max_retries=6)
        self.client, self.model, self.path = client, model, Path(cache)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.tokens, self.lock = [0, 0], threading.Lock()

    @property
    def cost(self):
        """US$ spent by this object."""
        return sum(t * p for t, p in zip(self.tokens, PRICES[self.model])) / 1e6

    def save(self):
        with self.lock:
            old = json.loads(self.path.read_text()) if self.path.exists() else {}
            self.path.write_text(json.dumps(old | self.cache, indent=1))

    def ask(self, r, text, schema, read=0, draw=picture):
        """Show Claude one scan and get an answer in the given form. Answers are cached."""
        key = hashlib.sha256(f"{self.model}|{read}|{text}".encode() + r["images"][0].tobytes()
                             + r["images"][1].tobytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        buf = io.BytesIO()
        draw(r).savefig(buf, format="png")
        msg = self.client.messages.parse(
            model=self.model, max_tokens=16000, output_format=schema,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": text}]}])
        with self.lock:
            self.tokens[0] += msg.usage.input_tokens
            self.tokens[1] += msg.usage.output_tokens
        if msg.parsed_output is None:
            raise RuntimeError(f"Claude gave no usable answer (stop reason: {msg.stop_reason})")
        with self.lock:
            self.cache[key] = msg.parsed_output.model_dump()
        return self.cache[key]

    def look(self, r, read=0):
        """Diagnose one result of afm_trust.score. Claude is not told the score or the flags."""
        return self.ask(r, PROMPT, Diagnosis, read, picture_for_claude)

    def look_many(self, results, read=0, workers=6):
        """Diagnose several scans. A failed call is reported in its own row and does not stop the others."""
        def one(r):
            try:
                return self.look(r, read)
            except Exception as e:
                return {"main_problem": "error", "confidence": "", "evidence": f"{type(e).__name__}: {e}"[:300],
                        "next_action": "", "usable_for_roughness": None}
        with ThreadPoolExecutor(workers) as ex:
            out = list(ex.map(one, results))
        self.save()
        return out


def blind_set(per_label=20, n=256, seed=500):
    """Simulated scans with one known defect each, from mild to strong, for a blind test."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for label in LABELS:
        for _ in range(per_label):
            z = surface(n, corr_px=rng.uniform(8, 30), rng=rng)
            s = z.std()
            u = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            kw = {"noise": 0.08 * s}
            kw |= {"clean": {}, "noise": {"noise": s * u(0.25, 2)}, "line_jumps": {"line_jumps": s * u(0.3, 3)},
                   "scars": {"scars": int(u(4, 50))}, "interference": {"interference": s * u(0.15, 2)},
                   "slow_feedback": {"slow_feedback": u(4, 30)}, "blunt_tip": {"blunt_tip": u(4, 14)}}[label]
            out.append((label, score(*scan(z, **kw, rng=rng))))
    order = rng.permutation(len(out))
    return [out[i] for i in order]
