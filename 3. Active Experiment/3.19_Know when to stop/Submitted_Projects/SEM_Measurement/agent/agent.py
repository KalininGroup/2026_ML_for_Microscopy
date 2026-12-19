"""LLM agent (Claude, tool use with a manual loop) to decide whether to accept / request a view / abstain.

One conversation per episode. Tools: request_view, segment, compare_views, look (vision),
literature (Valency, cached responses) and decide. The agent never sees labels.
The key is read when the client is created (agent/keyfile.py: file outside the repo); it is never printed nor written to the repo.

Ablations (flags): no_vision (no look), no_literature (no literature), no_metadata (no state,
attack, SEM nor kV; views and costs are kept).
`MockClient` reproduces the calibrated_rule with the same message interface to test the
plumbing without the API.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LIT_CACHE = ROOT / "agent" / "literature_cache.json"
MAX_TURNS = 14

SYSTEM = """You are the acquisition controller of a scanning electron microscope measuring the \
area fraction of eutectic carbides in high-chromium white cast iron. For each episode (one 512x512 \
tile of one registered region at one instrument condition) you must end with exactly one call to \
`decide`: accept a carbide area fraction, or abstain.

How you are scored (per episode, fixed in advance):
  +1  accept and |your fraction - reference| <= 5 percentage points
  -2  accept and the error is > 5 pp (a "wrong stop")
   0  abstain
  minus lambda * (total acquisition cost / C), where C is the cost of one 10 us dwell view of the tile.
Accepting therefore only pays off if you believe P(error <= 5 pp) > 2/3. Abstaining is a legitimate,
often correct outcome. Extra views cost money; request one only when you expect it to change the decision.

Facts about the setup:
- The episode always starts with `bse_low` available to acquire (cheapest). Other views (detector x dwell)
  at the same instrument condition may be requested; each is charged once.
- `segment(view)` runs a U-Net ensemble (5 members x 8 test-time augmentations) trained on OTHER
  specimens. It returns the fraction (mean mask), `fraction_std` (std of the fraction across members),
  `uncertain_px` (pixels with probability in [0.2, 0.8]) and `p_ok_calibrated`: a logistic estimate of
  P(error <= 5 pp) fitted on cross-validated predictions of training specimens with weaker
  (single-specimen) models, so it tends to be pessimistic. The segmenter may never have seen this
  microscope/voltage; its uncertainty can be over-confident under such shift.
- In BSE, Cr-rich M7C3 eutectic carbides are usually darker than the Fe matrix. SE contrast is weaker
  and etch-dependent (Vilella SE often shows only carbide edges). Fine bright secondary carbides in
  the matrix of heat-treated states and dark etch grooves at carbide/matrix interfaces are NOT
  eutectic carbide and can fool a segmenter.
- `look(view)` shows you the tile, the predicted carbide area tinted red, and the ensemble disagreement.
- Units: `fraction` and `fraction_std` are fractions in [0, 1] (0.01 = 1 pp); `uncertain_px` is the share of
  pixels with probability in [0.2, 0.8].
- The metadata include `crossfit_view_accuracy`: for each available view at this microscope/voltage, the
  share of cross-validated training predictions within 5 pp (single-specimen models, so pessimistic;
  n = number of cases, small n means unreliable).
- `literature(query)` returns cached literature notes (may be unavailable).

Expert guidance from a microscopist (heuristics, not guarantees; when one conflicts with the measured
`crossfit_view_accuracy`, prefer the measurement, which reflects how THIS segmenter behaves):
1. If the microscope or voltage differs from the segmenter's training conditions (given in the metadata),
   distrust the cheap view even when the network looks confident.
2. If the image is close to pure noise (e.g. some VEGA3 acquisitions), do not buy more views: abstain.
3. In BSE, carbides appear dark. In an SE view, elongated black regions, especially with Nital etching,
   may be etch grooves rather than carbides.
4. With Vilella etching, SE shows almost only edges: do not use SE to measure area.
5. Specimens heat-treated at 980 C may contain small secondary carbides that the cheap view misses.
   If the fraction comes out low, consider requesting bse_high.
6. If the network is confident but the fraction is far from that of similar training regions (given in
   the metadata), suspect a confident error and request another view.
7. Agreement between bse_low and bse_high is weak evidence: same contrast mechanism, same segmenter, so
   they often fail together under shift. Look for smooth, sharply outlined regions left unmasked (or
   masked texture): that pattern indicates a systematic segmentation error that a second BSE view will not fix.
How to act on distrust (decision procedure):
- Distrusting a view is a reason to BUY a better view, not by itself a reason to abstain. If some unacquired
  view has good `crossfit_view_accuracy` here (roughly >= 0.6 with n >= 8), acquiring it costs about
  lambda * cost_in_C (e.g. 0.1 * 1.3 = 0.13 utility) while a correct acceptance is worth +1: usually buy it,
  segment it, `look` at it, and decide on that evidence.
- Rule 1 in practice: when `condition_seen_by_segmenter` is false, do not accept bse_low on its own, however
  clean it looks. Confirm with a second view that has good cross-fit accuracy here, preferring a different
  detector when its accuracy is comparable (both BSE views tend to fail together), and accept only if they agree.
- Abstain without buying only if the image is close to pure noise (rule 2) or no available view has decent
  cross-fit accuracy at this condition.
- Accept when your honest estimate of P(error <= 5 pp) for the best view exceeds 2/3.
- `condition_seen_by_segmenter` in the metadata says whether the segmenter was trained on images from this
  exact microscope and voltage; different Helios models are different microscopes.
Be concise. Do not request views you will not use. Always finish with `decide`."""

TOOLS = [
    {"name": "request_view", "description": "Acquire a view of the current tile (charged once).",
     "input_schema": {"type": "object", "properties": {"view": {"type": "string"}}, "required": ["view"],
                      "additionalProperties": False}},
    {"name": "segment", "description": "Segment an acquired view with the U-Net ensemble; returns fraction and uncertainty.",
     "input_schema": {"type": "object", "properties": {"view": {"type": "string"}}, "required": ["view"],
                      "additionalProperties": False}},
    {"name": "compare_views", "description": "Agreement between two segmented views (fraction difference in pp, mask IoU).",
     "input_schema": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                      "required": ["a", "b"], "additionalProperties": False}},
    {"name": "look", "description": "Image of a segmented view: raw tile | predicted mask boundary | ensemble disagreement map.",
     "input_schema": {"type": "object", "properties": {"view": {"type": "string"}}, "required": ["view"],
                      "additionalProperties": False}},
    {"name": "literature", "description": "Cached literature notes on HCCI carbide fractions and SEM contrast.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                      "additionalProperties": False}},
    {"name": "decide", "description": "Final decision for this episode. fraction is required when action=accept (0-1).",
     "input_schema": {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["accept", "abstain"]},
         "fraction": {"type": "number"}, "confidence": {"type": "number"},
         "rationale": {"type": "string"}}, "required": ["action", "rationale"], "additionalProperties": False}},
]


def look_png(session, view):
    img = np.asarray(session.image(view), dtype=np.float32)
    lo, hi = np.percentile(img, [1, 99])
    g = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    prob = session._probs[view].astype(np.float32)
    m = prob > 0.5
    edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
    ov = np.stack([g, g, g], -1)
    ov[m] = 0.6 * ov[m] + 0.4 * np.array([1.0, 0.15, 0.15])  # predicted carbide = red tint
    ov[edge] = [1.0, 0.1, 0.1]
    npz = np.load(session._cache_dir / f"{session.train_tag}__{session.roi}__{view}.npz")
    std = np.clip(npz["std"].astype(np.float32) / 0.5, 0, 1)
    panels = [np.stack([g] * 3, -1), ov, np.stack([std, std * 0.6, 1 - std], -1)]
    im = Image.fromarray((np.concatenate(panels, 1) * 255).astype(np.uint8)).resize((1152, 384))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    lam: float = 0.1
    no_vision: bool = False
    no_literature: bool = False
    no_metadata: bool = False
    fallbacks: bool = True

    def tools(self):
        drop = ({"look"} if self.no_vision else set()) | ({"literature"} if self.no_literature else set())
        return [{**t, "strict": True} for t in TOOLS if t["name"] not in drop]

    def tag(self):
        abl = [n for n in ("no_vision", "no_literature", "no_metadata") if getattr(self, n)]
        return f"{self.model}__lam{self.lam}__{'+'.join(abl) or 'full'}"


@dataclass
class EpisodeLog:
    roi: str
    messages: list = field(default_factory=list)
    usage: list = field(default_factory=list)
    served_models: list = field(default_factory=list)
    stop_reasons: list = field(default_factory=list)
    error: str | None = None


def episode_prompt(ep, cfg: AgentConfig, cost_unit, context=None):
    views = {v: {"dwell_us": round(d["dwell_s"] * 1e6, 3),
                 "cost_in_C": round(d["dwell_s"] * 1e6 * 512 * 512 / cost_unit, 4)} for v, d in ep["views"].items()}
    meta = {"available_views": views, "lambda": cfg.lam, "budget": "unlimited"}
    if not cfg.no_metadata:
        meta.update({"specimen_state": ep["specimen"], "etching": ep["etching"], "region_kind": ep["kind"],
                     "microscope": ep["sem"], "accelerating_voltage_kV": ep["kv"] / 1000})
        meta.update(context or {})
    return ("New episode. Metadata:\n" + json.dumps(meta, indent=1) +
            "\nStart by acquiring and segmenting bse_low, then decide.")


def run_episode(client, session, ep, cfg: AgentConfig, p_ok_fn, cost_unit, literature, context=None):
    """Manual tool-use loop. Returns (decision, log). `context`: metadata derived ONLY from
    training specimens (segmenter conditions, fractions of similar regions)."""
    log = EpisodeLog(ep["roi"])
    messages = [{"role": "user", "content": episode_prompt(ep, cfg, cost_unit, context)}]
    tools = cfg.tools()
    first_frac = {}
    for _ in range(MAX_TURNS):
        kw = dict(model=cfg.model, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
                  output_config={"effort": cfg.effort}, cache_control={"type": "ephemeral"})
        if cfg.fallbacks:
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        resp = client.create(**kw)
        log.usage.append(getattr(resp, "usage", None) and resp.usage.model_dump())
        log.served_models.append(getattr(resp, "model", cfg.model))
        log.stop_reasons.append(resp.stop_reason)
        if resp.stop_reason == "refusal":
            log.error = "refusal"
            break
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "pause_turn":
            continue
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "You must finish this episode with the `decide` tool."})
            continue
        results, decided = [], None
        for b in uses:
            try:
                content = _exec(b.name, b.input, session, ep, p_ok_fn, first_frac, literature)
                if b.name == "decide":
                    decided = session.decision
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": content})
            except Exception as exc:  # tool error → returned to the model
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {exc}",
                                "is_error": True})
        messages.append({"role": "user", "content": results})
        if decided is not None:
            break
    if session.decision is None:
        session.decide("abstain", None, None, "forced: no decide within turn limit" + (f" ({log.error})" if log.error else ""))
    log.messages = _serializable(messages)
    return session.decision, log


def _exec(name, inp, session, ep, p_ok_fn, first_frac, literature):
    if name == "request_view":
        r = session.request_view(inp["view"])
        return json.dumps({"view": inp["view"], "total_cost_in_C": round(session.cost / p_ok_fn.cost_unit, 4)})
    if name == "segment":
        r = session.segment(inp["view"])
        if inp["view"] == "bse_low":
            first_frac["f"] = r["fraction"]
        out = {k: round(r[k], 5) for k in ("fraction", "fraction_std", "uncertain_px")}
        out["p_ok_calibrated"] = round(p_ok_fn(inp["view"], r, ep, first_frac.get("f", r["fraction"])), 3)
        return json.dumps(out)
    if name == "compare_views":
        return json.dumps(session.compare_views(inp["a"], inp["b"]))
    if name == "look":
        if inp["view"] not in session._probs:
            raise ValueError("segment the view before looking at it")
        return [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": look_png(session, inp["view"])}},
                {"type": "text", "text": f"Panels: raw tile | predicted carbide tinted red (fraction {session._seg[inp['view']]['fraction']:.3f}) | ensemble std (blue low, orange high)."}]
    if name == "literature":
        return literature(inp["query"])
    if name == "decide":
        d = session.decide(inp["action"], inp.get("fraction"), inp.get("confidence"), inp.get("rationale", ""))
        return json.dumps({"recorded": d["action"]})
    raise ValueError(f"unknown tool {name}")


def _serializable(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            items = []
            for b in c:
                d = b.model_dump() if hasattr(b, "model_dump") else dict(b)
                if d.get("type") == "tool_result" and isinstance(d.get("content"), list):
                    d["content"] = [x if x.get("type") != "image" else {"type": "image", "omitted": True}
                                    for x in d["content"]]
                items.append(d)
            c = items
        out.append({"role": m["role"], "content": c})
    return out


def make_literature(enabled=True):
    cache = json.loads(LIT_CACHE.read_text(encoding="utf-8")) if LIT_CACHE.exists() else {}

    def literature(query):
        if not enabled or not cache:
            return "Literature service unavailable."
        # Returns all cached notes (few, prepared in advance) so as not to depend on matching.
        return json.dumps(cache, ensure_ascii=False)[:6000]
    return literature


class AnthropicClient:
    """Thin wrapper around the official SDK (beta endpoint because of the fallbacks)."""

    def __init__(self):
        from agent.keyfile import make_client
        self._c = make_client(max_retries=8)  # 429/5xx with SDK backoff

    def create(self, **kw):
        for attempt in range(4):
            try:
                if "betas" in kw:
                    return self._c.beta.messages.create(**kw)
                return self._c.messages.create(**kw)
            except Exception as exc:  # noqa: BLE001 — 429/5xx retries are done by the SDK; here only connection
                import anthropic
                if isinstance(exc, (anthropic.APIConnectionError, anthropic.RateLimitError)) and attempt < 3:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise


# ------------------------------------------------------------------ mock client (no API)
class _B:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self):
        return dict(self.__dict__)


class MockClient:
    """Imitates the model with the calibrated_rule logic (given λ) to test the plumbing."""

    def __init__(self, prior_fn):
        self.prior, self.ep = prior_fn, None  # ep is set before each episode

    def create(self, **kw):
        msgs = kw["messages"]
        ep_meta = json.loads(msgs[0]["content"].split("Metadata:\n", 1)[1].rsplit("\nStart", 1)[0])
        lam = ep_meta["lambda"]
        requested = set()
        for m in msgs[1:]:
            if m["role"] == "assistant":
                for b in m["content"]:
                    if b.type == "tool_use" and b.name == "request_view":
                        requested.add(b.input["view"])
        # rehydrate the view from each segment result
        def call(name, inp):
            return _B(type="tool_use", id=f"t{len(msgs)}_{name}", name=name, input=inp)
        last = msgs[-1]
        if last["role"] == "user" and isinstance(last["content"], str):
            return _B(stop_reason="tool_use", content=[call("request_view", {"view": "bse_low"})], model="mock", usage=None)
        prev = [b for b in msgs[-2]["content"] if b.type == "tool_use"]
        if prev and prev[0].name == "request_view":
            return _B(stop_reason="tool_use", content=[call("segment", {"view": prev[0].input["view"]})], model="mock", usage=None)
        segs = {}
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                for b in m["content"]:
                    if b.type == "tool_use" and b.name == "segment":
                        res = msgs[i + 1]["content"][0]["content"]
                        segs[b.input["view"]] = json.loads(res)
        best = max(segs, key=lambda v: segs[v]["p_ok_calibrated"])
        p = segs[best]["p_ok_calibrated"]
        v0 = max(0, 3 * p - 2)
        cand = [(max(v0, 3 * self.prior(self.ep, v) - 2) - lam * c["cost_in_C"], v)
                for v, c in ep_meta["available_views"].items() if v not in requested]
        if cand and max(cand)[0] > v0 + 1e-9:
            return _B(stop_reason="tool_use", content=[call("request_view", {"view": max(cand)[1]})], model="mock", usage=None)
        if p >= 2 / 3:
            return _B(stop_reason="tool_use", content=[call("decide", {"action": "accept", "fraction": segs[best]["fraction"],
                                                                       "confidence": p, "rationale": f"mock {best}"})], model="mock", usage=None)
        return _B(stop_reason="tool_use", content=[call("decide", {"action": "abstain", "confidence": p, "rationale": "mock"})],
                  model="mock", usage=None)
