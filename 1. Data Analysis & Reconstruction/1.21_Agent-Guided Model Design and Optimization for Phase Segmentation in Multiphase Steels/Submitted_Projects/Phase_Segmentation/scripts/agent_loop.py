"""Agent loop for tracks B2 and B3: propose a change, run it, score it, log it, repeat.

Run the self-check with fake parts (no GPU, no API key needed):
    python scripts/agent_loop.py
Ask Claude for one real proposal (needs ANTHROPIC_API_KEY in the environment or in .env, costs a few cents):
    python scripts/agent_loop.py --ask-claude
"""
import json
import os
import sys
import time
from pathlib import Path

# The only settings a proposer may change. "keep" means leave that setting alone.
KNOBS = {
    "loss": ["keep", "ce", "ce+dice"],
    "augment": ["keep", "none", "brightness", "flips", "brightness+flips"],
    "postprocess": ["keep", "none", "closing"],
    "learning_rate": ["keep", "1e-4", "3e-4", "1e-3"],
}
PRICE_PER_MTOK = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10)}  # USD (input, output), tools/claude-api.md
PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {"idea": {"type": "string"}, "source": {"type": "string"},
                   **{k: {"type": "string", "enum": v} for k, v in KNOBS.items()}},
    "required": ["idea", "source", *KNOBS],
    "additionalProperties": False,
}
SYSTEM = """You improve a U-Net that segments SEM images of DP800 dual-phase steel into ferrite and martensite.
Each turn you get the logbook of earlier tries and propose exactly one next experiment.
Change as few settings as possible, so the effect can be attributed. Set every other setting to "keep".
"idea" is one plain sentence saying what you change and why it should help for this steel.
"source" names the paper or reasoning the idea comes from. Write "own reasoning" if there is no paper. Never invent a citation."""


def load_env(path=".env"):
    """Read KEY=value lines from a local .env file, which is never committed."""
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key, value.strip('"'))


def claude_propose(history, model="claude-opus-5-5"):
    """Ask Claude for the next experiment. Returns (proposal, llm usage) like fake_propose."""
    import anthropic  # imported here so the fake self-check runs without the package
    seen = [{"try": r["try"], "config": r["config"], "scores": r["scores"]} for r in history]
    response = anthropic.Anthropic().beta.messages.create(
        model=model, max_tokens=16000, system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": PROPOSAL_SCHEMA}},
        messages=[{"role": "user", "content": "Logbook so far:\n" + json.dumps(seen, indent=1)}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude stopped with {response.stop_reason}, no usable proposal")
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    change = {k: data[k] for k in KNOBS if data[k] != "keep"}
    tokens_in, tokens_out = response.usage.input_tokens, response.usage.output_tokens
    price_in, price_out = PRICE_PER_MTOK[model]  # shortcut: priced as the asked model even if a fallback served it
    llm = {"model": response.model, "tokens_in": tokens_in, "tokens_out": tokens_out,
           "cost_usd": round((tokens_in * price_in + tokens_out * price_out) / 1e6, 5)}
    return {"idea": data["idea"], "source": data["source"], "change": change}, llm

# The three ideas from the dataset paper (Medghalchi et al. 2024). The fake proposer walks this list.
PAPER_IDEAS = [
    {"idea": "add Dice to the cross-entropy loss", "source": "Medghalchi 2024, Fig. 10", "change": {"loss": "ce+dice"}},
    {"idea": "brightness and contrast augmentation", "source": "Medghalchi 2024", "change": {"augment": "brightness"}},
    {"idea": "light morphological closing of the map", "source": "Medghalchi 2024", "change": {"postprocess": "closing"}},
]


def fake_propose(history):
    """Stands in for the LLM: returns the next paper idea, plus fake token use."""
    proposal = PAPER_IDEAS[len(history) % len(PAPER_IDEAS)]
    return proposal, {"model": "fake", "tokens": 0, "cost_usd": 0.0}


def fake_run(config):
    """Stands in for training + scoring: a made-up but repeatable validation score."""
    bonus = {"loss": 0.02, "augment": 0.03, "postprocess": 0.01}
    iou = 0.80 + sum(bonus[k] for k in config if k in bonus)
    return {"iou_martensite": round(iou, 3), "gpu_seconds": 0.0}


def run_loop(track, budget, propose, run, logbook, metric="iou_martensite"):
    """Try `budget` proposals on top of the best config so far. Returns the best log row."""
    best_config, history = {}, []
    best = None
    for attempt in range(1, budget + 1):
        proposal, llm = propose(history)
        config = {**best_config, **proposal["change"]}
        scores = run(config)
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "track": track, "try": attempt,
               "idea": proposal["idea"], "source": proposal["source"], "config": config,
               "scores": scores, "llm": llm}
        history.append(row)
        with open(logbook, "a", encoding="utf-8") as f:  # append, so a crash never loses earlier tries
            f.write(json.dumps(row) + "\n")
        if best is None or scores[metric] > best["scores"][metric]:
            best, best_config = row, config  # keep a change only if the validation score went up
    return best


if __name__ == "__main__":
    if "--ask-claude" in sys.argv:
        load_env()
        proposal, llm = claude_propose([])
        assert set(proposal["change"]) <= set(KNOBS), proposal
        print(json.dumps({"proposal": proposal, "llm": llm}, indent=1))
        sys.exit()
    log = Path("logbook-selfcheck.jsonl")
    log.unlink(missing_ok=True)
    best = run_loop("B2", budget=3, propose=fake_propose, run=fake_run, logbook=log)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and [r["try"] for r in rows] == [1, 2, 3]
    assert best["scores"]["iou_martensite"] == 0.86 and best["try"] == 3
    assert best["config"] == {"loss": "ce+dice", "augment": "brightness", "postprocess": "closing"}
    log.unlink()
    for r in rows:
        print(r["try"], r["idea"], "->", r["scores"]["iou_martensite"])
    print("self-check passed, best try:", best["try"])
