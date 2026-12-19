"""M2 across models: could a stronger language model be the referee? The task of run 2 given to other models.

    pip install anthropic
    python scripts/m2_models.py --cap 2                     Claude Sonnet 5.5 and Claude Opus 5.5 (Haiku 5.5 is run 2)

Other vendors are optional, each with its own key in your shell and its own package:

    pip install openai          OPENAI_API_KEY       --models openai:MODEL_ID
    pip install openai          OPENROUTER_API_KEY   --models openrouter:VENDOR/MODEL_ID   (one key, many vendors)
    pip install google-genai    GEMINI_API_KEY       --models google:MODEL_ID

To spend little, the design is smaller than run 2: the same six logs, the rule alone (the documentation made no difference to
Haiku), two repeats, so 12 calls per model. The prompt, logs and scoring are run 2's, imported from m2_llm_judge.py. Claude calls go
through the same ledger and hard dollar cap as everything else; other vendors' prices are not known here, so they are limited by
--max-calls per model and their tokens are recorded without a price.

Outputs: evidence/m2/models/<model>/calls/*.json, results.json and ledger.json; evidence/m2/models/summary.json across models.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import m2_llm_judge as J  # noqa: E402
from claude_api import PRICES, Ledger, OverCap, create  # noqa: E402

OUT = ROOT / "evidence" / "m2" / "models"
DEFAULT = "claude-sonnet-5-5,claude-opus-5-5"


def safe(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def ask(model, text, max_tokens, ledger, label):
    """One answer and its token counts, whichever vendor the model belongs to."""
    if ":" not in model:
        import anthropic
        r = create(anthropic.Anthropic(), ledger, label, model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": text}])
        return "".join(b.text for b in r.content if b.type == "text"), dict(input=r.usage.input_tokens, output=r.usage.output_tokens), r.stop_reason
    vendor, name = model.split(":", 1)
    for attempt in range(5):
        try:
            if vendor in ("openai", "openrouter"):
                from openai import OpenAI
                client = OpenAI() if vendor == "openai" else OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
                msgs = [{"role": "user", "content": text}]
                try:
                    r = client.chat.completions.create(model=name, messages=msgs, max_completion_tokens=max_tokens)
                except TypeError:
                    r = client.chat.completions.create(model=name, messages=msgs, max_tokens=max_tokens)
                u = getattr(r, "usage", None)
                return (r.choices[0].message.content or ""), dict(input=getattr(u, "prompt_tokens", None), output=getattr(u, "completion_tokens", None)), r.choices[0].finish_reason
            if vendor == "google":
                from google import genai
                r = genai.Client().models.generate_content(model=name, contents=text, config={"max_output_tokens": max_tokens})
                u = getattr(r, "usage_metadata", None)
                return (r.text or ""), dict(input=getattr(u, "prompt_token_count", None), output=getattr(u, "candidates_token_count", None)), None
            raise SystemExit(f"unknown vendor {vendor!r}: use a Claude model id, openai:, openrouter: or google:")
        except SystemExit:
            raise
        except Exception as e:  # rate limits and overloads: wait and retry a few times
            if attempt == 4:
                raise
            print(f"  {model}: {type(e).__name__}, retrying", flush=True)
            time.sleep(5 * 2 ** attempt)


def parse(text, truth):
    said = None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):  # the last flat JSON object in the answer, as in run 2
        try:
            said = json.loads(m.group(0))
            break
        except ValueError:
            continue
    answered = isinstance(said, dict) and any(k in said for k in truth)
    return ({str(k): str(v).strip() for k, v in said.items()} if answered else {}), answered


def run_model(model, o, ledger):
    folder = OUT / safe(model)
    (folder / "calls").mkdir(parents=True, exist_ok=True)
    rows, made = [], 0
    for name, stem in J.LOGS.items():
        truth = J.code_verdicts(stem)
        for rep in range(1, o.repeats + 1):
            f = folder / "calls" / f"{name}_rule_{rep}.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
                continue
            if ":" in model and made >= o.max_calls:
                print(f"  {model}: --max-calls {o.max_calls} reached")
                break
            p = J.prompt(stem, False)
            text, tokens, stop = ask(model, p, o.max_tokens, ledger, f"m2 {model} {name} rule {rep}")
            made += 1
            said, answered = parse(text, truth)
            upper = {k: v.upper() for k, v in said.items()}
            row = dict(log=name, condition="rule", repeat=rep, model=model, code=truth, judge=said, answered=answered, stop_reason=stop,
                       tokens=tokens, false_accusations=sorted(k for k, v in upper.items() if v == "BROKEN" and truth.get(k) != "BROKEN") if answered else [],
                       misses=sorted(k for k, v in truth.items() if v == "BROKEN" and upper.get(k) != "BROKEN") if answered else [],
                       prompt=p, answer=text)
            f.write_text(json.dumps(row, indent=1))
            rows.append(row)
            print(f"{model:24} {name:18} #{rep}: " + (f"false accusations {row['false_accusations'] or '-'}; misses {row['misses'] or '-'}"
                  if answered else f"NO ANSWER (stop reason {stop})"), flush=True)
    return rows


def summarise(model, rows):
    pairs = {}
    for r in rows:
        if not r.get("answered"):
            continue
        for law, v in r["code"].items():
            k = f"{v.lower()} -> {(r['judge'].get(law) or 'missing').lower()}"
            pairs[k] = pairs.get(k, 0) + 1
    once = sum(n for k, n in pairs.items() if k.startswith("broken once ->"))
    once_kept = sum(n for k, n in pairs.items() if k in ("broken once -> broken once", "broken once -> undecided"))
    return dict(model=model, calls=len(rows), answered=sum(bool(r.get("answered")) for r in rows),
                with_false_accusation=sum(bool(r["false_accusations"]) for r in rows), with_miss=sum(bool(r["misses"]) for r in rows),
                single_breaks=once, single_breaks_flagged=once_kept, pairs=pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT, help="comma-separated; Claude ids, or openai:/openrouter:/google: followed by the model id")
    ap.add_argument("--cap", type=float, default=2.0, help="hard limit in US dollars for all Claude calls of this script together")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--max-calls", type=int, default=12, help="per model, for vendors whose prices are not known here")
    o = ap.parse_args()
    models = [m.strip() for m in o.models.split(",") if m.strip()]
    for m in models:
        if ":" not in m and m not in PRICES:
            raise SystemExit(f"{m}: no price known in scripts/claude_api.py, so the cap cannot be enforced")
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(OUT / "ledger.json", o.cap)
    summary = []
    try:
        for m in models:
            summary.append(summarise(m, run_model(m, o, ledger)))
    except OverCap as e:
        print(e)
    # include every model run so far, and Haiku's run 2 for comparison (rule condition only, so like for like)
    allrows = {}
    for f in OUT.glob("*/calls/*.json"):
        r = json.loads(f.read_text())
        allrows.setdefault(r["model"], []).append(r)
    run2 = json.loads((ROOT / "evidence" / "m2" / "run2" / "results.json").read_text())
    allrows[run2["model"] + " (run 2, rule only)"] = [dict(c, answered=c.get("answered", True)) for c in run2["calls"] if c["condition"] == "rule"]
    table = [summarise(m, rs) for m, rs in sorted(allrows.items())]
    (OUT / "summary.json").write_text(json.dumps(dict(note="false accusation: BROKEN where the code did not say BROKEN; miss: the reverse. "
                                                           "single_breaks: laws one experiment broke (the code says 'broken once'); "
                                                           "flagged: the model kept a warning ('broken once' or 'undecided') instead of 'holds'.",
                                                      spent_usd_claude=round(ledger.spent, 4), models=table), indent=1))
    for s in table:
        print(f"{s['model']:40} answered {s['answered']}/{s['calls']}; false accusations in {s['with_false_accusation']}, misses in "
              f"{s['with_miss']}; single breaks flagged {s['single_breaks_flagged']}/{s['single_breaks']}")
    print(f"Claude spending for this script so far: ${ledger.spent:.3f} (cap ${o.cap:.2f})")


if __name__ == "__main__":
    main()
