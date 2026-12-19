"""One review of the public write-up by Claude Opus 5.5, as a sceptical judge, before submission. Runs on your machine with your key.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
    python scripts/claims.py                   # refresh evidence/claims.json first
    python scripts/final_review.py --cap 1     # one call, about $0.20; refuses to run twice unless --again

The model reads README.md, the two-page summary, the form answers, the video script, the defence sheet and evidence/claims.json, and
lists every claim it finds unsupported by claims.json or an evidence file the text names, every contradiction between the documents,
and every overstatement. The answer is saved to evidence/final_review/opus_review.md with the cost in ledger.json. It is advice:
read it, fix what is right, and say in the README which points were taken.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from claude_api import Ledger, OverCap, create  # noqa: E402

MODEL = "claude-opus-5-5"
OUT = ROOT / "evidence" / "final_review"
DOCS = ["README.md", "docs/summary.md", "docs/submission-form.md", "docs/video-script.md", "docs/defence.md", "evidence/claims.json"]

SYSTEM = """You are a sceptical judge for a hackathon on machine learning for electron microscopy, with hands-on TEM and STEM
experience. You are reviewing one entry's public documents before they are submitted. evidence/claims.json holds every number the
entry recomputed from its own logs, each with the file it came from; treat it as the record.

List, most serious first:
1. Any number or factual claim in README.md, summary.md, submission-form.md or video-script.md that disagrees with claims.json or
   with another of the documents.
2. Any claim that names no evidence and is not in claims.json (say "needs a run" if a run could settle it).
3. Any overstatement: calling the twin or a fix "correct" or "real", calling a demonstration a blind test, implying more agent
   capability than the record shows, or physics a microscopist would dispute.
4. Anything a judge would find unclear in the first 30 seconds of reading.

For each point give: the document, a quote of at most 12 words, what is wrong, and the smallest fix. Do not praise. If a category
has nothing, say so in one line. End with the three changes that matter most."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=float, default=1.0, help="hard limit in US dollars")
    ap.add_argument("--again", action="store_true", help="run even though a review already exists")
    o = ap.parse_args()
    out = OUT / "opus_review.md"
    if out.exists() and not o.again:
        sys.exit(f"{out} exists already; the plan is one review. Use --again to run another.")
    import anthropic
    text = "\n\n".join(f"===== {d} =====\n{(ROOT / d).read_text()}" for d in DOCS)
    ledger = Ledger(OUT / "ledger.json", o.cap)
    try:
        r = create(anthropic.Anthropic(), ledger, "final review", model=MODEL, max_tokens=4000, system=SYSTEM,
                   messages=[{"role": "user", "content": text}])
    except OverCap as e:
        sys.exit(str(e))
    review = "".join(b.text for b in r.content if b.type == "text")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Review by {MODEL}, one call, ${ledger.spent:.3f}\n\n{review}\n")
    print(review)
    print(f"\nsaved {out.relative_to(ROOT)}; spent ${ledger.spent:.3f} of ${o.cap:.2f}")


if __name__ == "__main__":
    main()
