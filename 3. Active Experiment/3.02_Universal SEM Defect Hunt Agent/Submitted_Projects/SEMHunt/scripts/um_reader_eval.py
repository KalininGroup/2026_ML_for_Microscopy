"""How well the reader names the protocol for descriptions it was not written for (3.3 by default, --hunt for 3.2).

    python scripts/um_reader_eval.py            # the rules alone (no model, instant)
    python scripts/um_reader_eval.py --model    # the rules, then one model call where they abstain

Reads tests/data/um_brief_variants.json: rewordings and translations of the sixteen descriptions and measurements
outside the sixteen, written by a model that never saw the rules. Model replies are kept in
runs/um_reader_replies.json, so a second run asks nothing again.
"""
import argparse, collections, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from semhunt import planner                                                     # noqa: E402

CACHE = ROOT / "runs" / "um_reader_replies.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true"); ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--hunt", action="store_true", help="the nine hunts of 3.2 (tests/data/brief_variants*.json)")
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    a.file = a.file or str(ROOT / "tests" / "data" / ("brief_variants.json" if a.hunt else "um_brief_variants.json"))
    items = json.loads(Path(a.file).read_text())
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def ask(prompt):
        key = hashlib.sha1(prompt.encode()).hexdigest()
        if key not in cache:
            cache[key] = planner.ask_claude_cli(prompt)
        return cache[key]

    def one(it):
        ch = {"brief": it["text"], "specimen": it.get("specimen"), "answer": it.get("answer")}
        return planner.plan(ch, model=a.model, ask=ask) if a.hunt else planner.plan_um(ch, model=a.model, ask=ask)

    with ThreadPoolExecutor(a.j) as ex:
        plans = list(ex.map(one, items))
    if a.model:
        CACHE.parent.mkdir(exist_ok=True); CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
    tally, by_kind, wrong, units = collections.Counter(), collections.defaultdict(collections.Counter), [], []
    for it, p in zip(items, plans):
        want = it["task"]
        res = ("right" if p.protocol == want else "refused" if p.protocol is None else "wrong") if want else \
              ("refused" if p.protocol is None else "accepted")
        tally[("in" if want else "out", res, p.source if p.protocol else "-")] += 1
        by_kind[it["kind"]][res] += 1
        if res in ("wrong", "accepted") or (want and res == "refused"):
            wrong.append((res, want, p.protocol, it["lang"], it["kind"], it["text"][:110], "; ".join(p.notes)[:200]))
        if want and p.protocol == want:
            asked = {"rad": "m"}.get(it["unit"], it["unit"])                 # SI either way
            got = "m" if p.unit in ("SI", "m", "rad") else p.unit
            if got != asked and not (asked == "ratio" and want in planner.UM_RATIO and got in ("m", "ratio")):
                units.append((want, it["lang"], asked, p.unit, it["text"][:90]))
    n_in = sum(1 for it in items if it["task"]); n_out = len(items) - n_in
    print(f"{len(items)} descriptions: {n_in} of the {'nine' if a.hunt else 'sixteen'} tasks, {n_out} outside them; model {'on' if a.model else 'off'}")
    for k, v in sorted(tally.items()):
        print("  ", *k, v)
    for kind, c in by_kind.items():
        print(f"   {kind:12s}", dict(c))
    for w in wrong:
        print("  !", *w, sep=" | ")
    print("units read wrongly:", len(units))
    for u in units:
        print("  u", *u, sep=" | ")


if __name__ == "__main__":
    main()
