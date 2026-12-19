"""Few-shot Claude baseline for Mic-hackathon 3, task 2.8 (STEM image -> 2D crystal structure).

Uses only the train split for in-context examples. Modes:
  copy       : no model; answer = structure of the most similar train example (control baseline)
  retrieval  : Claude with k train examples picked by formula similarity
  random     : Claude with k random train examples
The API key is read from ~/.anthropic_key (never printed).
"""
import argparse, base64, io, json, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--mode", default="retrieval", choices=["copy", "retrieval", "random"])
p.add_argument("--k", type=int, default=4)
p.add_argument("--n", type=int, default=0, help="number of test samples (0 = all)")
p.add_argument("--model", default="claude-sonnet-5-5")
p.add_argument("--workers", type=int, default=6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

ds = load_dataset("knc6/microscopygpt-c2db-stem")
tr, te = ds["train"], ds["test"]
rng = random.Random(a.seed)
test_idx = list(range(len(te)))
if a.n:
    test_idx = rng.sample(test_idx, a.n)

def formula(q):
    return re.search(r"formula is (\S+?)\. Generate", q).group(1)

def comp(f):
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        c[el] += int(n) if n else 1
    return c

def reduced(c):
    from math import gcd
    from functools import reduce
    g = reduce(gcd, c.values())
    return tuple(sorted((k, v // g) for k, v in c.items()))

tr_q = tr["question"]; tr_a = tr["answer"]
tr_f = [formula(q) for q in tr_q]
tr_c = [comp(f) for f in tr_f]
tr_red = [reduced(c) for c in tr_c]
tr_els = [frozenset(c) for c in tr_c]
tr_stoich = [tuple(sorted(reduced(c)[i][1] for i in range(len(c)))) for c in tr_c]

def neighbours(f, k):
    """Rank train examples: same formula > same reduced formula > same element set >
    same stoichiometry pattern (prototype) with most shared elements > shared elements."""
    c = comp(f); red = reduced(c); els = frozenset(c)
    st = tuple(sorted(v for _, v in red))
    def score(i):
        return (tr_f[i] == f, tr_red[i] == red, tr_els[i] == els,
                tr_stoich[i] == st, len(els & tr_els[i]), -abs(sum(tr_c[i].values()) - sum(c.values())))
    order = sorted(range(len(tr_f)), key=lambda i: (score(i), -i), reverse=True)
    return order[:k]

def b64(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

SYSTEM = ("You are an expert electron microscopist and crystallographer. You are shown simulated HAADF-STEM "
          "images (256x256 px, viewed along [001]) of 2D materials together with their atomic structures. "
          "Predict the structure of the final image. Reply with ONLY the structure in exactly the same format "
          "as the examples: line 1 lattice lengths a b c (Angstrom), line 2 angles alpha beta gamma (degrees), "
          "then one line per atom: element x y z in fractional coordinates, then 'The miller index is (0 0 1).' "
          "The atom counts must match the given chemical formula.")

def build(ti, ex_idx):
    content = []
    for n, j in enumerate(ex_idx, 1):
        content += [{"type": "text", "text": f"Example {n}. {tr_q[j]}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(tr[j]["image"])}},
                    {"type": "text", "text": f"Answer:{tr_a[j]}"}]
    content += [{"type": "text", "text": f"Now the target. {te[ti]['question']}"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(te[ti]["image"])}},
                {"type": "text", "text": "Answer:"}]
    return content

client = None
if a.mode != "copy":
    import anthropic
    key = open(os.path.expanduser("~/.anthropic_key")).read().strip()
    client = anthropic.Anthropic(api_key=key, max_retries=6)

def run(ti):
    f = formula(te[ti]["question"])
    if a.mode == "copy":
        j = neighbours(f, 1)[0]
        return {"i": ti, "id": te[ti]["id"], "pred": tr_a[j], "true": te[ti]["answer"], "examples": [tr["id"][j]]}
    ex = neighbours(f, a.k) if a.mode == "retrieval" else rng.sample(range(len(tr)), a.k)
    ex = list(reversed(ex))  # most similar example last, right before the target
    t0 = time.time()
    r = client.messages.create(model=a.model, max_tokens=1200, system=SYSTEM,
                               messages=[{"role": "user", "content": build(ti, ex)}])
    text = "".join(b.text for b in r.content if b.type == "text")
    return {"i": ti, "id": te[ti]["id"], "pred": text, "true": te[ti]["answer"],
            "examples": [tr["id"][j] for j in ex], "in_tok": r.usage.input_tokens,
            "out_tok": r.usage.output_tokens, "sec": round(time.time() - t0, 1)}

done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["i"] for l in open(a.out)}
todo = [i for i in test_idx if i not in done]
print(f"mode={a.mode} model={a.model} k={a.k}: {len(todo)} to run ({len(done)} already done)", flush=True)
def _safe(i):
    try:
        return run(i)
    except Exception as e:  # keep going; failed items are simply re-run next time
        return {"i": i, "error": f"{type(e).__name__}: {e}"[:300]}

n_err = 0
with open(a.out, "a") as fo, ThreadPoolExecutor(a.workers if client else 1) as pool:
    for n, res in enumerate(pool.map(_safe, todo), 1):
        if "error" in res:
            n_err += 1
            print("ERROR", res["i"], res["error"], flush=True)
            continue
        fo.write(json.dumps(res) + "\n"); fo.flush()
        if n % 10 == 0:
            print(f"{n}/{len(todo)} done", flush=True)
print(f"finished, {n_err} errors", flush=True)
