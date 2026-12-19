"""Inference for any fine-tuned Unsloth vision backbone, with (--k 8) or without (--k 0) retrieval.
Same retrieval as infer.py: 8 nearest train structures from index.npz (train split only) as text examples,
most similar last; the target image is the only image. Greedy decoding.
"""
import argparse, json, os, re, time
import numpy as np, torch
from unsloth import FastVisionModel
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True)
p.add_argument("--k", type=int, default=8)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--n", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--cache", default="", help="optional generate(cache_implementation=...), e.g. dynamic")
a = p.parse_args()

ds = load_dataset("knc6/microscopygpt-c2db-stem")
tr, te = ds["train"], ds["test"]
idx = np.load("index.npz")
assert list(idx["train_ids"]) == tr["id"] and list(idx["test_ids"]) == te["id"]
sims = idx["test"] @ idx["train"].T
tr_q, tr_a = tr["question"], tr["answer"]
formula = lambda q: re.search(r"formula is (\S+?)\. Generate", q).group(1)

def prompt(ti):
    q = te[ti]["question"]
    if a.k == 0:
        return q, []
    nn = np.argsort(-sims[ti])[:a.k][::-1]
    lines = ["Atomic structures of similar 2D materials from the training set:"]
    lines += [f"Example {n} (formula {formula(tr_q[j])}):{tr_a[j].rstrip()}" for n, j in enumerate(nn, 1)]
    lines += ["", q]
    return "\n".join(lines), [tr["id"][j] for j in nn]

model, tok = FastVisionModel.from_pretrained(a.adapter, load_in_4bit=True)
FastVisionModel.for_inference(model)
mtype = getattr(model.config, "model_type", "")
nested_images = mtype == "mllama" or mtype.startswith("gemma")   # these processors want [[img], [img], ...]
is_mllama = mtype == "mllama"
tok.tokenizer.padding_side = "left"

todo = list(range(len(te)))[: a.n or None]
done = {json.loads(l)["i"] for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [i for i in todo if i not in done]
print(f"{a.adapter} k={a.k}: {len(todo)} to run", flush=True)
t0 = time.time()
with open(a.out, "a") as fo:
    for b in range(0, len(todo), a.bs):
        batch = todo[b:b + a.bs]
        texts, imgs, exs = [], [], []
        for ti in batch:
            txt, ex = prompt(ti)
            msg = [{"role": "user", "content": [{"type": "text", "text": txt}, {"type": "image"}]}]
            texts.append(tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False))
            im = te[ti]["image"]
            im = im if is_mllama else im.convert("RGB")
            imgs.append([im] if nested_images else im); exs.append(ex)
        inp = tok(images=imgs, text=texts, add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen_kw = {"cache_implementation": a.cache} if a.cache else {}
            out = model.generate(**inp, max_new_tokens=700, do_sample=False, use_cache=True, **gen_kw)
        dec = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for ti, txt, ex in zip(batch, dec, exs):
            fo.write(json.dumps({"i": ti, "id": te[ti]["id"], "pred": txt, "true": te[ti]["answer"], "examples": ex}) + "\n")
        fo.flush()
        print(f"{b + len(batch)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
print("finished", flush=True)
