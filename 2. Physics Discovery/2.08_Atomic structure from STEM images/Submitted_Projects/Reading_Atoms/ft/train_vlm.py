"""Fine-tune any Unsloth vision backbone on the 2.8 train split with the author's MicroscopyGPT recipe
(LoRA r=8, alpha=8, language-model MLP layers only, lr 2e-4 linear, batch 2 x accum 4, 5 epochs),
so backbones can be compared like for like. Llama 3.2 Vision run uses train.py (same recipe).
"""
import argparse, os, json, time
from unsloth import FastVisionModel, is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=float, default=5)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--r", type=int, default=8)
p.add_argument("--alpha", type=int, default=8)
p.add_argument("--wide", action="store_true",
               help="wider LoRA: also vision layers and attention modules (author recipe: language MLP only)")
p.add_argument("--k", type=int, default=0,
               help="retrieval-augmented training: add the k nearest OTHER train structures to each prompt "
                    "(same text format as infer_vlm.py), so training matches retrieval at inference")
a = p.parse_args()

MAXLEN = 2048 if a.k == 0 else 6144   # retrieval prompts are long; Unsloth truncates at 2048 by default
model, tokenizer = FastVisionModel.from_pretrained(a.base, load_in_4bit=True, max_seq_length=MAXLEN,
                                                   use_gradient_checkpointing="unsloth")
model = FastVisionModel.get_peft_model(
    model, finetune_vision_layers=a.wide, finetune_language_layers=True,
    finetune_attention_modules=a.wide, finetune_mlp_modules=True,
    r=a.r, lora_alpha=a.alpha, lora_dropout=0, bias="none", random_state=3407)

tr = load_dataset("knc6/microscopygpt-c2db-stem")["train"]
tr_q, tr_a = tr["question"], tr["answer"]

def user_text(i):
    if a.k == 0:
        return tr_q[i]
    import re, numpy as np
    global _sims
    if "_sims" not in globals():
        idx = np.load("index.npz"); assert list(idx["train_ids"]) == tr["id"]
        _sims = idx["train"] @ idx["train"].T
        np.fill_diagonal(_sims, -np.inf)                 # never retrieve the example itself
    formula = lambda q: re.search(r"formula is (\S+?)\. Generate", q).group(1)
    nn = np.argsort(-_sims[i])[:a.k][::-1]                # most similar last (as in infer_vlm.py)
    lines = ["Atomic structures of similar 2D materials from the training set:"]
    lines += [f"Example {n} (formula {formula(tr_q[j])}):{tr_a[j].rstrip()}" for n, j in enumerate(nn, 1)]
    return "\n".join(lines + ["", tr_q[i]])

train = [{"messages": [
    {"role": "user", "content": [{"type": "text", "text": user_text(i)},
                                 {"type": "image", "image": tr[i]["image"].convert("RGB")}]},
    {"role": "assistant", "content": [{"type": "text", "text": tr_a[i]}]}]} for i in range(len(tr))]
print(a.base, "train examples", len(train), flush=True)

FastVisionModel.for_training(model)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer, max_seq_length=MAXLEN),
    train_dataset=train,
    args=SFTConfig(
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        warmup_steps=5, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=2e-4, lr_scheduler_type="linear",
        fp16=not is_bf16_supported(), bf16=is_bf16_supported(),
        optim="adamw_8bit", weight_decay=0.01, seed=3407,
        logging_steps=10, save_steps=200, save_total_limit=2,
        output_dir=a.out, report_to="none",
        remove_unused_columns=False, dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True}, max_length=MAXLEN))
t0 = time.time()
print(trainer.train(), flush=True)
model.save_pretrained(os.path.join(a.out, "final")); tokenizer.save_pretrained(os.path.join(a.out, "final"))
json.dump({"base": a.base, "train_seconds": round(time.time() - t0)}, open(os.path.join(a.out, "final", "time.json"), "w"))
print("saved", os.path.join(a.out, "final"), "train seconds", round(time.time() - t0), flush=True)
