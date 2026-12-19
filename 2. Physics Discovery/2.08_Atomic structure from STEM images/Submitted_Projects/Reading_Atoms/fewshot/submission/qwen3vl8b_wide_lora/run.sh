#!/bin/bash
# Train the wide LoRA on the train split, predict the 352 test images, build the submission.
# Run from the repository root (needs one A100-class GPU).
pip install unsloth==2026.12.9 torch==2.14.1 transformers==5.18.0 trl==1.19.0 peft==0.22.0 datasets pymatgen
cd ft
python build_index.py
python train_vlm.py --base unsloth/Qwen3-VL-8B-Instruct --wide --r 16 --alpha 16 --out ckpt_qwen3vl8b_wide
python infer_vlm.py --adapter ckpt_qwen3vl8b_wide/final --k 0 --out ft_qwen3vl8b_wide_k0.jsonl
cd ../fewshot
python make_submission.py ../ft/ft_qwen3vl8b_wide_k0.jsonl --name qwen3vl8b_wide_lora
