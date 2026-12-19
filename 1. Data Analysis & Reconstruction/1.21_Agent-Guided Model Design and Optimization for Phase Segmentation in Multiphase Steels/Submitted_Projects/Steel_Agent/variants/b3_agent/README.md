# B3: agent that picks a model per task

Run: `python -m agent.loop --variant b3` (or the Colab notebook `notebooks/run_agent_colab.ipynb`).
Same loop, prompt, tools and budget as B2. Only difference: the model per step (`llm.b3` in `experiment_spec.yaml`):
- **Plan the change: Fable 5.2** (same as B2). Planning decides the approach and is the hardest step.
- **Write the code: Opus 5.5.** The changes are small (`config.yaml`, `model.py`).
- **Summarise results, search queries: Haiku 5.5.** Cheap and good enough for that.
Why: see [docs/decisions.md](../../docs/decisions.md). Question: same quality as B2 at lower cost?
The agent edits only `workspace/config.yaml` and `workspace/model.py` (copied from B0 on the first run).
Logs: `logs/b3/llm_calls.jsonl`, `runs.jsonl`, `decisions.jsonl`.
