# B2: agent with one model

Run: `python -m agent.loop --variant b2` (or the Colab notebook `notebooks/run_agent_colab.ipynb`).
Same loop, prompt, tools and budget as B3; every step (summary, search queries, plan, code) uses `llm.b2`
from `experiment_spec.yaml`: Fable 5.2, effort high.
The agent edits only `workspace/config.yaml` and `workspace/model.py` (copied from B0 on the first run).
`workspace/` = best files so far, `workspace_tryN/` = files before try N.
Logs: `logs/b2/llm_calls.jsonl` (every call: tokens, cost, latency), `runs.jsonl` (every training), `decisions.jsonl` (one line per try).
