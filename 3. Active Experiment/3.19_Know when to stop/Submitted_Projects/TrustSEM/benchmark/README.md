# Code and results
The team worked in Spanish. Identifiers (functions, variables, column names), printed messages, the candidate file names and the names of the saved result folders (which match the candidates and scripts that produced them) are still in Spanish. Script names are in English. Comments and docstrings of every script are in English, and the working notes (`*.md`: written protocols, findings, prompts) are English translations of the Spanish originals, which remain in the git history.

From the repository root (Python 3.10+):
```bash
git clone https://github.com/DL4EM/michack3-reliable-sem repos/michack3-reliable-sem
git -C repos/michack3-reliable-sem checkout 9521d94c5ecef9b7bf823643dae11a317b577593
python -m venv venv && source venv/bin/activate
pip install -e repos/michack3-reliable-sem scikit-learn scipy
unzip data/processed_data.zip -d repos/michack3-reliable-sem/data/
EXTRA=0 python benchmark/harness.py benchmark/candidates/claude_code_r2.py --interno   # delivered forest (B), internal bench: 13.96 pp
EXTRA=0 python benchmark/harness.py benchmark/candidates/raiz_n1_fable.py --interno   # exploratory rule N1, internal bench: 4.85 pp
```
Both numbers were reproduced from a clean clone on 17 Dec 2026 (a few minutes each on a laptop CPU).
- **Always run the harness with `--interno`. WITHOUT that option it runs the held-out evaluation, which was used once and must not be repeated** when developing or choosing a method.
- `python benchmark/reproduce.py` is the one exception, for auditors only: it re-runs the frozen held-out configuration, tuning nothing, to regenerate the published per-region table, the official comparators and the plot. It is a reproduction of the published run, not a new evaluation. To check the published numbers without running anything, use the notebook in `submission/`, which reads the saved results.
- `claude_code_r2.py` reuses the features of candidate B proposed with MiMo (`archive/agent-reports/mimo/`).
- `EXTRA=1` additionally needs the full dataset (see `extra_data.py`).
- `CONTEXT.md` is the compact summary for giving context to an AI assistant.
