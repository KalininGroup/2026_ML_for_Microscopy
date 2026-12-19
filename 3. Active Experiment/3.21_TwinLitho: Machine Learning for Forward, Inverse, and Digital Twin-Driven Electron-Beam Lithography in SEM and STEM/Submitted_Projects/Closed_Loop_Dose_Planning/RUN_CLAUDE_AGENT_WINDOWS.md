# Run the Claude agent on Windows (PowerShell)

The key stays on your PC. Never paste it into a chat, a notebook or a file you commit.

1. Open PowerShell in this folder.
2. `py -3 -m venv .venv` then `.\.venv\Scripts\Activate.ps1`
3. `pip install numpy scipy matplotlib anthropic`
4. `pip install torch --index-url https://download.pytorch.org/whl/cpu`
5. Set the key for this window only: `$env:ANTHROPIC_API_KEY = "paste-key-here"` (do this in the terminal, not in a file in this folder).
6. One layout, with the reasoning printed so you can screen-record it:
   `python agent_loop.py --layout dots:101 --process public --model claude-sonnet-5-5`
   Output goes to `results/agent_runs/` (a transcript .md, a .json of measurements and a figure per exposure).
7. All 12 layouts, public shift: `python agent_eval.py --process public --model claude-sonnet-5-5`
   Fresh evaluation (the clean number): `python agent_eval.py --process freshA --fresh-layouts --model claude-sonnet-5-5`
   and the same with `freshB`.
8. Cheaper model for a quick test: add `--model claude-haiku-5-5`.

Cost: one layout is roughly 6 to 12 short calls. A full 12-layout batch should cost a few dollars at most on Sonnet.
If you see an API error, the script prints which part failed. Most often the key was not set in that same terminal window, or the model name has a typo.
Everything is virtual: no hardware commands are produced.
