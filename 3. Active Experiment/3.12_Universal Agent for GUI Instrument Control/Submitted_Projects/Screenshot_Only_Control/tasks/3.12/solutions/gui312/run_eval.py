"""Run the official 3.12 scorer (mlm3.gui_agent.main) unchanged, with one remap: the tem300 twin runs on ports
7526/8779/8782 instead of 7524/8777/8780, because another agent (P2, 3.13) holds those ports on this laptop.
The scorer code, checks, seeds, layouts and placements are untouched.

    cd mlm3-agents/MLM3_Challenges && ../.venv/bin/python ../gui312/run_eval.py ../gui312/agent.py [args]
"""
import os
import sys

sys.path.insert(0, os.getcwd())
from mlm3 import gui_agent as ga  # noqa: E402

ga.GUIS["tem300"].update(port=int(os.environ.get("TEM300_PORT", 7526)), link=int(os.environ.get("TEM300_LINK", 8779)),
                         wb=int(os.environ.get("TEM300_WB", 8782)))
if __name__ == "__main__":
    ga.main()
