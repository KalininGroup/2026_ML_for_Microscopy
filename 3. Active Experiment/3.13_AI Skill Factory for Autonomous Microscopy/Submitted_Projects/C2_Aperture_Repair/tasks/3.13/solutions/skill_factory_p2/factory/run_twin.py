"""Start the TEM twin headless, with the page WebSocket keepalive switched off.

On a loaded laptop (load average > 100 from other agents) the headless twin page can block for > 20 s while it
computes a frame; the default websockets keepalive (20 s ping timeout) then drops the page and the twin never
reconnects. This launcher only changes that timeout; the twin, the bench and its checks are untouched.

    cd EDMORE/vendor/talos-twin && ../../../.venv/bin/python ../../../skill_factory_p2/factory/run_twin.py --headless
"""
import functools
import runpy
import sys

import os
import websockets

sys.path.insert(0, os.getcwd())

_serve = websockets.serve
websockets.serve = functools.partial(_serve, ping_interval=None, ping_timeout=None)
sys.argv[0] = "tem_twin3"
runpy.run_module("tem_twin3", run_name="__main__", alter_sys=True)
