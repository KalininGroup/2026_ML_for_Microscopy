"""Run train.py's self-check with stack dumps every 90 s, to find where it hangs (track T, 2026-12-15)."""
import faulthandler
import sys

if __name__ == "__main__":
    faulthandler.dump_traceback_later(90, repeat=True, file=sys.stderr)
    from copilot.learned import train
    train._self_check()
