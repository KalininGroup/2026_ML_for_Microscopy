"""Failure-analysis GIF: one hard case and one missed case, in the panel of make_demo_types.py.

    .\\py.cmd scripts\\make_demo_failures.py                 # scan_val_006 and scan_val_036
    .\\py.cmd scripts\\make_demo_failures.py dark            # for GitHub's dark theme (..._dark.gif)
    .\\py.cmd scripts\\make_demo_failures.py scan_val_006 scan_val_041

Left: a gradual blunting that is caught, but late. Right: a damaged scan that raises no alarm.
Writes results/figures/demo_failures_val[_dark].gif.
"""

import sys

from make_demo_types import render

DEFAULT = ["scan_val_006", "scan_val_036"]     # blunting caught late; double tip missed

if __name__ == "__main__":
    ids = [a for a in sys.argv[1:] if a != "dark"] or DEFAULT
    render(ids, title="A hard case and a missed case, streamed line by line", stem="demo_failures_val",
           columns=len(ids))
