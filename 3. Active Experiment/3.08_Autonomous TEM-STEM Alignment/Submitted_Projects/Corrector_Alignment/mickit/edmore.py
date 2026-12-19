# EDMORE twins (HU Berlin) through their MCP servers. the desktop app has to be running.
# TEM: http://127.0.0.1:8000/mcp   SEM: http://127.0.0.1:8001/mcp
import json
import numpy as np
from mickit import mcp

TEM = "http://127.0.0.1:8000/mcp"
SEM = "http://127.0.0.1:8001/mcp"

# answers an operator can't see. keep these away from the agent, use them to score
HIDDEN = {"ground_truth", "twin_ground_truth", "column_physics", "new_misalignment", "twin_randomize"}


def call(url, name, **args):
    return mcp.call(url, name, **args)


def get(url, name, **args):
    return json.loads(call(url, name, **args)[0])


def tools(url, exclude=HIDDEN, only=None):
    return mcp.tools(url, exclude=exclude, only=only)


def sem_error():
    # how far the SEM is from aligned, from the hidden state. all stig/aperture values in %
    g = get(SEM, "ground_truth")
    return {"defocus_um": g["defocus_m"] * 1e6,
            "stig": float(np.hypot(*g["residual_stig"])),
            "aperture": float(np.hypot(*g["residual_aperture"])),
            "stig_centre": float(np.hypot(*g["residual_stig_centring"])),
            "probe_nm": g["probe_fwhm_m"] * 1e9}
