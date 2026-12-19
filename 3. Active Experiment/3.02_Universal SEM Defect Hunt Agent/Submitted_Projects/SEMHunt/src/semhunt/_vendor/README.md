# Vendored third-party code

## semtwin (client only)

- Upstream: https://github.com/daguiam/semtwin-hackathon
- Commit: `312fc7edfb21b2cc2cda5d28559620b34bf6c2ba` (14 December 2026, "Guide: key as text, start state, wall-clock time")
- Version: 0.3.0
- Authors: Diogo Aguiam and Joana Santos, INL (International Iberian Nanotechnology Laboratory)
- Licence: CeCILL-B (`semtwin/LICENSE`), with the attribution terms in `semtwin/NOTICE`
- What is here: `semtwin/__init__.py` only (the REST client: `Client`, `Session`, `TwinError`, `view8`),
  byte-for-byte as upstream. The MCP server (`semtwin/mcp.py`) and the Gymnasium environment
  (`semtwin/gym.py`) are not vendored because semhunt does not use them.
- Modified: no. `semhunt.client` wraps it; it does not edit it.

The copy in the challenge starter wheel
(`KalininGroup/2026_ML_for_Microscopy`, folder `3. Active Experiment/3.2_.../SEM Defect Hunt Starter/client/semtwin-0.3.0-py3-none-any.whl`,
repository commit `1f534a229ef7a149782220b2094428c85e434ff6`) has an identical `semtwin/__init__.py`.

To update: replace `semtwin/__init__.py` with the upstream file and change the commit hash above.
